#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from newkraken.data import load_mat_flavor, load_subject_split, parse_inputdata
from newkraken.model import NewKrakencoder


def parse_args():
    p = argparse.ArgumentParser(description="Diagnose NewKrakencoder latent space and loss balance")
    p.add_argument("--resultdir", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--checkpoint-name", default="newkraken_best_retrieval.pt")
    p.add_argument("--outputdir")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--inactive-threshold", type=float, default=1e-4)
    p.add_argument("--collapse-std-threshold", type=float, default=1e-3)
    p.add_argument("--collapse-cos-threshold", type=float, default=0.99)
    p.add_argument("--skip-tsne", action="store_true")
    p.add_argument("--max-tsne-subjects", type=int, default=1200)
    p.add_argument("--metadata", help="Optional CSV/TSV with subject-level columns")
    p.add_argument("--metadata-subject-col", default="")
    p.add_argument(
        "--metadata-color-cols",
        nargs="*",
        default=["group", "site", "sex", "age", "diagnosis", "scanner"],
    )
    return p.parse_args()


def torch_load(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def args_dict(checkpoint: dict) -> dict:
    args = checkpoint.get("args", {})
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    return vars(args)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def match_flavors(pattern: str, flavors: Iterable[str]) -> List[str]:
    flavors = list(flavors)
    if pattern == "all":
        return flavors
    parts = [p for p in pattern.split(",") if p]
    return [name for name in flavors if any(p in name for p in parts)]


def parse_named_patterns(specs: Iterable[str]) -> List[Tuple[str, str]]:
    out = []
    for spec in specs:
        if "=" not in spec:
            continue
        name, pattern = spec.split("=", 1)
        if name and pattern:
            out.append((name, pattern))
    return out


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def load_history(resultdir: Path, checkpoint: dict):
    history_file = resultdir / "train_history.json"
    if history_file.exists():
        with open(history_file) as f:
            return json.load(f), history_file
    return checkpoint.get("history", []), None


def load_arrays(checkpoint: dict):
    ckargs = args_dict(checkpoint)
    paths = parse_inputdata(list(ckargs.get("inputdata", [])))
    flavors = list(checkpoint["flavors"])
    arrays = {}
    subjects_ref = None
    for name in flavors:
        if name not in paths:
            raise ValueError(f"Missing inputdata path for flavor {name}")
        arrays[name], subjects = load_mat_flavor(paths[name])
        if subjects_ref is None and subjects:
            subjects_ref = subjects
        elif subjects_ref is not None and subjects and subjects != subjects_ref:
            raise ValueError(f"Subject order mismatch for flavor {name}")
    subjects = checkpoint.get("subjects") or subjects_ref or [str(i) for i in range(next(iter(arrays.values())).shape[0])]
    subjects = [str(s).strip() for s in subjects]
    return arrays, subjects


def load_splits(checkpoint: dict, nsubjects: int) -> Dict[str, np.ndarray]:
    ckargs = args_dict(checkpoint)
    splits = {"all": np.arange(nsubjects, dtype=int)}
    if checkpoint.get("train_idx") is not None:
        splits["train"] = np.asarray(checkpoint["train_idx"]).astype(int).reshape(-1)
    if checkpoint.get("val_idx") is not None:
        splits["val"] = np.asarray(checkpoint["val_idx"]).astype(int).reshape(-1)
    subjectfile = ckargs.get("subjectfile")
    if subjectfile:
        for split in ("train", "val", "test"):
            try:
                splits[split] = load_subject_split(subjectfile, split)
            except Exception:
                pass
    return {k: v[(v >= 0) & (v < nsubjects)] for k, v in splits.items()}


def transform_arrays(checkpoint: dict, arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = {}
    for name in checkpoint["flavors"]:
        transformer = checkpoint["transformers"][name]
        out[name] = transformer.transform(arrays[name]).astype(np.float32, copy=False)
    return out


def build_model(checkpoint: dict, device: torch.device) -> NewKrakencoder:
    model = NewKrakencoder(
        checkpoint["input_dims"],
        checkpoint["latent_dim"],
        checkpoint.get("hidden_dims", []),
        checkpoint.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def encode_latents(model, transformed: Dict[str, np.ndarray], flavors: List[str], device, batch_size: int):
    nsubjects = next(iter(transformed.values())).shape[0]
    chunks = {name: [] for name in flavors}
    mu_chunks = {name: [] for name in flavors}
    logvar_chunks = {name: [] for name in flavors}
    with torch.no_grad():
        for start in range(0, nsubjects, batch_size):
            stop = min(start + batch_size, nsubjects)
            x = {
                name: torch.from_numpy(transformed[name][start:stop]).to(device)
                for name in flavors
            }
            z, mu, logvar = model.encode(x, sample=False)
            for name in flavors:
                chunks[name].append(z[name].detach().cpu().numpy())
                mu_chunks[name].append(mu[name].detach().cpu().numpy())
                logvar_chunks[name].append(logvar[name].detach().cpu().numpy())
    latents = {name: np.concatenate(chunks[name], axis=0) for name in flavors}
    mu = {name: np.concatenate(mu_chunks[name], axis=0) for name in flavors}
    logvar = {name: np.concatenate(logvar_chunks[name], axis=0) for name in flavors}
    return latents, mu, logvar


def add_fusions(latents: Dict[str, np.ndarray], checkpoint: dict):
    flavors = list(checkpoint["flavors"])
    fused = {"fusionAll": l2_normalize(np.stack([latents[name] for name in flavors]).mean(axis=0))}
    ckargs = args_dict(checkpoint)
    specs = parse_named_patterns(ckargs.get("retrieval_fusioninclude", []))
    if not specs:
        specs = [("fusionOrig15", "FC,SC"), ("fusionR2SN", "R2SN")]
    for fusion_name, pattern in specs:
        include = match_flavors(pattern, flavors)
        if include:
            fused[fusion_name] = l2_normalize(np.stack([latents[name] for name in include]).mean(axis=0))
    return {**latents, **fused}, fused


def split_labels(splits: Dict[str, np.ndarray], nsubjects: int) -> np.ndarray:
    labels = np.array(["other"] * nsubjects, dtype=object)
    for name in ("train", "val", "test"):
        if name in splits:
            labels[splits[name]] = name
    return labels


def cosine_summary(x: np.ndarray):
    if x.shape[0] < 2:
        return 0.0, 0.0, 0.0, 0.0
    y = l2_normalize(x)
    sim = y @ y.T
    mask = ~np.eye(sim.shape[0], dtype=bool)
    vals = sim[mask]
    return float(vals.mean()), float(vals.std()), float(vals.min()), float(vals.max())


def latent_stats_row(
    name: str,
    split: str,
    x: np.ndarray,
    inactive_threshold: float,
    collapse_std_threshold: float,
    collapse_cos_threshold: float,
):
    dim_std = x.std(axis=0)
    dim_mean = x.mean(axis=0)
    cos_mean, cos_std, cos_min, cos_max = cosine_summary(x)
    row = {
        "latent": name,
        "split": split,
        "n": int(x.shape[0]),
        "dim": int(x.shape[1]),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
        "abs_mean": float(np.abs(x).mean()),
        "dim_std_min": float(dim_std.min()),
        "dim_std_median": float(np.median(dim_std)),
        "dim_std_max": float(dim_std.max()),
        "inactive_dims": int(np.sum(dim_std < inactive_threshold)),
        "zero_dims": int(np.sum(np.all(np.abs(x) < 1e-8, axis=0))),
        "l2_norm_mean": float(np.linalg.norm(x, axis=1).mean()),
        "l2_norm_std": float(np.linalg.norm(x, axis=1).std()),
        "cos_mean": cos_mean,
        "cos_std": cos_std,
        "cos_min": cos_min,
        "cos_max": cos_max,
    }
    row["collapse_flag"] = bool(
        row["std"] < collapse_std_threshold
        or row["dim_std_median"] < collapse_std_threshold
        or row["cos_mean"] > collapse_cos_threshold
    )
    row["mean_abs_dim_mean"] = float(np.abs(dim_mean).mean())
    return row


def save_latent_stats(latents: Dict[str, np.ndarray], splits, outdir: Path, thresholds):
    rows = []
    for latent_name, z in latents.items():
        for split_name, idx in splits.items():
            if len(idx) == 0:
                continue
            rows.append(latent_stats_row(latent_name, split_name, z[idx], *thresholds))
    path = outdir / "latent_stats.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows, path


def read_metadata(path: str | None, subjects: List[str], subject_col: str):
    if not path:
        return None, "No metadata file was provided."
    try:
        import pandas as pd
    except Exception as exc:
        return None, f"Could not load metadata because pandas is unavailable: {exc}"
    meta_path = Path(path)
    sep = "\t" if meta_path.suffix.lower() in {".tsv", ".tab"} else None
    try:
        df = pd.read_csv(meta_path, sep=sep, engine="python")
    except Exception as exc:
        return None, f"Could not read metadata file {meta_path}: {exc}"
    if not subject_col:
        candidates = ["subject", "subjects", "Subject", "SubjectID", "subject_id", "ID"]
        subject_col = next((c for c in candidates if c in df.columns), "")
    if not subject_col or subject_col not in df.columns:
        return None, f"Metadata loaded, but no usable subject column was found in {meta_path}."
    df[subject_col] = df[subject_col].astype(str).str.strip()
    aligned = df.set_index(subject_col).reindex(subjects)
    matched = int(aligned.notna().any(axis=1).sum())
    return aligned, f"Metadata matched {matched}/{len(subjects)} subjects using column {subject_col}."


def plot_categorical(coords, labels, title: str, outpath: Path):
    plt.figure(figsize=(7, 6))
    uniq = list(dict.fromkeys(labels))
    cmap = plt.get_cmap("tab10")
    for i, label in enumerate(uniq):
        mask = labels == label
        plt.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.78, label=str(label), color=cmap(i % 10))
    plt.title(title)
    plt.xlabel("dim1")
    plt.ylabel("dim2")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def plot_continuous(coords, values, title: str, outpath: Path):
    plt.figure(figsize=(7, 6))
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(values)
    plt.scatter(coords[~mask, 0], coords[~mask, 1], s=15, alpha=0.2, color="lightgray", label="missing")
    sc = plt.scatter(coords[mask, 0], coords[mask, 1], c=values[mask], s=18, alpha=0.82, cmap="viridis")
    plt.colorbar(sc, label="value")
    plt.title(title)
    plt.xlabel("dim1")
    plt.ylabel("dim2")
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def pca_coords(x: np.ndarray):
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(x)
    return coords, pca.explained_variance_ratio_


def tsne_coords(x: np.ndarray):
    from sklearn.manifold import TSNE

    perplexity = min(30.0, max(5.0, (x.shape[0] - 1) / 3.0))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        n_iter=1000,
        random_state=0,
    ).fit_transform(x)


def umap_coords(x: np.ndarray):
    try:
        import umap
    except Exception as exc:
        return None, f"UMAP skipped: {exc}"
    reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.1, metric="euclidean", random_state=0)
    return reducer.fit_transform(x), "UMAP completed."


def save_latent_plots(latents, split_label, metadata, metadata_cols, outdir, skip_tsne, max_tsne_subjects):
    plot_sources = [name for name in ("fusionAll", "fusionOrig15", "fusionR2SN") if name in latents]
    if not plot_sources:
        plot_sources = list(latents.keys())[:3]
    messages = []
    rng = np.random.default_rng(0)
    for name in plot_sources:
        z = latents[name]
        coords, evr = pca_coords(z)
        plot_categorical(coords, split_label, f"{name} PCA by split", outdir / f"latent_{name}_pca_split.png")
        messages.append(f"{name} PCA explained variance ratio: {evr[0]:.4f}, {evr[1]:.4f}")
        if metadata is not None:
            for col in metadata_cols:
                if col not in metadata.columns:
                    continue
                values = metadata[col].to_numpy()
                if np.issubdtype(values.dtype, np.number):
                    plot_continuous(coords, values, f"{name} PCA by {col}", outdir / f"latent_{name}_pca_{col}.png")
                else:
                    values = np.array([str(v) if not (isinstance(v, float) and math.isnan(v)) else "missing" for v in values])
                    plot_categorical(coords, values, f"{name} PCA by {col}", outdir / f"latent_{name}_pca_{col}.png")
        if not skip_tsne:
            if z.shape[0] > max_tsne_subjects:
                idx = np.sort(rng.choice(z.shape[0], size=max_tsne_subjects, replace=False))
                z_tsne = z[idx]
                labels_tsne = split_label[idx]
            else:
                idx = None
                z_tsne = z
                labels_tsne = split_label
            coords_tsne = tsne_coords(z_tsne)
            plot_categorical(coords_tsne, labels_tsne, f"{name} t-SNE by split", outdir / f"latent_{name}_tsne_split.png")
            if metadata is not None:
                meta_tsne = metadata.iloc[idx] if idx is not None else metadata
                for col in metadata_cols:
                    if col not in meta_tsne.columns:
                        continue
                    values = meta_tsne[col].to_numpy()
                    if np.issubdtype(values.dtype, np.number):
                        plot_continuous(coords_tsne, values, f"{name} t-SNE by {col}", outdir / f"latent_{name}_tsne_{col}.png")
                    else:
                        values = np.array([str(v) if not (isinstance(v, float) and math.isnan(v)) else "missing" for v in values])
                        plot_categorical(coords_tsne, values, f"{name} t-SNE by {col}", outdir / f"latent_{name}_tsne_{col}.png")
        coords_umap, msg = umap_coords(z)
        messages.append(msg)
        if coords_umap is not None:
            plot_categorical(coords_umap, split_label, f"{name} UMAP by split", outdir / f"latent_{name}_umap_split.png")
    return messages


def save_history_plots(history, outdir: Path):
    if not history:
        return ["No train history was found."]
    rows = history if isinstance(history, list) else history.get("history", [])
    if not rows:
        return ["Train history is empty or unsupported."]
    epochs = np.asarray([row.get("epoch", i + 1) for i, row in enumerate(rows)])
    messages = []
    plt.figure(figsize=(8, 5))
    for key in ("train_loss", "val_loss"):
        if key in rows[0]:
            plt.plot(epochs, [row.get(key, np.nan) for row in rows], label=key)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Total loss over epoch")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outdir / "loss_total_curve.png", dpi=180)
    plt.close()

    if "retrieval_top1acc" in rows[0]:
        plt.figure(figsize=(8, 5))
        vals = np.asarray([row.get("retrieval_top1acc", np.nan) for row in rows], dtype=float)
        valid = np.isfinite(vals)
        plt.plot(epochs[valid], vals[valid], marker="o", markersize=3, label="retrieval_top1acc")
        if "best_retrieval_top1acc" in rows[0]:
            vals = np.asarray([row.get("best_retrieval_top1acc", np.nan) for row in rows], dtype=float)
            valid = np.isfinite(vals)
            plt.plot(epochs[valid], vals[valid], marker="o", markersize=3, label="best_retrieval_top1acc")
        plt.xlabel("epoch")
        plt.ylabel("top1 accuracy")
        plt.title("Retrieval accuracy over epoch")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(outdir / "retrieval_top1acc_curve.png", dpi=180)
        plt.close()

    numeric_keys = [k for k in rows[0] if isinstance(rows[0].get(k), (int, float)) and k != "epoch"]
    component_keys = [k for k in numeric_keys if any(part in k for part in ("recon", "kl", "contrastive"))]
    weighted_keys = [k for k in component_keys if "weighted" in k]
    raw_keys = [k for k in component_keys if "weighted" not in k]
    if raw_keys:
        plt.figure(figsize=(8, 5))
        for key in raw_keys:
            plt.plot(epochs, [row.get(key, np.nan) for row in rows], label=key)
        plt.xlabel("epoch")
        plt.ylabel("raw loss")
        plt.title("Raw loss components over epoch")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / "loss_raw_components_curve.png", dpi=180)
        plt.close()
    if weighted_keys:
        plt.figure(figsize=(8, 5))
        for key in weighted_keys:
            plt.plot(epochs, [row.get(key, np.nan) for row in rows], label=key)
        plt.xlabel("epoch")
        plt.ylabel("weighted loss")
        plt.title("Weighted loss components over epoch")
        plt.legend(frameon=False, fontsize=8)
        plt.tight_layout()
        plt.savefig(outdir / "loss_weighted_components_curve.png", dpi=180)
        plt.close()
    if not component_keys:
        messages.append("History has total loss and retrieval metrics only; per-epoch raw/weighted loss components were not logged.")
    return messages


def compute_loss_components(model, transformed, splits, checkpoint, device, batch_size):
    ckargs = args_dict(checkpoint)
    flavors = list(checkpoint["flavors"])
    kl_weight = float(ckargs.get("kl_weight", 1e-3))
    contrastive_weight = float(ckargs.get("contrastive_weight", 1.0))
    temperature = float(ckargs.get("temperature", 0.1))
    rows = []
    with torch.no_grad():
        for split_name in ("train", "val", "test", "all"):
            if split_name not in splits or len(splits[split_name]) == 0:
                continue
            totals = {"recon_loss": 0.0, "kl_loss": 0.0, "contrastive_loss": 0.0, "loss": 0.0}
            count = 0
            idx = splits[split_name]
            for start in range(0, len(idx), batch_size):
                batch_idx = idx[start : start + batch_size]
                x = {
                    name: torch.from_numpy(transformed[name][batch_idx]).to(device)
                    for name in flavors
                }
                labels = torch.arange(len(batch_idx), device=device)
                out = model.compute_loss(
                    x,
                    labels,
                    kl_weight=kl_weight,
                    contrastive_weight=contrastive_weight,
                    temperature=temperature,
                    sample_latent=False,
                )
                bs = len(batch_idx)
                count += bs
                totals["recon_loss"] += float(out["recon_loss"].detach().cpu()) * bs
                totals["kl_loss"] += float(out["kl_loss"].detach().cpu()) * bs
                totals["contrastive_loss"] += float(out["contrastive_loss"].detach().cpu()) * bs
                totals["loss"] += float(out["loss"].detach().cpu()) * bs
            raw_recon = totals["recon_loss"] / count
            raw_kl = totals["kl_loss"] / count
            raw_contrastive = totals["contrastive_loss"] / count
            weighted_recon = raw_recon
            weighted_kl = kl_weight * raw_kl
            weighted_contrastive = contrastive_weight * raw_contrastive
            weighted_total = weighted_recon + weighted_kl + weighted_contrastive
            rows.append(
                {
                    "split": split_name,
                    "n": int(count),
                    "raw_recon_loss": raw_recon,
                    "raw_kl_loss": raw_kl,
                    "raw_contrastive_loss": raw_contrastive,
                    "kl_weight": kl_weight,
                    "contrastive_weight": contrastive_weight,
                    "weighted_recon_loss": weighted_recon,
                    "weighted_kl_loss": weighted_kl,
                    "weighted_contrastive_loss": weighted_contrastive,
                    "weighted_total_loss": weighted_total,
                    "recon_contribution": weighted_recon / weighted_total if weighted_total else np.nan,
                    "kl_contribution": weighted_kl / weighted_total if weighted_total else np.nan,
                    "contrastive_contribution": weighted_contrastive / weighted_total if weighted_total else np.nan,
                }
            )
    return rows


def save_loss_components(rows, outdir: Path):
    if not rows:
        return None
    path = outdir / "loss_components_checkpoint.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    labels = [row["split"] for row in rows]
    recon = [row["recon_contribution"] for row in rows]
    kl = [row["kl_contribution"] for row in rows]
    contrast = [row["contrastive_contribution"] for row in rows]
    x = np.arange(len(labels))
    plt.figure(figsize=(8, 5))
    plt.bar(x, recon, label="recon")
    plt.bar(x, kl, bottom=recon, label="kl")
    plt.bar(x, contrast, bottom=np.asarray(recon) + np.asarray(kl), label="contrastive")
    plt.xticks(x, labels)
    plt.ylim(0, 1)
    plt.ylabel("weighted contribution")
    plt.title("Checkpoint weighted loss contribution")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(outdir / "loss_checkpoint_contribution.png", dpi=180)
    plt.close()
    return path


def save_report(
    outdir,
    checkpoint_path,
    checkpoint,
    subjects,
    splits,
    latent_rows,
    meta_message,
    plot_messages,
    history_messages,
    component_rows,
):
    ckargs = args_dict(checkpoint)
    focus_names = ["fusionAll", "fusionOrig15", "fusionR2SN"]
    focus = [r for r in latent_rows if r["split"] == "all" and r["latent"] in focus_names]
    collapse = [r for r in latent_rows if r["split"] == "all" and r["collapse_flag"]]
    path = outdir / "diagnostics_report.txt"
    lines = []
    lines.append("NewKrakencoder diagnostics report")
    lines.append(f"checkpoint: {checkpoint_path}")
    lines.append(f"checkpoint epoch: {checkpoint.get('epoch')}")
    lines.append(f"best_val_loss: {checkpoint.get('best_val_loss')}")
    lines.append(f"best_retrieval_top1acc: {checkpoint.get('best_retrieval_top1acc')}")
    lines.append("")
    lines.append("Encoder latent location")
    lines.append("newkraken/model.py: NewKrakencoder.encode() calls each Encoder and returns z, mu, logvar.")
    lines.append("z is mu at eval time, followed by L2 normalization when latent_normalize=True.")
    lines.append("")
    lines.append("Model/data")
    lines.append(f"subjects: {len(subjects)}")
    lines.append(f"flavors: {len(checkpoint['flavors'])}")
    lines.append(
        "splits: "
        + ", ".join(f"{name}={len(idx)}" for name, idx in splits.items() if name != "all")
    )
    lines.append(
        "params: "
        + json.dumps(
            {
                "latent_dim": checkpoint.get("latent_dim"),
                "hidden_dims": checkpoint.get("hidden_dims"),
                "dropout": checkpoint.get("dropout"),
                "lr": ckargs.get("lr"),
                "kl_weight": ckargs.get("kl_weight"),
                "contrastive_weight": ckargs.get("contrastive_weight"),
                "temperature": ckargs.get("temperature"),
                "batch_size": ckargs.get("batch_size"),
            },
            sort_keys=True,
        )
    )
    lines.append("")
    lines.append("Latent summary for fused representations")
    for row in focus:
        lines.append(
            f"{row['latent']}: std={row['std']:.6f}, dim_std_median={row['dim_std_median']:.6f}, "
            f"inactive_dims={row['inactive_dims']}/{row['dim']}, zero_dims={row['zero_dims']}, "
            f"cos_mean={row['cos_mean']:.6f}, cos_max={row['cos_max']:.6f}, "
            f"collapse_flag={row['collapse_flag']}"
        )
    if collapse:
        lines.append("Potential collapse flags: " + ", ".join(r["latent"] for r in collapse[:20]))
    else:
        lines.append("No latent collapse flag was triggered at the configured thresholds.")
    lines.append("")
    lines.append("Metadata/site check")
    lines.append(meta_message)
    lines.append("If site/group/sex/age metadata is needed, rerun with --metadata FILE and matching subject IDs.")
    lines.append("")
    lines.append("Plots")
    lines.extend(plot_messages)
    lines.append("Saved PCA/t-SNE figures in this diagnostics directory.")
    lines.append("")
    lines.append("Loss history")
    lines.extend(history_messages)
    if component_rows:
        lines.append("Checkpoint loss components from deterministic batch evaluation")
        for row in component_rows:
            lines.append(
                f"{row['split']}: total={row['weighted_total_loss']:.6f}, "
                f"recon={row['weighted_recon_loss']:.6f} ({row['recon_contribution']:.3f}), "
                f"kl={row['weighted_kl_loss']:.6f} ({row['kl_contribution']:.3f}), "
                f"contrastive={row['weighted_contrastive_loss']:.6f} ({row['contrastive_contribution']:.3f})"
            )
    lines.append("")
    lines.append("Initial recommendations")
    if ckargs.get("kl_weight", 0.0) == 0.0:
        lines.append("KL is disabled. This run is VAE-shaped but not VAE-regularized; try KL warmup to 1e-4..1e-3 if generative smoothness is desired.")
    if component_rows:
        all_row = next((r for r in component_rows if r["split"] == "all"), component_rows[-1])
        if all_row["contrastive_contribution"] > 0.7:
            lines.append("Contrastive loss dominates; consider reducing contrastive_weight or using a warmup.")
        if all_row["recon_contribution"] > 0.9:
            lines.append("Reconstruction dominates; consider increasing contrastive_weight or balancing targets if retrieval is weak.")
        if all_row["kl_contribution"] < 0.01 and ckargs.get("kl_weight", 0.0) != 0.0:
            lines.append("KL contributes less than 1%; increase kl_weight or use KL warmup if posterior regularization matters.")
    if collapse:
        lines.append("For collapse: lower lr, reduce contrastive pressure, increase dropout modestly, or add batch-balanced sampling.")
    else:
        lines.append("Latent does not look collapsed by scalar diagnostics; inspect saved 2D plots for split/site structure.")
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    args = parse_args()
    resultdir = Path(args.resultdir)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else resultdir / args.checkpoint_name
    outdir = ensure_dir(Path(args.outputdir) if args.outputdir else resultdir / "diagnostics")
    device = torch.device(args.device)

    checkpoint = torch_load(checkpoint_path, map_location=device)
    arrays, subjects = load_arrays(checkpoint)
    splits = load_splits(checkpoint, len(subjects))
    transformed = transform_arrays(checkpoint, arrays)
    model = build_model(checkpoint, device)

    flavors = list(checkpoint["flavors"])
    latents, mu, logvar = encode_latents(model, transformed, flavors, device, args.batch_size)
    all_latents, fused = add_fusions(latents, checkpoint)
    np.savez_compressed(outdir / "latent_vectors_z_and_fusions.npz", **all_latents)
    np.savez_compressed(outdir / "latent_mu_logvar_summary.npz", **{f"mu_{k}": v for k, v in mu.items()}, **{f"logvar_{k}": v for k, v in logvar.items()})

    latent_rows, latent_stats_path = save_latent_stats(
        all_latents,
        splits,
        outdir,
        (args.inactive_threshold, args.collapse_std_threshold, args.collapse_cos_threshold),
    )
    split_label = split_labels(splits, len(subjects))
    metadata, meta_message = read_metadata(args.metadata, subjects, args.metadata_subject_col)
    plot_messages = save_latent_plots(
        all_latents,
        split_label,
        metadata,
        args.metadata_color_cols,
        outdir,
        args.skip_tsne,
        args.max_tsne_subjects,
    )

    history, history_file = load_history(resultdir, checkpoint)
    history_messages = save_history_plots(history, outdir)
    if history_file is not None:
        history_messages.insert(0, f"History file: {history_file}")

    component_rows = compute_loss_components(model, transformed, splits, checkpoint, device, args.batch_size)
    component_path = save_loss_components(component_rows, outdir)
    if component_path is not None:
        history_messages.append(f"Checkpoint loss components saved to {component_path}")

    report_path = save_report(
        outdir,
        checkpoint_path,
        checkpoint,
        subjects,
        splits,
        latent_rows,
        meta_message,
        plot_messages,
        history_messages,
        component_rows,
    )

    print(f"Saved latent stats: {latent_stats_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved diagnostics directory: {outdir}")


if __name__ == "__main__":
    main()
