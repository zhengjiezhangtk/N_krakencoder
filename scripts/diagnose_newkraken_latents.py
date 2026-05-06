#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from newkraken.data import load_mat_flavor, load_subject_split  # noqa: E402
from newkraken.model import NewKrakencoder  # noqa: E402


DATA_DIR = Path("/data/users/zhangzhengjie/krakencoder_migration/data/common_filtered")
SUBJECT_FILE = DATA_DIR / "results_encoded" / "subject_splits_20260106.mat"
DEFAULT_BASELINE = (
    ROOT
    / "results"
    / "hcp19_outputaware_medium_retrieval_compare_20260504_214142"
    / "newkraken_best_retrieval.pt"
)


DEFAULT_INPUTDATA = {
    "FCcorr_fs86_hpf": DATA_DIR / "all_subjects_FS86_FC4.mat",
    "FCcorr_fs86_hpfgsr": DATA_DIR / "all_subjects_FS86_FCGSR.mat",
    "FCpcorr_fs86_hpf": DATA_DIR / "all_subjects_FS86_FCpcorr.mat",
    "FCcorr_shen268_hpf": DATA_DIR / "all_subjects_Shen268_FC4.mat",
    "FCcorr_shen268_hpfgsr": DATA_DIR / "all_subjects_Shen268_FCGSR.mat",
    "FCpcorr_shen268_hpf": DATA_DIR / "all_subjects_Shen268_FCpcorr.mat",
    "FCcorr_coco439_hpf": DATA_DIR / "all_subjects_CoCo439_FC4.mat",
    "FCcorr_coco439_hpfgsr": DATA_DIR / "all_subjects_CoCo439_FCGSR.mat",
    "FCpcorr_coco439_hpf": DATA_DIR / "all_subjects_CoCo439_FCpcorr.mat",
    "SCsdstream_fs86_volnorm": DATA_DIR / "connectome_det_FS86_normalized.mat",
    "SCifod2act_fs86_volnorm": DATA_DIR / "connectome_prob_FS86_normalized.mat",
    "SCsdstream_shen268_volnorm": DATA_DIR / "connectome_det_Shen268_normalized.mat",
    "SCifod2act_shen268_volnorm": DATA_DIR / "connectome_prob_Shen268_normalized.mat",
    "SCsdstream_coco439_volnorm": DATA_DIR / "connectome_det_Coco439_normalized.mat",
    "SCifod2act_coco439_volnorm": DATA_DIR / "connectome_prob_Coco439_normalized.mat",
    "R2SN_fs86": DATA_DIR / "all_subjects_FS86_R2SN.mat",
    "R2SN_shen268": DATA_DIR / "all_subjects_Shen268_R2SN.mat",
    "R2SN_coco439": DATA_DIR / "all_subjects_CoCo439_R2SN.mat",
    "R2SN_bna274": DATA_DIR / "all_subjects_BNA274_R2SN.mat",
}


FUSION_PATTERNS = {
    "fusionAll": "all",
    "fusionOrig15": "FC,SC",
    "fusionR2SN": "R2SN",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose NewKrakencoder latent spaces")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="LABEL=FILE",
        help="Checkpoint to diagnose. Repeatable. Defaults to baseline, kl_1em5, kl_1em6.",
    )
    parser.add_argument("--subjectfile", default=str(SUBJECT_FILE))
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--outputdir", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--embedding", default="auto", choices=["auto", "umap", "pca"])
    parser.add_argument("--plot-sources", default="fusionAll,fusionOrig15,fusionR2SN")
    parser.add_argument("--inactive-std-threshold", type=float, default=1e-3)
    parser.add_argument("--pairwise-sample", type=int, default=512)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def latest_kl_checkpoint(subdir: str) -> Path:
    candidates = sorted(
        (ROOT / "results").glob(f"hcp19_outputaware_kl_sweep_*/{subdir}/newkraken_best_retrieval.pt")
    )
    if not candidates:
        return ROOT / "results" / "MISSING" / subdir / "newkraken_best_retrieval.pt"

    def score(path: Path):
        summary = path.parents[1] / "summary.txt"
        return (1 if summary.exists() else 0, str(path))

    return max(candidates, key=score)


def default_checkpoints() -> List[Tuple[str, Path]]:
    return [
        ("baseline", DEFAULT_BASELINE),
        ("kl_1em5", latest_kl_checkpoint("kl_1em5")),
        ("kl_1em6", latest_kl_checkpoint("kl_1em6")),
    ]


def parse_checkpoint_items(items: Iterable[str]) -> List[Tuple[str, Path]]:
    if not items:
        return default_checkpoints()
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=FILE, got {item}")
        label, path = item.split("=", 1)
        out.append((label, Path(path)))
    return out


def match_flavors(pattern: str, flavors: List[str]) -> List[str]:
    if pattern == "all":
        return list(flavors)
    out = []
    for part in pattern.split(","):
        token = part.strip()
        if not token:
            continue
        out.extend([name for name in flavors if token in name])
    return list(dict.fromkeys(out))


def load_split_indices(subjectfile: str, split: str, n_subjects: int) -> np.ndarray:
    if split == "all":
        return np.arange(n_subjects, dtype=int)
    return load_subject_split(subjectfile, split)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom[denom < 1e-12] = 1.0
    return x / denom


def effective_rank(x: np.ndarray) -> float:
    if x.shape[0] < 2:
        return 0.0
    centered = x - x.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    values = singular.astype(np.float64) ** 2
    total = values.sum()
    if total <= 0:
        return 0.0
    probs = values / total
    entropy = -(probs[probs > 0] * np.log(probs[probs > 0])).sum()
    return float(np.exp(entropy))


def mean_pairwise_cosine(x: np.ndarray, sample_size: int, seed: int) -> float:
    if x.shape[0] < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    if x.shape[0] > sample_size:
        idx = rng.choice(x.shape[0], size=sample_size, replace=False)
        x = x[idx]
    z = normalize_rows(x)
    sim = z @ z.T
    tri = np.triu_indices(sim.shape[0], 1)
    return float(sim[tri].mean())


def summarize_latent(
    label: str,
    source: str,
    latent_kind: str,
    x: np.ndarray,
    inactive_threshold: float,
    pairwise_sample: int,
    seed: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    x = np.asarray(x, dtype=np.float64)
    dim_std = x.std(axis=0)
    inactive = dim_std < inactive_threshold
    eff_rank = effective_rank(x)
    pairwise_cos = mean_pairwise_cosine(x, pairwise_sample, seed)
    collapse_flag = (
        float(x.std()) < 1e-4
        or float(inactive.mean()) > 0.5
        or (not math.isnan(pairwise_cos) and pairwise_cos > 0.95)
        or eff_rank < max(2.0, 0.05 * x.shape[1])
    )

    summary = {
        "label": label,
        "source": source,
        "latent_kind": latent_kind,
        "n": x.shape[0],
        "dim": x.shape[1],
        "mean": f"{float(x.mean()):.8g}",
        "std": f"{float(x.std()):.8g}",
        "min": f"{float(x.min()):.8g}",
        "max": f"{float(x.max()):.8g}",
        "dim_std_mean": f"{float(dim_std.mean()):.8g}",
        "dim_std_min": f"{float(dim_std.min()):.8g}",
        "dim_std_max": f"{float(dim_std.max()):.8g}",
        "inactive_dims": int(inactive.sum()),
        "inactive_frac": f"{float(inactive.mean()):.8g}",
        "effective_rank": f"{eff_rank:.8g}",
        "effective_rank_frac": f"{eff_rank / max(1, x.shape[1]):.8g}",
        "mean_pairwise_cosine": "nan" if math.isnan(pairwise_cos) else f"{pairwise_cos:.8g}",
        "collapse_flag": int(collapse_flag),
    }

    by_dim = []
    for dim in range(x.shape[1]):
        col = x[:, dim]
        by_dim.append(
            {
                "label": label,
                "source": source,
                "latent_kind": latent_kind,
                "dim": dim,
                "mean": f"{float(col.mean()):.8g}",
                "std": f"{float(col.std()):.8g}",
                "min": f"{float(col.min()):.8g}",
                "max": f"{float(col.max()):.8g}",
                "inactive": int(inactive[dim]),
            }
        )
    return summary, by_dim


def pca_2d(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] == 1:
        return np.column_stack([centered @ vt[0], np.zeros(centered.shape[0])])
    return centered @ vt[:2].T


def embed_2d(x: np.ndarray, method: str, seed: int) -> Tuple[np.ndarray, str]:
    if method in ("auto", "umap"):
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_components=2, random_state=seed, metric="euclidean")
            return reducer.fit_transform(x), "umap"
        except Exception as exc:
            if method == "umap":
                raise RuntimeError(f"UMAP requested but unavailable or failed: {exc}") from exc
    return pca_2d(x), "pca"


def write_csv(path: Path, rows: List[Dict[str, object]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path: Path, coords: np.ndarray, labels: List[str], title: str, method: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unique = list(dict.fromkeys(labels))
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7.0, 5.5), dpi=160)
    for i, label in enumerate(unique):
        idx = np.asarray([item == label for item in labels])
        ax.scatter(coords[idx, 0], coords[idx, 1], s=12, alpha=0.72, label=label, color=colors(i % 10))
    ax.set_title(f"{title} ({method.upper()})")
    ax.set_xlabel("dim1")
    ax.set_ylabel("dim2")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def load_arrays_for_flavors(flavors: Iterable[str]) -> Dict[str, np.ndarray]:
    arrays = {}
    for name in flavors:
        if name not in DEFAULT_INPUTDATA:
            raise ValueError(f"No input path configured for flavor {name}")
        arrays[name] = load_mat_flavor(DEFAULT_INPUTDATA[name])[0]
    return arrays


def collect_checkpoint_latents(
    label: str,
    checkpoint_path: Path,
    arrays: Dict[str, np.ndarray],
    split_idx: np.ndarray,
    device: str,
) -> Dict[Tuple[str, str], np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    flavors = checkpoint["flavors"]
    tensors = {}
    for name in flavors:
        transformer = checkpoint["transformers"][name]
        transformed = transformer.transform(arrays[name]).astype(np.float32)
        tensors[name] = torch.from_numpy(transformed[split_idx]).to(device)

    model = NewKrakencoder(
        checkpoint["input_dims"],
        checkpoint["latent_dim"],
        checkpoint["hidden_dims"],
        checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    out = {}
    with torch.no_grad():
        z, mu, _ = model.encode(tensors, sample=False)
        for name in flavors:
            out[(name, "z")] = z[name].cpu().numpy()
            out[(name, "mu")] = mu[name].cpu().numpy()

        for fusion_name, pattern in FUSION_PATTERNS.items():
            include = match_flavors(pattern, flavors)
            fused_z = model.fuse(z, include, normalize=True)
            fused_mu = torch.stack([mu[name] for name in include], dim=0).mean(dim=0)
            out[(fusion_name, "z")] = fused_z.cpu().numpy()
            out[(fusion_name, "mu_mean")] = fused_mu.cpu().numpy()

    print(f"{label}: loaded {checkpoint_path} with {len(flavors)} flavors")
    return out


def main():
    args = parse_args()
    checkpoints = parse_checkpoint_items(args.checkpoint)
    outputdir = Path(args.outputdir) if args.outputdir else ROOT / "results" / (
        "latent_diagnosis_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    plot_sources = [item.strip() for item in args.plot_sources.split(",") if item.strip()]

    print("Latent diagnosis configuration")
    print(f"outputdir={outputdir}")
    print(f"split={args.split}")
    print(f"device={args.device}")
    print(f"embedding={args.embedding}")
    print(f"plot_sources={','.join(plot_sources)}")
    for label, path in checkpoints:
        exists = "yes" if path.exists() else "NO"
        print(f"checkpoint[{label}]={path} exists={exists}")

    missing = [str(path) for _, path in checkpoints if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing checkpoints:\n" + "\n".join(missing))
    if args.dry_run:
        print("DRY_RUN: not loading data, not writing outputs.")
        return

    first_checkpoint = torch.load(checkpoints[0][1], map_location="cpu")
    flavors = first_checkpoint["flavors"]
    arrays = load_arrays_for_flavors(flavors)
    n_subjects = next(iter(arrays.values())).shape[0]
    split_idx = load_split_indices(args.subjectfile, args.split, n_subjects)

    summary_rows = []
    dim_rows = []
    plot_data: Dict[Tuple[str, int], List[np.ndarray]] = {}
    plot_labels: Dict[Tuple[str, int], List[str]] = {}

    for label, checkpoint_path in checkpoints:
        latents = collect_checkpoint_latents(label, checkpoint_path, arrays, split_idx, args.device)
        for (source, latent_kind), values in sorted(latents.items()):
            summary, by_dim = summarize_latent(
                label,
                source,
                latent_kind,
                values,
                args.inactive_std_threshold,
                args.pairwise_sample,
                args.random_seed,
            )
            summary_rows.append(summary)
            dim_rows.extend(by_dim)

            if latent_kind == "z" and source in plot_sources:
                plot_key = (source, values.shape[1])
                plot_data.setdefault(plot_key, []).append(values)
                plot_labels.setdefault(plot_key, []).extend([label] * values.shape[0])

    outputdir.mkdir(parents=True, exist_ok=True)
    write_csv(outputdir / "latent_summary.csv", summary_rows)
    write_csv(outputdir / "latent_stats_by_dim.csv", dim_rows)

    method_rows = []
    for source, dim in sorted(plot_data):
        matrix = np.concatenate(plot_data[(source, dim)], axis=0)
        coords, method = embed_2d(matrix, args.embedding, args.random_seed)
        labels = plot_labels[(source, dim)]
        source_tag = f"{source}_dim{dim}"
        rows = [
            {
                "source": source,
                "latent_dim": dim,
                "label": labels[i],
                "x": f"{coords[i, 0]:.8g}",
                "y": f"{coords[i, 1]:.8g}",
            }
            for i in range(coords.shape[0])
        ]
        write_csv(outputdir / f"latent_2d_{source_tag}.csv", rows)
        save_plot(outputdir / f"latent_2d_{source_tag}_{method}.png", coords, labels, source_tag, method)
        method_rows.append({"source": source, "latent_dim": dim, "embedding_method": method})

    write_csv(outputdir / "embedding_methods.csv", method_rows)
    print(f"Saved latent diagnosis outputs to {outputdir}")


if __name__ == "__main__":
    main()
