from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import (
    MultiFlavorDataset,
    collate_dict_batch,
    fit_pca_transformer,
    load_mat_flavor,
    load_subject_split,
    make_synthetic_flavors,
    parse_inputdata,
)
from .model import NewKrakencoder


def parse_args():
    p = argparse.ArgumentParser(description="Train a lightweight MoE Krakencoder prototype")
    p.add_argument("--inputdata", nargs="*", default=[], help="Flavor inputs as NAME=FILE")
    p.add_argument("--subjectfile", help="MAT file with subjidx_train/subjidx_val")
    p.add_argument("--outputdir", default="newkraken_results")
    p.add_argument("--synthetic", action="store_true", help="Run on synthetic data for smoke testing")
    p.add_argument("--pca-dim", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--hidden-dims", type=int, nargs="*", default=[])
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--modality-dropout", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--kl-weight", type=float, default=1e-3)
    p.add_argument("--contrastive-weight", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--deterministic", action="store_true", help="Use encoder mu directly during training")
    p.add_argument("--patience", type=int, default=0, help="Early-stop after this many non-improving epochs; 0 disables it")
    p.add_argument("--min-delta", type=float, default=0.0, help="Minimum validation loss improvement for best checkpoint")
    p.add_argument("--retrieval-checkpoint", action="store_true", help="Save the best validation retrieval checkpoint")
    p.add_argument("--retrieval-eval-every", type=int, default=5)
    p.add_argument("--retrieval-min-delta", type=float, default=0.0)
    p.add_argument("--retrieval-fusioninclude", nargs="*", default=["fusionOrig15=FC,SC", "fusionR2SN=R2SN"])
    p.add_argument("--retrieval-output-map", nargs="*", default=["fusionOrig15=FC,SC", "fusionR2SN=R2SN"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_arrays(args):
    if args.synthetic:
        data = make_synthetic_flavors(num_subjects=80)
        train_idx = np.arange(0, 56)
        val_idx = np.arange(56, 80)
        subjects = [f"SUBJ_{i:03d}" for i in range(80)]
        return data, train_idx, val_idx, subjects

    if not args.inputdata or not args.subjectfile:
        raise ValueError("Provide --inputdata and --subjectfile, or use --synthetic")

    paths = parse_inputdata(args.inputdata)
    data = {}
    subjects_ref = None
    for name, path in paths.items():
        data[name], subjects = load_mat_flavor(path)
        if subjects_ref is None and subjects:
            subjects_ref = subjects
        elif subjects_ref is not None and subjects and subjects != subjects_ref:
            raise ValueError(f"Subject order mismatch for {name}")

    train_idx = load_subject_split(args.subjectfile, "train")
    val_idx = load_subject_split(args.subjectfile, "val")
    return data, train_idx, val_idx, subjects_ref or []


def flavor_family(name: str) -> str:
    if "R2SN" in name:
        return "R2SN"
    if "FCpcorr" in name:
        return "FCpcorr"
    if "FCcorr" in name:
        return "FCcorr"
    if name.startswith("SC"):
        return "SC"
    return "other"


def new_loss_accumulator():
    return {
        "total_loss": 0.0,
        "recon_loss": 0.0,
        "kl_loss": 0.0,
        "contrastive_loss": 0.0,
        "weighted_recon_loss": 0.0,
        "weighted_kl_loss": 0.0,
        "weighted_contrastive_loss": 0.0,
        "recon_loss_by_target": {},
        "recon_loss_by_family": {},
    }


def add_loss_stats(acc, loss, args):
    total = float(loss["loss"].detach())
    recon = float(loss["recon_loss"].detach())
    kl = float(loss["kl_loss"].detach())
    contrastive = float(loss["contrastive_loss"].detach())

    acc["total_loss"] += total
    acc["recon_loss"] += recon
    acc["kl_loss"] += kl
    acc["contrastive_loss"] += contrastive
    acc["weighted_recon_loss"] += recon
    acc["weighted_kl_loss"] += args.kl_weight * kl
    acc["weighted_contrastive_loss"] += args.contrastive_weight * contrastive

    family_values = {}
    for target, value in loss.get("recon_loss_by_target", {}).items():
        value = float(value.detach())
        acc["recon_loss_by_target"][target] = acc["recon_loss_by_target"].get(target, 0.0) + value
        family_values.setdefault(flavor_family(target), []).append(value)
    for family, values in family_values.items():
        acc["recon_loss_by_family"][family] = acc["recon_loss_by_family"].get(family, 0.0) + float(np.mean(values))


def finish_loss_stats(acc, n_batches, prefix):
    n_batches = max(1, n_batches)
    out = {}
    for key in (
        "total_loss",
        "recon_loss",
        "kl_loss",
        "contrastive_loss",
        "weighted_recon_loss",
        "weighted_kl_loss",
        "weighted_contrastive_loss",
    ):
        out[f"{prefix}_{key}"] = acc[key] / n_batches

    total = out[f"{prefix}_total_loss"]
    for key in ("weighted_recon_loss", "weighted_kl_loss", "weighted_contrastive_loss"):
        ratio_key = key.replace("weighted_", "weighted_") + "_ratio"
        out[f"{prefix}_{ratio_key}"] = out[f"{prefix}_{key}"] / total if abs(total) > 1e-12 else 0.0

    out[f"{prefix}_recon_loss_by_target"] = {
        key: value / n_batches for key, value in sorted(acc["recon_loss_by_target"].items())
    }
    out[f"{prefix}_recon_loss_by_family"] = {
        key: value / n_batches for key, value in sorted(acc["recon_loss_by_family"].items())
    }
    return out


def corr_top1(x_true: np.ndarray, x_pred: np.ndarray) -> float:
    xt = x_true - x_true.mean(axis=1, keepdims=True)
    xp = x_pred - x_pred.mean(axis=1, keepdims=True)
    xt = xt / (np.linalg.norm(xt, axis=1, keepdims=True) + 1e-8)
    xp = xp / (np.linalg.norm(xp, axis=1, keepdims=True) + 1e-8)
    cc = xt @ xp.T
    order = np.argsort(-cc, axis=1)
    ranks = np.array([np.where(order[i] == i)[0][0] for i in range(cc.shape[0])])
    return float(np.mean(ranks == 0))


def match_flavors(pattern: str, flavors):
    if pattern == "all":
        return list(flavors)
    parts = [p for p in pattern.split(",") if p]
    return [name for name in flavors if any(p in name for p in parts)]


def parse_named_patterns(specs, arg_name):
    out = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"{arg_name} entries must look like NAME=PATTERN: {spec}")
        name, pattern = spec.split("=", 1)
        if not name or not pattern:
            raise ValueError(f"{arg_name} entries must look like NAME=PATTERN: {spec}")
        out.append((name, pattern))
    return out


def choose_output_source(target, output_rules):
    matches = [source for source, pattern in output_rules if target in match_flavors(pattern, [target])]
    if len(matches) > 1:
        raise ValueError(f"Multiple retrieval output sources match {target}: {matches}")
    return matches[0] if matches else None


def compute_outputaware_retrieval(
    model,
    tensors,
    arrays,
    transformers,
    split_idx,
    flavors,
    device,
    fusion_specs,
    output_rules,
):
    model.eval()
    fusion_by_name = {}
    for fusion_name, pattern in fusion_specs:
        include = match_flavors(pattern, flavors)
        if not include:
            raise ValueError(f"No flavors matched retrieval fusion {fusion_name}={pattern}")
        fusion_by_name[fusion_name] = include

    missing = [name for name, _ in output_rules if name not in fusion_by_name]
    if missing:
        raise ValueError(f"Retrieval output-map sources are missing from fusioninclude: {missing}")

    rows = []
    with torch.no_grad():
        x = {name: tensors[name][split_idx].to(device) for name in flavors}
        z, _, _ = model.encode(x, sample=False)
        fused_cache = {}
        for target in flavors:
            fusion_name = choose_output_source(target, output_rules)
            if fusion_name is None:
                raise ValueError(f"No retrieval output-map rule matched target {target}")
            if fusion_name not in fused_cache:
                fused_cache[fusion_name] = model.fuse(z, fusion_by_name[fusion_name], normalize=True)
            pred_pc = model.decode(fused_cache[fusion_name], target).cpu().numpy()
            pred = transformers[target].inverse_transform(pred_pc)
            true = arrays[target][split_idx]
            rows.append({
                "target": target,
                "fusion_source": fusion_name,
                "top1acc": corr_top1(true, pred),
            })

    return {
        "top1acc": float(np.mean([row["top1acc"] for row in rows])),
        "rows": rows,
    }


def make_checkpoint(
    model,
    input_dims,
    transformers,
    train_idx,
    val_idx,
    subjects,
    args,
    history,
    best_epoch,
    best_val_loss,
    checkpoint_kind,
    stopped_early,
    best_retrieval_epoch=0,
    best_retrieval_top1acc=None,
    retrieval_details=None,
):
    return {
        "model_state": model.state_dict(),
        "input_dims": input_dims,
        "flavors": list(input_dims.keys()),
        "latent_dim": args.latent_dim,
        "hidden_dims": args.hidden_dims,
        "dropout": args.dropout,
        "transformers": transformers,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "subjects": subjects,
        "args": vars(args),
        "history": history,
        "epoch": history[-1]["epoch"] if history else 0,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_retrieval_epoch": best_retrieval_epoch,
        "best_retrieval_top1acc": best_retrieval_top1acc,
        "retrieval_details": retrieval_details,
        "checkpoint_kind": checkpoint_kind,
        "stopped_early": stopped_early,
    }


def main():
    args = parse_args()
    if args.patience < 0:
        raise ValueError("--patience must be >= 0")
    if args.min_delta < 0:
        raise ValueError("--min-delta must be >= 0")
    if args.retrieval_checkpoint and args.retrieval_eval_every <= 0:
        raise ValueError("--retrieval-eval-every must be > 0")
    if args.retrieval_min_delta < 0:
        raise ValueError("--retrieval-min-delta must be >= 0")

    outdir = Path(args.outputdir)
    outdir.mkdir(parents=True, exist_ok=True)

    arrays, train_idx, val_idx, subjects = load_arrays(args)
    transformers = {}
    tensors = {}
    for name, x in arrays.items():
        transformer = fit_pca_transformer(x, train_idx, args.pca_dim)
        transformers[name] = transformer
        tensors[name] = torch.from_numpy(transformer.transform(x).astype(np.float32))
        print(f"{name}: raw={x.shape} model={tuple(tensors[name].shape)}")

    train_ds = MultiFlavorDataset(tensors, train_idx, modality_dropout=args.modality_dropout)
    val_ds = MultiFlavorDataset(tensors, val_idx, modality_dropout=0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_dict_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dict_batch)

    input_dims = {name: tensor.shape[1] for name, tensor in tensors.items()}
    model = NewKrakencoder(input_dims, args.latent_dim, args.hidden_dims, args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    best_ckpt = outdir / "newkraken_best.pt"
    best_retrieval_ckpt = outdir / "newkraken_best_retrieval.pt"
    best_epoch = 0
    best_val_loss = float("inf")
    best_retrieval_epoch = 0
    best_retrieval_top1acc = -float("inf")
    best_retrieval_details = None
    retrieval_fusion_specs = parse_named_patterns(args.retrieval_fusioninclude, "--retrieval-fusioninclude")
    retrieval_output_rules = parse_named_patterns(args.retrieval_output_map, "--retrieval-output-map")
    epochs_without_improvement = 0
    stopped_early = False
    for epoch in range(args.epochs):
        model.train()
        train_acc = new_loss_accumulator()
        for x, labels in train_loader:
            x = {k: v.to(args.device) for k, v in x.items()}
            labels = labels.to(args.device)
            opt.zero_grad(set_to_none=True)
            loss = model.compute_loss(
                x,
                labels,
                kl_weight=args.kl_weight,
                contrastive_weight=args.contrastive_weight,
                temperature=args.temperature,
                sample_latent=not args.deterministic,
            )
            loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            add_loss_stats(train_acc, loss, args)

        model.eval()
        val_acc = new_loss_accumulator()
        with torch.no_grad():
            for x, labels in val_loader:
                x = {k: v.to(args.device) for k, v in x.items()}
                labels = labels.to(args.device)
                loss = model.compute_loss(
                    x,
                    labels,
                    kl_weight=args.kl_weight,
                    contrastive_weight=args.contrastive_weight,
                    temperature=args.temperature,
                    sample_latent=not args.deterministic,
                )
                add_loss_stats(val_acc, loss, args)

        train_stats = finish_loss_stats(train_acc, len(train_loader), "train")
        val_stats = finish_loss_stats(val_acc, len(val_loader), "val")
        row = {
            "epoch": epoch + 1,
            "train_loss": train_stats["train_total_loss"],
            "val_loss": val_stats["val_total_loss"],
        }
        row.update(train_stats)
        row.update(val_stats)
        improved = row["val_loss"] < best_val_loss - args.min_delta
        if improved:
            best_epoch = row["epoch"]
            best_val_loss = row["val_loss"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        row["is_best"] = improved
        row["best_val_loss"] = best_val_loss
        row["epochs_without_improvement"] = epochs_without_improvement
        retrieval_improved = False
        if args.retrieval_checkpoint and (
            row["epoch"] == 1 or row["epoch"] % args.retrieval_eval_every == 0 or row["epoch"] == args.epochs
        ):
            retrieval = compute_outputaware_retrieval(
                model,
                tensors,
                arrays,
                transformers,
                val_idx,
                list(input_dims.keys()),
                args.device,
                retrieval_fusion_specs,
                retrieval_output_rules,
            )
            retrieval_improved = retrieval["top1acc"] > best_retrieval_top1acc + args.retrieval_min_delta
            if retrieval_improved:
                best_retrieval_epoch = row["epoch"]
                best_retrieval_top1acc = retrieval["top1acc"]
                best_retrieval_details = retrieval
            row["retrieval_top1acc"] = retrieval["top1acc"]
            row["best_retrieval_top1acc"] = best_retrieval_top1acc
            row["is_best_retrieval"] = retrieval_improved
        history.append(row)
        best_mark = " best" if improved else ""
        retrieval_msg = ""
        if "retrieval_top1acc" in row:
            retrieval_mark = " best_retrieval" if retrieval_improved else ""
            retrieval_msg = f" retrieval_top1={row['retrieval_top1acc']:.4f}{retrieval_mark}"
        print(
            f"epoch {row['epoch']:04d} train={row['train_loss']:.4f} "
            f"val={row['val_loss']:.4f} "
            f"train_parts={row['train_weighted_recon_loss']:.4f}/"
            f"{row['train_weighted_kl_loss']:.4f}/"
            f"{row['train_weighted_contrastive_loss']:.4f} "
            f"val_parts={row['val_weighted_recon_loss']:.4f}/"
            f"{row['val_weighted_kl_loss']:.4f}/"
            f"{row['val_weighted_contrastive_loss']:.4f} "
            f"no_improve={epochs_without_improvement}{best_mark}{retrieval_msg}"
        )

        if improved:
            torch.save(
                make_checkpoint(
                    model,
                    input_dims,
                    transformers,
                    train_idx,
                    val_idx,
                    subjects,
                    args,
                    history,
                    best_epoch,
                    best_val_loss,
                    "best_val",
                    stopped_early,
                    best_retrieval_epoch,
                    best_retrieval_top1acc if best_retrieval_epoch else None,
                    best_retrieval_details,
                ),
                best_ckpt,
            )

        if retrieval_improved:
            torch.save(
                make_checkpoint(
                    model,
                    input_dims,
                    transformers,
                    train_idx,
                    val_idx,
                    subjects,
                    args,
                    history,
                    best_epoch,
                    best_val_loss,
                    "best_retrieval",
                    stopped_early,
                    best_retrieval_epoch,
                    best_retrieval_top1acc,
                    best_retrieval_details,
                ),
                best_retrieval_ckpt,
            )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            stopped_early = True
            print(f"Early stopping at epoch {row['epoch']:04d}; best epoch was {best_epoch:04d}")
            break

    checkpoint = make_checkpoint(
        model,
        input_dims,
        transformers,
        train_idx,
        val_idx,
        subjects,
        args,
        history,
        best_epoch,
        best_val_loss,
        "last",
        stopped_early,
        best_retrieval_epoch,
        best_retrieval_top1acc if best_retrieval_epoch else None,
        best_retrieval_details,
    )
    ckpt = outdir / "newkraken_checkpoint.pt"
    torch.save(checkpoint, ckpt)
    if best_epoch == 0:
        torch.save(checkpoint, best_ckpt)
    if args.retrieval_checkpoint and best_retrieval_epoch == 0:
        torch.save(checkpoint, best_retrieval_ckpt)
    with open(outdir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(outdir / "train_summary.json", "w") as f:
        json.dump({
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "stopped_early": stopped_early,
            "epochs_ran": len(history),
            "last_checkpoint": str(ckpt),
            "best_checkpoint": str(best_ckpt),
            "best_retrieval_epoch": best_retrieval_epoch,
            "best_retrieval_top1acc": best_retrieval_top1acc if best_retrieval_epoch else None,
            "best_retrieval_checkpoint": str(best_retrieval_ckpt) if args.retrieval_checkpoint else None,
        }, f, indent=2)
    print(f"Saved {ckpt}")
    print(f"Saved best validation checkpoint: {best_ckpt}")
    if args.retrieval_checkpoint:
        print(f"Saved best retrieval checkpoint: {best_retrieval_ckpt}")


if __name__ == "__main__":
    main()
