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
        "checkpoint_kind": checkpoint_kind,
        "stopped_early": stopped_early,
    }


def main():
    args = parse_args()
    if args.patience < 0:
        raise ValueError("--patience must be >= 0")
    if args.min_delta < 0:
        raise ValueError("--min-delta must be >= 0")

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
    best_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    stopped_early = False
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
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
            train_loss += float(loss["loss"].detach())

        model.eval()
        val_loss = 0.0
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
                val_loss += float(loss["loss"])

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(1, len(train_loader)),
            "val_loss": val_loss / max(1, len(val_loader)),
        }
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
        history.append(row)
        best_mark = " best" if improved else ""
        print(
            f"epoch {row['epoch']:04d} train={row['train_loss']:.4f} "
            f"val={row['val_loss']:.4f} no_improve={epochs_without_improvement}{best_mark}"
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
                ),
                best_ckpt,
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
    )
    ckpt = outdir / "newkraken_checkpoint.pt"
    torch.save(checkpoint, ckpt)
    if best_epoch == 0:
        torch.save(checkpoint, best_ckpt)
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
        }, f, indent=2)
    print(f"Saved {ckpt}")
    print(f"Saved best validation checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
