from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .data import load_mat_flavor, load_subject_split, make_synthetic_flavors, parse_inputdata
from .model import NewKrakencoder


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate NewKrakencoder fusion variants")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--inputdata", nargs="*", default=[])
    p.add_argument("--subjectfile")
    p.add_argument("--split", default="val")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--fusioninclude", nargs="*", default=["fusionAll=all"])
    p.add_argument("--outputname", default="all")
    p.add_argument("--fusionnorm", action="store_true")
    p.add_argument("--csv", default="newkraken_eval.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def corr_metrics(x_true: np.ndarray, x_pred: np.ndarray):
    xt = x_true - x_true.mean(axis=1, keepdims=True)
    xp = x_pred - x_pred.mean(axis=1, keepdims=True)
    xt = xt / (np.linalg.norm(xt, axis=1, keepdims=True) + 1e-8)
    xp = xp / (np.linalg.norm(xp, axis=1, keepdims=True) + 1e-8)
    cc = xt @ xp.T
    order = np.argsort(-cc, axis=1)
    ranks = np.array([np.where(order[i] == i)[0][0] for i in range(cc.shape[0])])
    top1 = float(np.mean(ranks == 0))
    top2 = float(np.mean(ranks < 2))
    rank_pct = float(np.mean(1.0 - ranks / max(1, cc.shape[0] - 1)))
    resid_true = x_true - x_true.mean(axis=0, keepdims=True)
    resid_pred = x_pred - x_true.mean(axis=0, keepdims=True)
    rt = resid_true - resid_true.mean(axis=1, keepdims=True)
    rp = resid_pred - resid_pred.mean(axis=1, keepdims=True)
    rt = rt / (np.linalg.norm(rt, axis=1, keepdims=True) + 1e-8)
    rp = rp / (np.linalg.norm(rp, axis=1, keepdims=True) + 1e-8)
    resid = float(np.mean(np.sum(rt * rp, axis=1)))
    return top1, top2, rank_pct, resid


def match_flavors(pattern: str, flavors):
    if pattern == "all":
        return list(flavors)
    parts = [p for p in pattern.split(",") if p]
    out = []
    for name in flavors:
        if any(p in name for p in parts):
            out.append(name)
    return out


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    flavors = checkpoint["flavors"]

    if args.synthetic:
        arrays = make_synthetic_flavors(num_subjects=80)
        split_idx = np.arange(56, 80)
    else:
        paths = parse_inputdata(args.inputdata)
        arrays = {name: load_mat_flavor(path)[0] for name, path in paths.items()}
        split_idx = load_subject_split(args.subjectfile, args.split)

    tensors = {}
    for name in flavors:
        transformer = checkpoint["transformers"][name]
        tensors[name] = torch.from_numpy(transformer.transform(arrays[name]).astype(np.float32)).to(args.device)

    model = NewKrakencoder(
        checkpoint["input_dims"],
        checkpoint["latent_dim"],
        checkpoint["hidden_dims"],
        checkpoint["dropout"],
    ).to(args.device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    outputs = flavors if args.outputname == "all" else match_flavors(args.outputname, flavors)
    rows = []
    with torch.no_grad():
        x = {name: tensors[name][split_idx] for name in flavors}
        z, _, _ = model.encode(x, sample=False)
        for spec in args.fusioninclude:
            fusion_name, pattern = spec.split("=", 1)
            include = match_flavors(pattern, flavors)
            fused = model.fuse(z, include, normalize=args.fusionnorm)
            for target in outputs:
                pred_pc = model.decode(fused, target).cpu().numpy()
                transformer = checkpoint["transformers"][target]
                pred = transformer.inverse_transform(pred_pc)
                true = arrays[target][split_idx]
                top1, top2, rank_pct, resid = corr_metrics(true, pred)
                rows.append({
                    "source": fusion_name,
                    "target": target,
                    "top1acc": top1,
                    "top2acc": top2,
                    "avgrank_pct": rank_pct,
                    "avgcorr_resid": resid,
                })

    outcsv = Path(args.csv)
    outcsv.parent.mkdir(parents=True, exist_ok=True)
    with open(outcsv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {outcsv}")


if __name__ == "__main__":
    main()
