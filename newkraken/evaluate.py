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
    p.add_argument("--output-aware", action="store_true", help="Pick one fusion source per target output")
    p.add_argument("--output-aware-name", default="outputAware")
    p.add_argument("--output-aware-map", nargs="*", default=["fusionOrig15=FC,SC", "fusionR2SN=R2SN"])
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
        raise ValueError(f"Multiple output-aware fusion sources match {target}: {matches}")
    return matches[0] if matches else None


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
    fusion_specs = []
    for fusion_name, pattern in parse_named_patterns(args.fusioninclude, "--fusioninclude"):
        include = match_flavors(pattern, flavors)
        if not include:
            raise ValueError(f"No flavors matched --fusioninclude {fusion_name}={pattern}")
        fusion_specs.append((fusion_name, include))

    fusion_by_name = {name: include for name, include in fusion_specs}
    if len(fusion_by_name) != len(fusion_specs):
        raise ValueError("Duplicate fusion source names in --fusioninclude")

    output_rules = parse_named_patterns(args.output_aware_map, "--output-aware-map")
    if args.output_aware:
        missing = [name for name, _ in output_rules if name not in fusion_by_name]
        if missing:
            raise ValueError(f"--output-aware-map sources are missing from --fusioninclude: {missing}")

    rows = []
    with torch.no_grad():
        x = {name: tensors[name][split_idx] for name in flavors}
        z, _, _ = model.encode(x, sample=False)
        fused_cache = {}

        def get_fused(fusion_name):
            if fusion_name not in fused_cache:
                fused_cache[fusion_name] = model.fuse(z, fusion_by_name[fusion_name], normalize=args.fusionnorm)
            return fused_cache[fusion_name]

        def append_metrics(source, fusion_name, fused, target):
            pred_pc = model.decode(fused, target).cpu().numpy()
            transformer = checkpoint["transformers"][target]
            pred = transformer.inverse_transform(pred_pc)
            true = arrays[target][split_idx]
            top1, top2, rank_pct, resid = corr_metrics(true, pred)
            rows.append({
                "source": source,
                "fusion_source": fusion_name,
                "target": target,
                "top1acc": top1,
                "top2acc": top2,
                "avgrank_pct": rank_pct,
                "avgcorr_resid": resid,
            })

        if args.output_aware:
            for target in outputs:
                fusion_name = choose_output_source(target, output_rules)
                if fusion_name is None:
                    raise ValueError(f"No --output-aware-map rule matched target {target}")
                append_metrics(args.output_aware_name, fusion_name, get_fused(fusion_name), target)
        else:
            for fusion_name, _ in fusion_specs:
                fused = get_fused(fusion_name)
                for target in outputs:
                    append_metrics(fusion_name, fusion_name, fused, target)

    if not rows:
        raise ValueError("No evaluation rows were produced")

    outcsv = Path(args.csv)
    outcsv.parent.mkdir(parents=True, exist_ok=True)
    with open(outcsv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {outcsv}")


if __name__ == "__main__":
    main()
