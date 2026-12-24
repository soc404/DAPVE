"""Fit two image heads and a regional residual on disjoint development groups."""

import argparse
from pathlib import Path

import numpy as np
import torch

from engine import (
    Bank,
    ViewBank,
    digest,
    fit,
    fit_image_head,
    predict,
    read_json,
    seed_everything,
    source_calibration,
    write_json,
)
from model import branch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    p.add_argument(
        "--method",
        default="vessel_path",
        choices=[
            "centerline",
            "random",
            "offmask",
            "image_region",
            "vessel_points",
            "vessel_path",
            "vessel_scalars",
            "vessel_path_gc",
        ],
    )
    p.add_argument("--radius", type=float, default=0.25)
    p.add_argument("--scale", type=float, default=2.0)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    cfg = read_json(args.config)
    cfg.update(method=args.method, radius=args.radius, scale=args.scale)
    root = args.output
    fold = args.cache / "manifest.csv"
    bank = Bank(args.cache, args.radius, args.method)
    cfg.update(channels=bank.maps.shape[2], grid=bank.maps.shape[-1])
    frame = bank.frame
    assert frame.groupby("patient_group").role.nunique().max() == 1
    assert set(frame.role) == {"train", "coordinator", "calibration"}
    assert frame.groupby("role").label.nunique().eq(2).all()
    cal = np.flatnonzero(frame.role.eq("calibration"))
    sources = {
        s.name: digest(s)
        for s in Path(__file__).parent.glob("*.py")
        if s.name in ("train.py", "engine.py", "model.py")
    }
    protocol = dict(config=cfg, manifest=digest(fold), sources=sources)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "protocol.json").exists():
        assert read_json(root / "protocol.json") == protocol
    elif any(root.iterdir()):
        raise ValueError("Choose a fresh output directory.")
    write_json(root / "protocol.json", protocol)
    images, paths, full, disc = [], [], [], []
    for seed in cfg["seeds"]:
        scores = []
        for i, name in enumerate(["global", "local"]):
            sub = ViewBank(
                frame,
                bank.pooled[:, :, i : i + 1].expand_as(bank.pooled).contiguous(),
                fold,
            )
            seed_everything(seed, 4)
            fit_image_head(
                sub,
                frame,
                dict(
                    cfg, output_root=str(root / name), checkpoint_root=str(root / name)
                ),
                "combined",
                seed,
                fold,
                sources,
            )
            scores.append(sub.logits.astype(float))
        bank.logits = np.mean(scores, axis=0)
        bank.logits_tensor = torch.from_numpy(bank.logits).cuda()
        full.append(scores[0][cal, 0])
        disc.append(scores[1][cal, 0])
        images.append(bank.logits[cal, 0])
        seed_everything(seed, 4)
        module = branch(cfg, args.method).cuda()
        out = root / f"seed{seed}"
        out.mkdir(exist_ok=True)
        fit(bank, frame, module, args.method, cfg, seed, out, out)
        pred, _ = predict(bank, cal, module, args.method, 32)
        paths.append(images[-1] + args.scale * (pred - images[-1]))
    write_json(
        root / "calibration.json",
        {
            k: source_calibration(
                np.mean(v, axis=0),
                bank.labels[cal].astype(int),
                cfg["evaluation"]["source_specificity"],
            )
            for k, v in [
                ("image", images),
                ("dapve", paths),
                ("full", full),
                ("disc", disc),
            ]
        },
    )


if __name__ == "__main__":
    main()
