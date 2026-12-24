"""Evaluate a locked ensemble on a separate cohort."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

from engine import Bank, predict, read_json
from model import branch, image_head


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    root = args.model
    cfg = read_json(root / "protocol.json")["config"]
    params = read_json(root / "calibration.json")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    bank = Bank(args.cache, cfg["radius"], cfg["method"])
    assert bank.maps.shape[2] == cfg.get("channels", 384)
    assert set(bank.frame.role) == {"test"}
    out = bank.frame[["sample_id", "patient_group", "dataset", "label"]].copy()
    scores, regions = [], []
    for seed in cfg["seeds"]:
        views = []
        for i, name in enumerate(["global", "local"]):
            head = image_head(2 * bank.maps.shape[2], cfg["image_head"]).cuda().eval()
            file = (
                root / name / "combined" / f"seed{seed}" / "image_head" / "selected.pt"
            )
            head.load_state_dict(
                torch.load(file, weights_only=True, map_location="cpu")["model"]
            )
            views.append(
                head(bank.pooled[:, 0, i].repeat(1, 2)).cpu().numpy().astype(float)
            )
        scores.append(views)
        bank.logits = np.mean(views, axis=0)[:, None]
        bank.logits_tensor = torch.from_numpy(bank.logits).cuda()
        mod = branch(cfg, cfg["method"]).cuda().eval()
        mod.load_state_dict(
            torch.load(
                root / f"seed{seed}" / "selected.pt",
                weights_only=True,
                map_location="cpu",
            )["model"]
        )
        regions.append(predict(bank, np.arange(len(out)), mod, cfg["method"], 32)[1])
    out["z_F"], out["z_D"] = np.mean(scores, axis=0)
    out["z_I"] = (out.z_F + out.z_D) / 2
    contributions = np.mean(regions, axis=0, dtype=np.float64)
    out[[f"delta_{i}" for i in range(9)]] = contributions
    out["delta_V"] = contributions.sum(axis=1)
    out["z"] = out.z_I + cfg["scale"] * out.delta_V
    for name, z in [
        ("full", out.z_F),
        ("disc", out.z_D),
        ("image", out.z_I),
        ("dapve", out.z),
    ]:
        if name not in params and name in ("full", "disc"):
            continue
        c = params[name]
        prob = expit(z / c["temperature"] + c["intercept"])
        out[name + "_probability"] = prob
        out[name + "_call"] = (prob > c["threshold"]).astype(int)
        for cohort, part in out.groupby("dataset"):
            y = part.label
            calls = part[name + "_call"]
            print(cohort, name, "TP/FP", calls[y == 1].sum(), calls[y == 0].sum())
            if y.nunique() == 2:
                score = z.loc[part.index]
                fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
                print(
                    "AUC",
                    roc_auc_score(y, score),
                    "sensitivity at >=85% specificity",
                    max(tpr[fpr <= 0.15]),
                    "sensitivity at >=95% specificity",
                    max(tpr[fpr <= 0.05]),
                )
    out.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
