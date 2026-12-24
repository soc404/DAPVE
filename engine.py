import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn import functional as F

from model import image_head, load_paths, pack_paths


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = True


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def calibrated(logit, y):
    def loss(theta):
        z = np.asarray(logit) / np.exp(theta[0]) + theta[1]
        return float(
            np.mean(np.logaddexp(0, z) - np.asarray(y) * z)
            + 0.001 * np.square(theta).sum()
        )

    result = minimize(loss, [0.0, 0.0], method="L-BFGS-B", bounds=[(-3, 3), (-5, 5)])
    return {
        "temperature": float(np.exp(result.x[0])),
        "intercept": float(result.x[1]),
        "success": bool(result.success),
        "fit_role": "separate source fusion group; unweighted Bernoulli likelihood",
    }


def source_calibration(score, label, specificity):
    result = calibrated(score, label)
    assert result["success"]
    p = expit(score / result["temperature"] + result["intercept"])
    result["threshold"] = float(
        np.quantile(p[label == 0], specificity, method="higher")
    )
    result["fit_role"] = "held-out source calibration groups"
    return result


class ViewBank:
    def __init__(self, frame, pooled, feature_lock):
        self.frame = frame
        self.labels = frame.label.to_numpy(dtype=np.float32)
        self.pooled = pooled
        self.signature = {"feature_record_sha256": digest(feature_lock)}

    def set_image_head(self, logits, weights, selection):
        self.logits = logits
        self.signature["selection_sha256"] = digest(selection)
        self.signature["image_checkpoint_sha256"] = digest(weights)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def balance(frame):
    counts = frame.groupby(["dataset", "label"]).sample_id.transform("size")
    weight = 1 / counts.to_numpy()
    return weight / weight.sum()


def path_method(method):
    return "vessel_path" if method == "vessel_path_gc" else method


def consistency_forward(model, first, second):
    """Compare the same path node in the original and reflected feature grids."""
    representations = []
    with model.norm.register_forward_hook(
        lambda _, args, output: representations.append(output)
    ):
        logits, sectors = model(*first)
        model(*second)
    # Both views preserve the same node order. Weight by their visible arc support.
    graph = first[3]
    weights = graph["node_q"].float() * graph["mass"].float()
    difference = F.normalize(representations[0].float(), dim=1) - F.normalize(
        representations[1].float(), dim=1
    )
    error = difference.square().sum(dim=1) * weights
    count = len(logits)
    sums = logits.new_zeros(count).index_add(0, graph["batch"], error)
    denominator = logits.new_zeros(count).index_add(0, graph["batch"], weights)
    consistency = (sums / denominator.clamp_min(1e-6)).sum() / denominator.gt(
        0
    ).sum().clamp_min(1)
    return logits, sectors, consistency


@torch.inference_mode()
def predict(bank, indices, model, method, batch_size):
    original = bank.logits[indices, 0].astype(float)
    adjustment = np.zeros((len(indices), 9), dtype=np.float32)
    if model is not None:
        model.eval()
        for offset in range(0, len(indices), batch_size):
            part = indices[offset : offset + batch_size]
            _, sectors = model(*bank.batch(part, path_method(method)))
            adjustment[offset : offset + len(part)] = sectors.cpu().numpy()
        if method != "image_region":
            assert np.all(adjustment[bank.nodes[indices] == 0] == 0)
    return original + adjustment.sum(axis=1, dtype=np.float64), adjustment


def fit(bank, frame, model, method, cfg, seed, dest, weights):
    options = cfg["training"]
    batch_size = options["batch_size"]
    train = np.flatnonzero(frame.role.eq("train"))
    dev = np.flatnonzero(frame.role.eq("coordinator"))
    train_weight, dev_weight = balance(frame.iloc[train]), balance(frame.iloc[dev])
    dev_labels = bank.labels[dev]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=options["learning_rate"],
        weight_decay=options["weight_decay"],
    )
    last = weights / "last.pt"
    consistency_weight = (
        options["consistency_weight"] if method == "vessel_path_gc" else 0.0
    )
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best_state, best_epoch, history = (
            saved["best_state"],
            saved["best_epoch"],
            saved["history"],
        )
    else:
        base, sectors = predict(bank, dev, model, method, batch_size)
        assert np.array_equal(base, bank.logits[dev, 0]) and np.all(sectors == 0)
        score = np.logaddexp(0, base) - dev_labels * base
        history = [
            {"epoch": 0, "train_loss": None, "selection_ce": float(dev_weight @ score)}
        ]
        best_epoch, best_state = (
            0,
            {name: p.detach().cpu() for name, p in model.state_dict().items()},
        )
    for epoch in range(len(history), options["epochs"] + 1):
        rng = np.random.default_rng(seed + epoch)
        jobs = rng.choice(
            train, (math.ceil(len(train) / batch_size), batch_size), p=train_weight
        )
        losses, consistency_losses = [], []
        model.train()
        for step, indices in enumerate(jobs):
            targets = torch.from_numpy(bank.labels[indices]).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flip = bool(rng.integers(2))
                first = bank.batch(indices, path_method(method), flip=flip)
                if consistency_weight:
                    second = bank.batch(indices, path_method(method), flip=not flip)
                    logits, sectors, consistency = consistency_forward(
                        model, first, second
                    )
                    consistency_losses.append(consistency.detach())
                else:
                    logits, sectors = model(*first)
                penalty = (
                    options["residual_penalty"] * sectors.sum(dim=1).square().mean()
                )
                loss = F.binary_cross_entropy_with_logits(logits, targets) + penalty
                if consistency_weight:
                    loss = loss + consistency_weight * consistency
            loss.backward()
            if epoch == 1 and step == 1:
                gradient = {
                    name: float(p.grad.detach().norm())
                    for name, p in model.named_parameters()
                }
                assert gradient["readout"] > 0 and gradient["encode.0.weight"] > 0
                if path_method(method) == "vessel_path":
                    assert gradient["kernel.2.weight"] > 0
                check = {
                    "epoch_zero_identity": True,
                    "train_gradients": gradient,
                    "images_in_batch": len(indices),
                }
                if consistency_weight:
                    check["paired_flip_loss"] = float(consistency.detach())
                    assert check["paired_flip_loss"] > 0
                write_json(dest / "mechanism_check.json", check)
            optimizer.step()
            losses.append(loss.detach())
        logits, _ = predict(bank, dev, model, method, batch_size)
        selection = float(dev_weight @ (np.logaddexp(0, logits) - dev_labels * logits))
        step_result = {
            "epoch": epoch,
            "train_loss": float(torch.stack(losses).mean()),
            "selection_ce": selection,
        }
        if consistency_losses:
            step_result["geometry_consistency_loss"] = float(
                torch.stack(consistency_losses).mean()
            )
        history.append(step_result)
        if selection < history[best_epoch]["selection_ce"]:
            best_epoch = epoch
            best_state = {
                name: p.detach().cpu() for name, p in model.state_dict().items()
            }
        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_state": best_state,
                "best_epoch": best_epoch,
                "history": history,
            },
            last,
        )
        pd.DataFrame(history).to_csv(dest / "history.csv", index=False)
        if epoch == 1 or epoch % 4 == 0 or epoch == options["epochs"]:
            print(
                f"{dest.parent.name} {method}: epoch {epoch}/{options['epochs']}, source CE {selection:.5f}",
                flush=True,
            )
    model.load_state_dict(best_state)
    checkpoint = weights / "selected.pt"
    save_checkpoint({"model": best_state, "selected_epoch": best_epoch}, checkpoint)
    return best_epoch, checkpoint


def fit_image_head(bank, frame, cfg, held, seed, fold, files):
    options = cfg["image_head"]
    key = Path(held.replace(" ", "_")) / f"seed{seed}" / "image_head"
    results = Path(cfg["output_root"]) / "runs" / key
    directory = Path(cfg["checkpoint_root"]) / key
    for path in (results, directory):
        path.mkdir(parents=True, exist_ok=True)
    model = image_head(math.prod(bank.pooled.shape[2:]), options).cuda()
    train = np.flatnonzero(frame.role.eq("train"))
    dev = np.flatnonzero(frame.role.eq("coordinator"))
    probabilities, dev_weight = balance(frame.iloc[train]), balance(frame.iloc[dev])
    labels = torch.from_numpy(bank.labels).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=options["learning_rate"],
        weight_decay=options["weight_decay"],
    )
    last = directory / "last.pt"
    checkpoint = directory / "selected.pt"
    summary = results / "selection.json"
    protocol = {
        "fold_sha256": digest(fold),
        "feature_record_sha256": bank.signature["feature_record_sha256"],
        "held_source": held,
        "seed": seed,
        "options": options,
        "code_sha256": files,
        "train_images": len(train),
        "selection_images": len(dev),
    }
    if summary.exists():
        record = read_json(summary)
        assert record["protocol"] == protocol and record["checkpoint_sha256"] == digest(
            checkpoint
        )
        best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    else:
        history, best = [], None
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=True)
            assert saved["protocol"] == protocol
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            history, best = saved["history"], saved["best"]
        batch_size = options["batch_size"]
        for epoch in range(len(history) + 1, options["epochs"] + 1):
            torch.manual_seed(seed + epoch)
            rng = np.random.default_rng(seed + epoch)
            model.train()
            jobs = rng.choice(
                train,
                size=(math.ceil(len(train) / batch_size), batch_size),
                p=probabilities,
            )
            losses = []
            for batch in jobs:
                view = int(rng.integers(2))
                index = torch.as_tensor(batch, device=labels.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(bank.pooled[index, view])
                loss = F.binary_cross_entropy_with_logits(logits, labels[index])
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            model.eval()
            with torch.inference_mode():
                prediction = model(bank.pooled[dev, 0]).cpu().numpy().astype(np.float64)
            selection = float(
                dev_weight
                @ (np.logaddexp(0, prediction) - bank.labels[dev] * prediction)
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_ce": float(torch.stack(losses).mean()),
                    "selection_ce": selection,
                }
            )
            if best is None or selection < best["selection_ce"]:
                best = {
                    "model": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "selected_epoch": epoch,
                    "selection_ce": selection,
                }
            save_checkpoint(
                {
                    "protocol": protocol,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "best": best,
                },
                last,
            )
        pd.DataFrame(history).to_csv(results / "history.csv", index=False)
        save_checkpoint(best, checkpoint)
        write_json(
            summary,
            {
                "protocol": protocol,
                "checkpoint_sha256": digest(checkpoint),
                "selected_epoch": best["selected_epoch"],
                "selection_ce": best["selection_ce"],
                "actual_training_epochs": options["epochs"],
                "target_model_selection": False,
            },
        )
    model.load_state_dict(best["model"])
    model.eval()
    with torch.inference_mode():
        logits = (
            torch.stack([model(bank.pooled[:, view]) for view in (0, 1)], dim=1)
            .cpu()
            .numpy()
        )
    assert np.isfinite(logits).all()
    bank.set_image_head(logits, checkpoint, summary)
    print(
        f"{held} seed {seed} image head: selected epoch {best['selected_epoch']}",
        flush=True,
    )


class Bank:
    def __init__(self, root, radius, method):
        self.frame = pd.read_csv(
            root / "manifest.csv", dtype={"sample_id": str, "patient_group": str}
        )
        self.labels = self.frame.label.to_numpy(dtype=np.float32)
        self.pooled = torch.from_numpy(np.load(root / "pooled.npy")).cuda()
        self.maps = torch.from_numpy(np.load(root / "patch_maps.npy")).cuda()
        self.scalars = torch.from_numpy(np.load(root / "scalars.npy")).cuda()
        self.quality_tensor = torch.tensor(
            self.frame.quality.values, dtype=torch.float32, device="cuda"
        )
        if method in ("centerline", "random", "offmask"):
            from controls import match_sites

            self.graphs = [
                match_sites(root, row, method) for row in self.frame.itertuples()
            ]
        else:
            self.graphs = [
                load_paths(root / path, radius) for path in self.frame.dense_graph_path
            ]
        self.nodes = np.array([len(graph["coords"]) for graph in self.graphs])
        assert self.frame.sample_id.is_unique and len(self.maps) == len(self.frame)

    def batch(self, indices, method, flip=False):
        index = torch.as_tensor(indices, device=self.maps.device)
        view = int(flip)
        paths = None
        if method in (
            "vessel_points",
            "vessel_path",
            "centerline",
            "random",
            "offmask",
        ):
            paths = pack_paths(
                [self.graphs[i] for i in indices],
                method == "vessel_path",
                self.maps.device,
            )
        features = self.scalars if method == "vessel_scalars" else self.maps
        return (
            features[index, view],
            self.logits_tensor[index, view],
            self.quality_tensor[index],
            paths,
            flip,
        )
