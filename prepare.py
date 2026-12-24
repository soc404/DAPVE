import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import functional as TF

from engine import digest, write_json
from model import quadrature
from vessel_graph import build_graph

IMAGE_EXTENT = (512, 512)
IMAGE_SIZE = (384, 384)
AXIS = (np.arange(512) + 0.5) * 3 / 512 - 1.5
RADIUS = np.hypot(AXIS[:, None], AXIS[None, :])
RING = (RADIUS >= 0.5) & (RADIUS <= 1.5)


def decoder_block(incoming, outgoing):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, outgoing), outgoing),
        nn.SiLU(),
        nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, outgoing), outgoing),
        nn.SiLU(),
    )


class DiscLocator(nn.Module):
    def __init__(self, imagenet):
        super().__init__()
        self.encoder = models.resnet18(weights=None)
        if imagenet:
            self.encoder.load_state_dict(
                torch.load(imagenet, map_location="cpu", weights_only=True)
            )
        self.encoder.fc = nn.Identity()
        self.decoder = nn.ModuleList(
            [
                decoder_block(a, b)
                for a, b in [(768, 256), (384, 128), (192, 64), (128, 32)]
            ]
        )
        self.output = nn.Sequential(decoder_block(32, 16), nn.Conv2d(16, 2, 1))

    def train(self, mode=True):
        super().train(mode)
        # Preserve ImageNet encoder moments across full-fundus and local crops.
        for layer in self.encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(self, image):
        e = self.encoder
        x0 = e.relu(e.bn1(e.conv1(image)))
        x1 = e.layer1(e.maxpool(x0))
        x2 = e.layer2(x1)
        x3 = e.layer3(x2)
        x = e.layer4(x3)
        for block, skip in zip(self.decoder, [x3, x2, x1, x0]):
            x = block(
                torch.cat(
                    [
                        F.interpolate(
                            x,
                            size=skip.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        skip,
                    ],
                    1,
                )
            )
        return self.output(
            F.interpolate(
                x, size=image.shape[-2:], mode="bilinear", align_corners=False
            )
        )


def disc_location(probability, fallback_fraction=0.13):
    mask = probability[0] >= 0.5
    labels, n = ndi.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == sizes.argmax()
        y, x = np.where(mask)
        return (
            float(x.mean()),
            float(y.mean()),
            float(2 * np.sqrt(len(x) / np.pi)),
            True,
            mask,
        )
    smooth = ndi.gaussian_filter(probability[0], 4)
    cy, cx = np.unravel_index(smooth.argmax(), smooth.shape)
    return float(cx), float(cy), float(fallback_fraction * mask.shape[1]), False, mask


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class VesselUNet(nn.Module):
    def __init__(self, base_channels=32):
        super().__init__()
        widths = [base_channels * 2**i for i in range(5)]
        self.encoder = nn.ModuleList(
            [block(3 if i == 0 else widths[i - 1], w) for i, w in enumerate(widths)]
        )
        self.decoder = nn.ModuleList(
            [block(widths[i + 1] + widths[i], widths[i]) for i in range(3, -1, -1)]
        )
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2)
            x = encoder(x)
            skips.append(x)
        for decoder, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)


def fov_mask(image):
    foreground = np.asarray(image).max(axis=2) > 10
    labels, count = ndi.label(foreground)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        foreground = labels == sizes.argmax()
    return ndi.binary_fill_holes(foreground)


def fov_crop(image):
    a = np.asarray(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR))
    mask = np.max(a, axis=2) > 20
    labels, n = ndi.label(mask)
    if n:
        size = np.bincount(labels.ravel())
        size[0] = 0
        mask = labels == size.argmax()
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return image, [0, 0, image.width, image.height]
    x0 = max(0, int(xs.min() / 128 * image.width))
    y0 = max(0, int(ys.min() / 128 * image.height))
    x1 = min(image.width, int((xs.max() + 1) / 128 * image.width))
    y1 = min(image.height, int((ys.max() + 1) / 128 * image.height))
    side = max(x1 - x0, y1 - y0)
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    box = [
        round(cx - side / 2),
        round(cy - side / 2),
        round(cx + side / 2),
        round(cy + side / 2),
    ]
    return image.crop(box), box


def write_geometry(payload):
    cache, row, probability, graph_cfg, vessel_sha, global_path, local_path = payload
    probability = probability.astype(np.float16)
    graph, audit = build_graph(
        probability.astype(np.float32),
        np.ones_like(probability, dtype=np.float32),
        graph_cfg["threshold"],
        graph_cfg["spacing_px"],
        graph_cfg["max_nodes"],
        1,
        4,
    )
    graph.pop("stability_on_skeleton")
    graph_path = cache.with_suffix(".npz")
    temporary = graph_path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        **graph,
        probability=probability,
        checkpoint_sha256=np.array(vessel_sha),
    )
    temporary.replace(graph_path)
    result = {
        **row,
        "global_path": str(global_path),
        "local_path": str(local_path),
        "dense_graph_path": str(graph_path),
        "graph_sha256": digest(graph_path),
        "path_nodes": audit["nodes"],
        "path_count": audit["paths"],
    }
    write_json(cache, result)
    return result


def normalized(images):
    x = (
        torch.from_numpy(np.stack([np.asarray(image) for image in images]))
        .permute(0, 3, 1, 2)
        .cuda()
    )
    return TF.normalize(
        x.float().div_(255.0), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )


@torch.inference_mode()
def geometry(
    decoded, locator, vessel, fallback, cache, graph_cfg, vessel_sha, processes
):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        probs = (
            locator(normalized([part[1] for part in decoded]))
            .float()
            .sigmoid()
            .cpu()
            .numpy()
        )
    crops, metadata = [], []
    for (field, _, row), prob in zip(decoded, probs):
        cx, cy, d, found, mask = disc_location(prob, fallback)
        center = np.array([cx + 0.5, cy + 0.5] * 2)
        scale = np.array(field.size * 2) / 512
        wide_box = tuple((center + np.array([-3, -3, 3, 3]) * d) * scale)
        local_box = tuple((center + np.array([-1.5, -1.5, 1.5, 1.5]) * d) * scale)
        local_view = field.transform(
            IMAGE_EXTENT, Image.Transform.EXTENT, local_box, Image.Resampling.BILINEAR
        )
        folder = cache / re.sub(r"[^a-zA-Z0-9_.-]+", "_", row["dataset"])
        folder.mkdir(exist_ok=True)
        key = sha256(row["sample_id"].encode()).hexdigest()[:20]
        global_path, local_path = (
            folder / (key + "_global.jpg"),
            folder / (key + "_local.jpg"),
        )
        field.resize(IMAGE_SIZE, Image.Resampling.BILINEAR).save(
            global_path, quality=95
        )
        local_view.resize(IMAGE_SIZE, Image.Resampling.BILINEAR).save(
            local_path, quality=95
        )
        coverage = float(fov_mask(local_view)[RING].mean())
        confidence = float(prob[0][mask].mean()) if found else 0.0
        row = {
            **row,
            "disc_cx": cx,
            "disc_cy": cy,
            "disc_diameter": d,
            "disc_valid": bool(found),
            "ring_coverage": coverage,
            "quality": coverage * confidence,
        }
        crops.append(
            field.transform(
                (1024, 1024),
                Image.Transform.EXTENT,
                wide_box,
                Image.Resampling.BILINEAR,
            )
        )
        metadata.append((folder / (key + ".json"), row, global_path, local_path))
    futures = []
    for start in range(0, len(crops), 4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = (
                vessel(normalized(crops[start : start + 4]))[:, 0, 256:768, 256:768]
                .float()
                .sigmoid()
                .cpu()
                .numpy()
            )
        for (part, row, full, local_view), probability in zip(
            metadata[start : start + 4], p
        ):
            futures.append(
                processes.submit(
                    write_geometry,
                    (part, row, probability, graph_cfg, vessel_sha, full, local_view),
                )
            )
    return [job.result() for job in futures]


class CachedViews(Dataset):
    def __init__(self, frame, spec):
        self.images = list(zip(frame.global_path, frame.local_path))
        self.size = spec["size"]
        self.mean, self.std = (
            spec[key] for key in ("normalization_mean", "normalization_std")
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        views = []
        for path in self.images[index]:
            with Image.open(path) as image:
                x = TF.pil_to_tensor(image.convert("RGB"))
            x = TF.resize(x, [self.size] * 2, antialias=True).float().div_(255)
            views.append(TF.normalize(x, [self.mean] * 3, [self.std] * 3))
        return torch.stack(views)


def regions(x, y, disc_radius):
    angle = np.arctan2(y, x)
    sector = np.floor((angle + np.pi) / (np.pi / 4)).astype(np.int64) % 8
    return np.where(np.hypot(x, y) <= disc_radius, 0, sector + 1)


def scalar_features(frame, cfg, checkpoint):
    model = cfg["model"]
    axis = (np.arange(512) - 255.5) / (512 / 3)
    x, y = np.meshgrid(axis, axis)
    in_ring = np.hypot(x, y) <= model["outer_radius"]
    raster_regions = regions(x, y, model["disc_radius"])[in_ring]
    area = np.bincount(raster_regions, minlength=9)
    values = np.zeros((len(frame), 2, 9, 3), dtype=np.float32)
    diameter = torch.tensor([0.0, 0.0, 2 * 512 / (3 * 511), 1.0])
    for i, path in enumerate(frame.dense_graph_path):
        with np.load(path) as graph:
            assert str(graph["checkpoint_sha256"]) == checkpoint
            probability = graph["probability"].astype(np.float32)
            coords = graph["coords"] * 1.5
            radius = graph["geometry"][:, 0] * 3
            length = quadrature(
                {
                    key: torch.from_numpy(graph[key])
                    for key in (
                        "path_id",
                        "arc_position_input_px",
                        "path_length_input_px",
                        "path_closed",
                    )
                },
                diameter,
            ).numpy()
        px, py = coords.T
        inside = np.hypot(px, py) <= model["outer_radius"]
        mask = probability >= 0.6
        for view in (0, 1):
            segment = regions((-1 if view else 1) * px, py, model["disc_radius"])[
                inside
            ]
            weight = length[inside]
            arc = np.bincount(segment, weights=weight, minlength=9)
            occupied = mask[:, ::-1] if view else mask
            density = np.bincount(raster_regions[occupied[in_ring]], minlength=9) / area
            radius_sum = np.bincount(
                segment, weights=radius[inside] * weight, minlength=9
            )
            average_radius = np.divide(radius_sum, arc, out=np.zeros(9), where=arc > 0)
            values[i, view] = np.column_stack((density, arc, average_radius))
    return values


@torch.inference_mode()
def encode(frame, evidence, cfg, cache):

    import timm

    spec = evidence["foundation"]
    model = (
        timm.create_model(
            spec["model"],
            img_size=(spec["size"],) * 2,
            num_classes=0,
            checkpoint_path=evidence["weights"],
        )
        .cuda()
        .eval()
    )
    model.global_pool = "avg"
    side, height = model.patch_embed.grid_size
    width = model.num_features
    assert (side, height, width) == (28, 28, 384) and model.num_prefix_tokens == 5
    local_maps = np.lib.format.open_memmap(
        cache / "patch_maps.tmp.npy",
        mode="w+",
        dtype="float16",
        shape=(len(frame), 2, width, side, side),
    )
    pooled = np.empty((len(frame), 2, 2, width), dtype="float32")
    loader = DataLoader(
        CachedViews(frame, spec),
        batch_size=cfg["encoding_batch"],
        num_workers=4,
        pin_memory=True,
    )
    offset = 0
    for images in loader:
        images = images.flatten(0, 1).cuda(non_blocking=True)
        batch = len(images) // 2
        for view in (0, 1):
            x = images.flip(-1) if view else images
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model.forward_features(x)
                features = (
                    model.forward_head(outputs, pre_logits=True)
                    .float()
                    .reshape(batch, 2, width)
                )
            patches = (
                outputs[1::2, model.num_prefix_tokens :]
                .transpose(1, 2)
                .reshape(batch, width, side, side)
            )
            pooled[offset : offset + batch, view] = features.cpu().numpy()
            local_maps[offset : offset + batch, view] = (
                patches.cpu().to(torch.float16).numpy()
            )
        offset += batch
        if offset % (10 * cfg["encoding_batch"]) == 0 or offset == len(frame):
            print(f"RETFound-Green patch maps: {offset}/{len(frame)}", flush=True)
    assert np.isfinite(pooled).all()
    local_maps.flush()
    del local_maps
    (cache / "patch_maps.tmp.npy").replace(cache / "patch_maps.npy")
    np.save(cache / "pooled.npy", pooled)


from argparse import Namespace


class NatureViews(CachedViews):
    def __init__(self, frame, spec):
        # Reuse the original two image fields and resize both complete fields to the native input size.
        super().__init__(
            frame, {**spec, "normalization_mean": 0.0, "normalization_std": 1.0}
        )
        self.channel_mean = torch.tensor(spec["mean"])[None, :, None, None]
        self.channel_std = torch.tensor(spec["std"])[None, :, None, None]

    def __getitem__(self, index):
        return (super().__getitem__(index) - self.channel_mean) / self.channel_std


def encoder(cfg, evidence, checkpoint):

    import timm

    model = timm.create_model(cfg["model"], num_classes=0)
    with torch.serialization.safe_globals([Namespace]):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    weights = state["model"]
    expected = set(model.state_dict())
    missing = expected - weights.keys()
    assert not missing, f"Missing RETFound encoder parameters: {sorted(missing)}"
    assert (
        model.num_features,
        model.num_prefix_tokens,
        model.patch_embed.grid_size,
    ) == (1024, 1, (14, 14))
    model.load_state_dict({key: weights[key] for key in expected})
    return model.cuda().eval()


def loader(frame, cfg):
    return DataLoader(
        NatureViews(frame, cfg),
        batch_size=cfg["encoding_batch"],
        num_workers=6,
        pin_memory=True,
    )


@torch.inference_mode()
def cfp_batch(model, photos):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        patches = model.forward_features(photos.flatten(0, 1))[:, 1:]
    pooled = patches.float().mean(dim=1).reshape(len(photos), 2, 1024)
    maps = patches[1::2].transpose(1, 2).reshape(len(photos), 1024, 14, 14).half()
    return pooled, maps


def encode_cfp(frame, weights, root):
    cfg = dict(
        model="vit_large_patch16_224",
        size=224,
        encoding_batch=24,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    net = encoder(cfg, {}, weights)
    pooled = np.empty((len(frame), 2, 2, 1024), np.float32)
    maps = np.lib.format.open_memmap(
        root / "patch_maps.npy",
        mode="w+",
        shape=(len(frame), 2, 1024, 14, 14),
        dtype="float16",
    )
    offset = 0
    for photos in loader(frame, cfg):
        photos = photos.cuda()
        rows = slice(offset, offset + len(photos))
        for flip, images in enumerate((photos, photos.flip(-1))):
            vectors, grid = cfp_batch(net, images)
            pooled[rows, flip] = vectors.cpu().numpy()
            maps[rows, flip] = grid.cpu().numpy()
        offset += len(photos)
    assert offset == len(frame)
    maps.flush()
    np.save(root / "pooled.npy", pooled)


def main():
    parser = argparse.ArgumentParser(
        description="Extract Green grids and vessel paths from color photographs."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cfp", action="store_true", help="Use RETFound-CFP instead of Green"
    )
    args = parser.parse_args()
    frame = pd.read_csv(args.manifest, dtype={"sample_id": str, "patient_group": str})
    assert (
        frame.sample_id.is_unique
        and frame.label.isin([0, 1]).all()
        and not frame.isna().any().any()
    )
    root = args.output
    root.mkdir(parents=True)
    locator = DiscLocator(None)
    vessel = VesselUNet(32)
    vessel.head = nn.Conv2d(32, 2, 1)
    for net, name in ((locator, "disc.pt"), (vessel, "vessel.pt")):
        net.load_state_dict(
            torch.load(args.weights / name, map_location="cpu", weights_only=True)[
                "model"
            ]
        )
        net.cuda().eval()
    checksum = digest(args.weights / "vessel.pt")
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(frame), 24):
            batch = []
            for row in frame.iloc[i : i + 24].to_dict("records"):
                with Image.open(args.manifest.parent / row["image"]) as im:
                    field, _ = fov_crop(im.convert("RGB"))
                batch.append(
                    (field, field.resize(IMAGE_EXTENT, Image.Resampling.BILINEAR), row)
                )
            rows.extend(
                geometry(
                    batch,
                    locator,
                    vessel,
                    0.14326821325667186,
                    root,
                    dict(threshold=0.60, spacing_px=8, max_nodes=768),
                    checksum,
                    pool,
                )
            )
    result = pd.DataFrame(rows)
    cfg = dict(encoding_batch=24, model=dict(disc_radius=0.5, outer_radius=1.5))
    np.save(root / "scalars.npy", scalar_features(result, cfg, checksum))
    if args.cfp:
        encode_cfp(result, args.weights / "cfp.pth", root)
    else:
        encode(
            result,
            dict(
                weights=str(args.weights / "green.pth"),
                foundation=dict(
                    model="vit_small_patch14_reg4_dinov2",
                    size=392,
                    normalization_mean=0.5,
                    normalization_std=0.5,
                ),
            ),
            cfg,
            root,
        )
    for key in ["dense_graph_path", "local_path", "global_path"]:
        result[key] = [Path(p).relative_to(root) for p in result[key]]
    result.to_csv(root / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
