"""Location controls matched within each disc region."""

import hashlib

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import maximum_filter

from prepare import fov_mask

METHODS = ("centerline", "random", "offmask")


def regions(xy):
    x, y = xy.T * 1.5
    r = np.hypot(x, y)
    bins = 1 + np.floor((np.arctan2(y, x) + np.pi) / (np.pi / 4)).astype(int) % 8
    # Exclude ties at sector boundaries to keep mirrored sectors paired on GPU.
    edge = (np.abs(x * y) < 1.0e-5) | (np.abs(np.abs(x) - np.abs(y)) < 1.0e-5)
    return np.where(
        r < 0.49999, 0, np.where((r > 0.50001) & (r < 1.49999) & ~edge, bins, -1)
    )


def normalized(ids):
    return np.column_stack([ids % 512, ids // 512]).astype(np.float32) / 255.5 - 1


PIXELS = regions(normalized(np.arange(512 * 512)))
POOLS = [np.flatnonzero(PIXELS == k) for k in range(9)]


def make_locations(coords, prob, fov, rng):
    visible = fov.ravel()
    vessel = prob.astype(np.float32) >= 0.60
    outside = ~maximum_filter(vessel, size=19, mode="constant").ravel()
    region = regions(coords)
    pix = np.rint((coords + 1) * 255.5).astype(int)
    region[~fov[pix[:, 1], pix[:, 0]]] = -1
    loc = []
    kept = []
    for k, pool in enumerate(POOLS):
        idx = np.flatnonzero(region == k)
        if not len(idx):
            continue
        possible = pool[visible[pool]]
        far = possible[outside[possible]]
        n = min(len(idx), len(far))
        if not n:
            continue
        if n < len(idx):
            idx = np.sort(rng.choice(idx, n, replace=False))
        rnd = rng.choice(possible, n, replace=False)
        off = rng.choice(far, n, replace=False)
        assert outside[off].all()
        kept.extend(idx)
        loc.append(np.stack([coords[idx], normalized(rnd), normalized(off)], axis=1))
    sites = np.concatenate(loc) if loc else np.zeros((0, 3, 2), dtype=np.float32)
    observed = []
    for j in range(3):
        a = sites[:, j]
        grid = np.rint((a + 1) * 255.5).astype(int)
        assert fov[grid[:, 1], grid[:, 0]].all()
        observed.append(int(vessel[grid[:, 1], grid[:, 0]].sum()))
        for sign in (1, -1):
            flip = np.array([sign, 1], np.float32)
            assert np.array_equal(regions(a * flip), regions(sites[:, 0] * flip))
    assert observed[2] == 0
    return sites, np.asarray(kept, dtype=np.int32), int((region >= 0).sum()), observed


def graph(sites, method):
    xy = sites[:, METHODS.index(method)].contiguous()
    n = len(xy)
    return {
        "coords": xy,
        "geometry": torch.zeros(n, 4),
        "mass": torch.ones(n),
        "node_q": torch.ones(n),
    }


def match_sites(root, row, method):
    key = hashlib.sha256(f"20261217/{row.sample_id}".encode()).hexdigest()
    with (
        Image.open(root / row.local_path) as im,
        np.load(root / row.dense_graph_path) as g,
    ):
        fov = fov_mask(im.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        sites, *_ = make_locations(
            g["coords"], g["probability"], fov, np.random.default_rng(int(key[:16], 16))
        )
    return graph(torch.from_numpy(sites), method)
