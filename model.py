import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def quadrature(graph, disc):
    """Trapezoidal mass on each retained open path, in disc-diameter units."""
    ids = graph["path_id"].long()
    s = graph["arc_position_input_px"].float()
    mass = torch.zeros_like(s)
    if len(s) > 1:
        gap = (s[1:] - s[:-1]).clamp_min(0) * (ids[1:] == ids[:-1])
        mass[:-1] += gap / 2
        mass[1:] += gap / 2
    if "path_closed" in graph:
        for path in torch.unique(ids[graph["path_closed"].bool()]):
            nodes = torch.where(ids == path)[0]
            first, last = nodes[0], nodes[-1]
            closing = (
                graph["path_length_input_px"][last] - (s[last] - s[first])
            ).clamp_min(0)
            mass[first] += closing / 2
            mass[last] += closing / 2
    # An isolated visible anchor carries one input pixel of support.
    mass = torch.where(mass > 0, mass, torch.ones_like(mass))
    diameter_px = disc[2].clamp_min(1e-5) * 511 / 2
    return mass / diameter_px


def coordinates(graph, flip):
    p = graph["coords"].float() * 1.5
    t = graph["geometry"][:, 1:3].float()
    if flip:
        p = p * p.new_tensor([-1.0, 1.0])
        t = t * t.new_tensor([-1.0, 1.0])
    return p, t


def sample_nodes(maps, graph, flip):
    lengths = graph["lengths"]
    count = len(lengths)
    maximum = max(max(lengths), 1)
    grid = maps.new_zeros((count, maximum, 1, 2))
    mask = torch.zeros((count, maximum), device=maps.device, dtype=torch.bool)
    p, _ = coordinates(graph, flip)
    offset = 0
    # Path512 pixel centers -> RGB384 -> stride16 layer3 centers.
    coords = p / 1.5
    pixels = (coords + 1) * 511 / 2
    rgb = (pixels + 0.5) * 384 / 512 - 0.5
    sampling = 2 * (rgb / 16) / (maps.shape[-1] - 1) - 1
    for b, n in enumerate(lengths):
        grid[b, :n, 0] = sampling[offset : offset + n]
        mask[b, :n] = True
        offset += n
    sampled = (
        F.grid_sample(maps.float(), grid.float(), align_corners=True)
        .squeeze(-1)
        .transpose(1, 2)
    )
    return sampled[mask]


def load_paths(path, neighborhood):
    fields = (
        "coords",
        "geometry",
        "node_q",
        "path_id",
        "arc_position_input_px",
        "path_length_input_px",
        "path_closed",
    )
    with np.load(path) as saved:
        graph = {name: torch.from_numpy(saved[name]) for name in fields}
    diameter = torch.tensor([0.0, 0.0, 2 * 512 / (3 * 511), 1.0])
    graph["mass"] = quadrature(graph, diameter)
    arc = graph["arc_position_input_px"].numpy() * (3 / 512)
    path_ids = graph["path_id"].numpy()
    destinations, sources, distances = [], [], []
    for path_id in np.unique(path_ids):
        index = np.flatnonzero(path_ids == path_id)
        distance = np.abs(arc[index, None] - arc[index])
        if graph["path_closed"][index[0]]:
            length = float(graph["path_length_input_px"][index[0]]) * (3 / 512)
            distance = np.minimum(distance, np.maximum(length - distance, 0))
        i, j = np.where(distance <= neighborhood)
        destinations.append(index[i])
        sources.append(index[j])
        distances.append(distance[i, j])
    graph["destinations"] = (
        torch.from_numpy(np.concatenate(destinations))
        if destinations
        else torch.empty(0, dtype=torch.long)
    )
    graph["sources"] = (
        torch.from_numpy(np.concatenate(sources))
        if sources
        else torch.empty(0, dtype=torch.long)
    )
    graph["arc_distance"] = (
        torch.from_numpy(np.concatenate(distances)) if distances else torch.empty(0)
    )
    return graph


def pack_paths(graphs, use_edges, device):
    lengths = [len(graph["coords"]) for graph in graphs]
    batch = torch.repeat_interleave(
        torch.arange(len(lengths)), torch.as_tensor(lengths)
    )
    fields = ("coords", "geometry", "node_q", "mass")
    packed = {
        name: torch.cat([graph[name] for graph in graphs]).to(device) for name in fields
    }
    packed["batch"] = batch.to(device)
    packed["lengths"] = lengths
    if use_edges:
        offsets = np.cumsum([0, *lengths[:-1]])
        for name in ("destinations", "sources"):
            packed[name] = torch.cat(
                [graph[name] + int(offset) for graph, offset in zip(graphs, offsets)]
            ).to(device)
        packed["arc_distance"] = torch.cat(
            [graph["arc_distance"] for graph in graphs]
        ).to(device)
    return packed


def sample_patch_nodes(maps, paths, position):
    """Sample ViT patch centers in the same align_corners=False convention as image resizing."""
    maximum = max(1, max(paths["lengths"]))
    grid = position.new_zeros((len(maps), maximum, 1, 2))
    batch = paths["batch"]
    lengths = torch.as_tensor(paths["lengths"], device=batch.device)
    start = lengths.cumsum(0) - lengths
    index = torch.arange(len(position), device=batch.device) - start[batch]
    # Stored coordinates span the first and last 512-grid pixel centers.
    grid[batch, index, 0] = position * (511 / (512 * 1.5))
    sampled = F.grid_sample(
        maps.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return sampled.squeeze(-1).transpose(1, 2)[batch, index]


class PeripapillaryVesselPathEmbedding(nn.Module):
    """Shared regional readout with a pixel, point, or same-path support."""

    def __init__(
        self, hidden, disc_radius, outer_radius, feature_channels=256, patch_grid=None
    ):
        super().__init__()
        self.disc_radius = disc_radius
        self.outer_radius = outer_radius
        self.patch_grid = patch_grid
        self.encode = nn.Sequential(nn.Linear(feature_channels + 5, hidden), nn.SiLU())
        self.kernel = nn.Sequential(
            nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus()
        )
        self.message = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.readout = nn.Parameter(torch.zeros(9, hidden))
        if patch_grid is None:
            # Layer-3 stride-16 centers in the 384-pixel RGB crop map back to the 512-pixel path grid.
            pixels = (torch.arange(24) * 16 + 0.5) * 512 / 384 - 0.5
            axis = (pixels - 255.5) / (512 / 3)
        else:
            axis = ((torch.arange(patch_grid) + 0.5) / patch_grid - 0.5) * 3
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer(
            "image_positions",
            torch.stack((x, y), dim=-1).reshape(-1, 2),
            persistent=False,
        )

    def forward(self, maps, image_logit, quality, paths=None, flip=False):
        count = len(maps)
        if paths is None:
            rgb = maps.permute(0, 2, 3, 1).reshape(-1, maps.shape[1])
            pos = self.image_positions.repeat(count, 1)
            batch = torch.arange(count, device=maps.device).repeat_interleave(
                len(self.image_positions)
            )
            radius = pos.new_zeros(len(pos))
            tangent = pos.new_zeros(pos.shape)
            reliability = mass = pos.new_ones(len(pos))
        else:
            pos, tangent = coordinates(paths, flip)
            if self.patch_grid is None:
                rgb = sample_nodes(maps, paths, flip)
            else:
                rgb = sample_patch_nodes(maps, paths, pos)
            batch = paths["batch"]
            radius = paths["geometry"][:, 0].float() * 3
            reliability = paths["node_q"].float()
            mass = paths["mass"].float()

        # Doubling the tangent angle makes its encoding independent of path traversal direction.
        tx, ty = tangent.unbind(dim=1)
        geometry = torch.stack((radius, tx.square() - ty.square(), 2 * tx * ty), dim=1)
        h = self.encode(torch.cat((rgb.float(), pos, geometry), dim=1))
        weights = reliability * mass
        if paths is not None and "sources" in paths:
            i, j = paths["destinations"], paths["sources"]
            arc_distance = paths["arc_distance"]
        else:
            i = j = torch.arange(len(pos), device=pos.device)
            arc_distance = pos.new_zeros(len(pos))
        delta = pos[j] - pos[i]
        tangent_cos = (tangent[i] * tangent[j]).sum(dim=1).abs()
        relation = torch.column_stack(
            (
                arc_distance,
                delta,
                radius[i],
                radius[j],
                tangent_cos,
                reliability[j],
                delta.norm(dim=1),
            )
        )
        kernel_weight = self.kernel(relation).flatten().float()
        integrated = pos.new_zeros(h.shape).index_add(
            0, i, h[j].float() * (weights[j] * kernel_weight)[:, None]
        )
        support = pos.new_zeros(len(pos)).index_add(0, i, weights[j]).clamp_min(1e-6)
        h = self.norm(h + self.message(integrated / support[:, None])).float()

        radial = pos.norm(dim=1)
        sector = (
            torch.floor(
                (torch.atan2(pos[:, 1], pos[:, 0]) + math.pi) / (math.pi / 4)
            ).long()
            % 8
        )
        region = torch.where(radial <= self.disc_radius, 0, sector + 1)
        index = batch * 9 + region
        weights = weights * (radial <= self.outer_radius)
        totals = pos.new_zeros((count * 9, h.shape[1])).index_add(
            0, index, h * weights[:, None]
        )
        mass_per_region = (
            pos.new_zeros(count * 9).index_add(0, index, weights).clamp_min(1e-6)
        )
        pooled = (totals / mass_per_region[:, None]).reshape(count, 9, -1)
        adjustment = (pooled * self.readout).sum(dim=2) * quality[:, None]
        return image_logit + adjustment.sum(dim=1), adjustment


def image_head(input_channels, options):
    return nn.Sequential(
        nn.Flatten(),
        nn.LayerNorm(input_channels),
        nn.Linear(input_channels, options["hidden"]),
        nn.GELU(),
        nn.Dropout(options["dropout"]),
        nn.Linear(options["hidden"], 1),
        nn.Flatten(0),
    )


class SectorStatistics(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(3, hidden), nn.SiLU())
        self.readout = nn.Parameter(torch.zeros(9, hidden))
        self.register_buffer("scale", torch.tensor([10.0, 1.0, 100.0]))

    def forward(self, features, image_logit, quality, paths=None, flip=False):
        visible = features[..., 1] > 0
        embeddings = self.encode(features * self.scale)
        adjustment = (
            (embeddings * self.readout).float().sum(dim=-1) * quality[:, None] * visible
        )
        return image_logit + adjustment.sum(dim=1), adjustment


def branch(base, method):
    model = base["model"]
    if method == "vessel_scalars":
        return SectorStatistics(model["hidden"])
    return PeripapillaryVesselPathEmbedding(
        model["hidden"],
        model["disc_radius"],
        model["outer_radius"],
        feature_channels=base.get("channels", 384),
        patch_grid=base.get("grid", 28),
    )
