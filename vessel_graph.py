"""Ordered 2-D path graphs; ambiguous image junctions are not vascular bifurcations."""

import math

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def pixel_neighbors(skeleton):
    points = set(map(tuple, np.argwhere(skeleton)))
    neighbors = {}
    for y, x in points:
        adjacent = []
        for dy, dx in (
            (-1, 0),
            (0, -1),
            (0, 1),
            (1, 0),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ):
            other = (y + dy, x + dx)
            if other not in points:
                continue
            # Remove diagonal shortcuts around an already connected right angle.
            if dy and dx and ((y + dy, x) in points or (y, x + dx) in points):
                continue
            adjacent.append(other)
        neighbors[(y, x)] = sorted(adjacent)
    return neighbors


def ordered_paths(skeleton, junction_margin=1, min_length=4):
    neighbors = pixel_neighbors(skeleton)
    junctions = np.zeros_like(skeleton)
    for pixel, adjacent in neighbors.items():
        if len(adjacent) > 2:
            junctions[pixel] = True
    excluded = (
        ndi.binary_dilation(junctions, iterations=junction_margin)
        if junction_margin
        else junctions
    )
    remaining = skeleton & ~excluded
    neighbors = {
        p: [other for other in adjacent if remaining[other]]
        for p, adjacent in neighbors.items()
        if remaining[p]
    }
    visited, paths = set(), []

    def trace(start):
        pixels, previous, current, closed = [], None, start, False
        while current not in visited:
            pixels.append(current)
            visited.add(current)
            candidates = [p for p in neighbors[current] if p != previous]
            if not candidates:
                break
            following = candidates[0]
            if following == start:
                pixels.append(start)
                closed = True
                break
            if following in visited:
                break
            previous, current = current, following
        if len(pixels) < 2:
            return
        xy = np.asarray(pixels, dtype=np.float64)[:, ::-1]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if arc[-1] >= min_length:
            paths.append(
                {"xy": xy, "arc": arc, "length": float(arc[-1]), "closed": closed}
            )

    # Open segments first, then untouched pure cycles. No endpoint is needed for a cycle.
    for point in sorted(neighbors):
        if len(neighbors[point]) < 2 and point not in visited:
            trace(point)
    for point in sorted(neighbors):
        if point not in visited:
            trace(point)
    return paths, excluded


def anchor_positions(path, spacing):
    length = path["length"]
    if path["closed"]:
        return np.linspace(
            0, length, max(3, math.ceil(length / spacing)), endpoint=False
        )
    return np.r_[np.arange(0, length, spacing), length]


def cap_paths(paths, shape, max_anchors, spacing):
    total_length = sum(p["length"] for p in paths)
    minimum = sum(3 if p["closed"] else 2 for p in paths)
    original_count = len(paths)
    if minimum > max_anchors:
        regions = [[] for _ in range(9)]
        for path in paths:
            x, y = path["xy"].mean(axis=0)
            cell = min(int(3 * y / shape[0]), 2) * 3 + min(int(3 * x / shape[1]), 2)
            regions[cell].append(path)
        for region in regions:
            region.sort(key=lambda p: (-p["length"], tuple(p["xy"][0])))
        chosen, budget = [], max_anchors
        while any(regions) and budget >= 2:
            for region in regions:
                if not region:
                    continue
                path = region.pop(0)
                cost = 3 if path["closed"] else 2
                if cost <= budget:
                    chosen.append(path)
                    budget -= cost
        paths = chosen
    actual_spacing = spacing
    while sum(len(anchor_positions(p, actual_spacing)) for p in paths) > max_anchors:
        actual_spacing *= 1.1
    return (
        paths,
        actual_spacing,
        {
            "paths_omitted_by_cap": original_count - len(paths),
            "path_length_coverage_after_cap": sum(p["length"] for p in paths)
            / max(total_length, 1e-8),
        },
    )


def perturbation_stability(
    probability, brightness_probability, scale_probability, threshold, tolerance=2
):
    original = skeletonize(probability >= threshold)
    stability = np.zeros_like(probability, dtype=np.float32)
    for perturbed in (brightness_probability, scale_probability):
        centerline = skeletonize(perturbed >= threshold)
        if centerline.any():
            matched = ndi.distance_transform_edt(~centerline) <= tolerance
            stability[original] += matched[original].astype(np.float32) / 2
    return stability


def build_graph(
    probability,
    stability,
    threshold,
    spacing=8,
    max_anchors=1024,
    junction_margin=1,
    min_length=4,
):
    height, width = probability.shape
    binary = probability >= threshold
    skeleton = skeletonize(binary)
    paths, excluded = ordered_paths(skeleton, junction_margin, min_length)
    pre_cap = len(paths)
    paths, actual_spacing, cap = cap_paths(
        paths, probability.shape, max_anchors, spacing
    )
    radius = ndi.distance_transform_edt(binary)
    (
        coords,
        geometry,
        path_ids,
        arc_positions,
        path_lengths,
        closed_flags,
        endpoint_distances,
    ) = [], [], [], [], [], [], []
    edges, attributes, edge_weights = [], [], []
    offset = 0
    for path_id, path in enumerate(paths):
        positions = anchor_positions(path, actual_spacing)
        xy, arc, length = path["xy"], path["arc"], path["length"]
        sampled = np.column_stack(
            [np.interp(positions, arc, xy[:, c]) for c in range(2)]
        )
        delta = min(1.0, length / 4)
        before, after = positions - delta, positions + delta
        if path["closed"]:
            before, after = before % length, after % length
        else:
            before, after = np.clip(before, 0, length), np.clip(after, 0, length)
        tangent = np.column_stack(
            [
                np.interp(after, arc, xy[:, c]) - np.interp(before, arc, xy[:, c])
                for c in range(2)
            ]
        )
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(1e-8)
        radii = ndi.map_coordinates(radius, sampled[:, ::-1].T, order=1, mode="nearest")
        coords.extend(sampled / np.array([width - 1, height - 1]) * 2 - 1)
        geometry.extend(
            np.column_stack([radii / max(width, height), tangent, positions / length])
        )
        path_ids.extend([path_id] * len(positions))
        arc_positions.extend(positions)
        path_lengths.extend([length] * len(positions))
        closed_flags.extend([path["closed"]] * len(positions))
        endpoint_distances.extend(
            np.full(len(positions), np.inf)
            if path["closed"]
            else np.minimum(positions, length - positions)
        )
        count = len(positions) if path["closed"] else len(positions) - 1
        for i in range(count):
            j = (i + 1) % len(positions)
            end = positions[j] if j else length
            selection = (arc >= positions[i] - 1e-6) & (arc <= end + 1e-6)
            if not selection.any():
                selection[np.argmin(abs(arc - (positions[i] + end) / 2))] = True
            pixels = xy[selection].astype(int)
            p = probability[pixels[:, 1], pixels[:, 0]]
            s = stability[pixels[:, 1], pixels[:, 0]]
            q = float(p.mean() * s.mean())
            ti, tj = tangent[i], tangent[j]
            turn = (
                math.atan2(ti[0] * tj[1] - ti[1] * tj[0], float(np.dot(ti, tj)))
                / math.pi
            )
            ratio = math.log((radii[j] + 1e-6) / (radii[i] + 1e-6))
            segment_length = (end - positions[i]) / max(width, height)
            edges.extend([(offset + i, offset + j), (offset + j, offset + i)])
            attributes.extend(
                [(segment_length, turn, ratio), (segment_length, -turn, -ratio)]
            )
            edge_weights.extend([q, q])
        offset += len(positions)
    edge_index = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    edge_q = np.asarray(edge_weights, dtype=np.float32)
    node_q, degree = np.zeros(offset, np.float32), np.zeros(offset, np.float32)
    if len(edge_q):
        np.add.at(node_q, edge_index[1], edge_q)
        np.add.at(degree, edge_index[1], 1)
        node_q /= np.maximum(degree, 1)
    graph = {
        "coords": np.asarray(coords, np.float32).reshape(-1, 2),
        "geometry": np.asarray(geometry, np.float32).reshape(-1, 4),
        "edge_index": edge_index,
        "edge_attr": np.asarray(attributes, np.float32).reshape(-1, 3),
        "edge_q": edge_q,
        "node_q": node_q,
        "path_id": np.asarray(path_ids, np.int32),
        "arc_position_input_px": np.asarray(arc_positions, np.float32),
        "path_length_input_px": np.asarray(path_lengths, np.float32),
        "path_closed": np.asarray(closed_flags, bool),
        "endpoint_distance_input_px": np.asarray(endpoint_distances, np.float32),
        "ambiguous_node": np.zeros(offset, bool),
        "excluded_junction_mask_packed": np.packbits(excluded),
        "stability_on_skeleton": stability.astype(np.float16),
    }
    stats = {
        "nodes": offset,
        "directed_edges": len(edges),
        "paths_before_cap": pre_cap,
        "paths": len(paths),
        "closed_paths": sum(p["closed"] for p in paths),
        "skeleton_pixels": int(skeleton.sum()),
        "excluded_junction_pixels": int((skeleton & excluded).sum()),
        "effective_spacing_input_px": actual_spacing,
        "mean_edge_q": float(edge_q.mean()) if len(edge_q) else 0,
        **cap,
    }
    return graph, stats
