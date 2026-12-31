"""Proxies for trees and other models made of thousands of tiny parts.

Decimate cannot simplify leaves that are already a few triangles each, and a
voxel surface turns a crown into a solid blob. Here branches become crossed
ribbons and a random share of the leaves become flat cards, enlarged until
they fill as much of the picture as the original does.
"""

from __future__ import annotations

import numpy as np

from . import simplify

#: Triangles in a finished foliage proxy.
TARGET_TRIANGLES = 6000
#: Below this density match the caller should use another method.
GOOD_DENSITY = 0.85

# Foliage: even this many of the most visible pieces show less than this share.
_MAIN_PIECES = 500
_MAIN_PIECES_SHARE = 0.8

# Branches are cut along a grid with this many cells per model size.
_CELLS = 22
_BRANCH_AREA_SHARE = 1 / 200
_BRANCH_BUDGET = 0.4
_BRANCH_OVERLAP = 1.15
# From standard deviation to half the size, for flat and for round parts.
_FLAT_HALF_SIZE = 1.75
_ROUND_HALF_SIZE = 1.3

_CARD_TRIANGLES = 4  # one quad, seen from both sides
_MIN_CARD_ASPECT = 0.05
_CARD_SIZE_LIMIT = 1 / 40
_CARD_SCALES = (0.7, 12.0)
_CARD_SCALE_STEPS = 7


def _principal_axes(
    verts: np.ndarray,
    tris: np.ndarray,
    label: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return center, axes (longest first), spread along them and area per label."""
    weight = np.linalg.norm(simplify.scaled_normals(verts, tris), axis=1)
    area = np.maximum(np.bincount(label, weight, count), 1e-20)
    middle = verts[tris].mean(axis=1)
    center = np.column_stack([np.bincount(label, weight * middle[:, axis], count) for axis in range(3)])
    center /= area[:, None]
    offset = verts[tris] - center[label][:, None]
    covariance = np.empty((count, 3, 3))
    for row in range(3):
        for column in range(3):
            product = (offset[:, :, row] * offset[:, :, column]).mean(axis=1)
            covariance[:, row, column] = np.bincount(label, weight * product, count) / area
    values, vectors = np.linalg.eigh(covariance)
    return center, vectors[:, :, ::-1], np.sqrt(np.maximum(values[:, ::-1], 0)), area


def _two_sided_quads(corners: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Build one quad per row from four corner arrays, facing both ways."""
    count = len(corners[0])
    first = np.arange(count)[:, None] * 4
    front = np.concatenate((first + np.array([0, 1, 2]), first + np.array([0, 2, 3])))
    verts = np.stack(corners, axis=1).reshape(-1, 3)
    # The back side gets its own vertices, so its normals do not cancel the front's.
    return np.concatenate((verts, verts)), np.concatenate((front, front[:, [0, 2, 1]] + len(verts)))


def _join(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate((first[0], second[0])), np.concatenate((first[1], second[1] + len(first[0])))


def _ribbons(center: np.ndarray, axes: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build two crossed ribbons along every branch segment."""
    along = axes[:, :, 0] * (spread[:, 0] * _FLAT_HALF_SIZE * _BRANCH_OVERLAP)[:, None]
    crossed = []
    for axis in (1, 2):
        across = axes[:, :, axis] * (spread[:, axis] * _ROUND_HALF_SIZE)[:, None]
        corners = (center - along - across, center + along - across, center + along + across, center - along + across)
        crossed.append(_two_sided_quads(corners))
    return _join(*crossed)


def _cards(
    center: np.ndarray,
    axes: np.ndarray,
    spread: np.ndarray,
    scale: float,
    limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one diamond per leaf. Growing widens thin parts before it lengthens them."""
    length = np.maximum(spread[:, 0] * _FLAT_HALF_SIZE, limit * 1e-3)
    width = np.maximum(spread[:, 1] * _FLAT_HALF_SIZE, length * _MIN_CARD_ASPECT)
    wider = np.minimum(width * scale**2, length)
    longer = length * np.maximum(scale**2 * width / wider, 1.0) if scale > 1 else length * scale
    longer = np.minimum(longer, np.maximum(length, limit))
    # What the length limit cut off goes into the width.
    wider = np.minimum(length * width * scale**2 / longer, np.maximum(width, limit))
    along = axes[:, :, 0] * longer[:, None]
    across = axes[:, :, 1] * wider[:, None]
    return _two_sided_quads((center - along, center - across, center + along, center + across))


def is_foliage(verts: np.ndarray, tris: np.ndarray, piece: np.ndarray) -> bool:
    """Tell whether a model is made of too many equally visible loose pieces."""
    if int(piece.max()) < _MAIN_PIECES:
        return False
    share = np.sort(simplify.visible_share(verts, tris, piece))[::-1]
    return float(share[:_MAIN_PIECES].sum()) < _MAIN_PIECES_SHARE


def simplify_foliage(
    verts: np.ndarray,
    tris: np.ndarray,
    reference: simplify.OutlineReference,
    target: int = TARGET_TRIANGLES,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Turn a plant into branch ribbons and leaf cards.

    Args:
        verts: World-space vertices.
        tris: Vertex indices per triangle.
        reference: Outline of the same model.
        target: Triangles to aim for.

    Returns:
        ``(verts, tris)``, or ``None`` when the model is not foliage or the
        cards do not resemble it.
    """
    verts, tris = simplify.weld(verts, tris)
    if not len(tris):
        return None
    piece = simplify.piece_ids(len(verts), tris)
    if not is_foliage(verts, tris, piece):
        return None

    low, high = verts.min(axis=0), verts.max(axis=0)
    size = float(np.linalg.norm(high - low))
    count = int(piece.max()) + 1
    _center, _axes, spread, area = _principal_axes(verts, tris, piece, count)
    branch = area > area.sum() * _BRANCH_AREA_SHARE

    # Cut everything longer than a cell, so that bends and forks survive.
    cell = np.floor((verts[tris].mean(axis=1) - low) / (size / _CELLS)).astype(np.int64)
    cell = cell @ np.array([1, _CELLS + 1, (_CELLS + 1) ** 2]) + 1
    long = spread[:, 0] * _FLAT_HALF_SIZE > size / _CELLS
    segment = piece * (_CELLS + 2) ** 3 + np.where(long[piece], cell, 0)
    segment = np.unique(segment, return_inverse=True)[1].reshape(-1)
    count = int(segment.max()) + 1
    center, axes, spread, area = _principal_axes(verts, tris, segment, count)
    is_branch = np.zeros(count, dtype=bool)
    is_branch[segment] = branch[piece]

    branches = np.flatnonzero(is_branch)
    affordable = int(target * _BRANCH_BUDGET) // (2 * _CARD_TRIANGLES)
    branches = branches[np.argsort(-area[branches])[:affordable]]
    leaves = np.flatnonzero(~is_branch)
    affordable = target // _CARD_TRIANGLES - 2 * len(branches)
    # Weighted choice without repetition: larger leaves are more likely to stay.
    draws = -np.log(1.0 - np.random.default_rng(1).random(len(leaves))) / area[leaves]
    leaves = leaves[np.argsort(draws)[:affordable]]

    wood = _ribbons(center[branches], axes[branches], spread[branches])
    smallest, largest = _CARD_SCALES
    result = wood
    for _step in range(_CARD_SCALE_STEPS):
        scale = (smallest * largest) ** 0.5
        cards = _cards(center[leaves], axes[leaves], spread[leaves], scale, size * _CARD_SIZE_LIMIT)
        result = _join(wood, cards)
        result = np.clip(result[0], low, high), result[1]
        if reference.coverage(*result) < 1:
            smallest = scale
        else:
            largest = scale
    return result if reference.density_match(*result) >= GOOD_DENSITY else None


__all__ = ["GOOD_DENSITY", "TARGET_TRIANGLES", "is_foliage", "simplify_foliage"]
