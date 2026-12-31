"""Low-poly proxy meshes made by simplifying the model's own surface.

The add-on draws proxors as a flat, transparent mesh with back faces culled,
so what matters is the outline, outward-facing triangles and no hidden
clutter. Everything here works on plain NumPy arrays: world-space ``verts``
``(N, 3)`` and ``tris`` ``(M, 3)``.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import bpy  # type: ignore
import numpy as np
from mathutils import Vector  # type: ignore
from mathutils.bvhtree import BVHTree  # type: ignore

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Object types that can show a surface. ``EMPTY`` is included because a
#: collection instance is an empty that draws other objects.
GEOMETRY_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "META", "EMPTY"})
_SURFACE_TYPES = GEOMETRY_TYPES - {"EMPTY"}

#: Triangles in a finished proxy (roughly 40 KB as ``.prxc``).
TARGET_TRIANGLES = 3000
#: A result above ``TARGET_TRIANGLES`` times this means the collapse got stuck.
MAX_OVERSHOOT = 2.0
#: Below this outline match the caller should also try the voxel method.
GOOD_MATCH = 0.95

# Instanced models are thinned out above this many triangles.
_MAX_SOURCE_TRIANGLES = 1_500_000
_MIN_THINNED_COPIES = 50
# First pass keeps some spare triangles, because hidden ones are removed next.
_FIRST_PASS_FACTOR = 4
_WELD_FACTOR = 1e-5
_MIN_TRIANGLES = 4
_EPSILON = 1e-20

# Loose pieces: budget per piece, and how far kept pieces may grow.
_TRIANGLES_PER_PIECE = 6
_BIG_PIECE_AREA_SHARE = 1 / 200
_MAX_PIECE_SCALE = 3.0

# Pieces hidden inside the model are found by looking at it from many sides.
_TRIANGLES_PER_VISIBLE_PIECE = 24
_LOOK_DIRECTIONS = 14
_LOOK_RESOLUTION = 160
_LOOK_SAMPLES = 400_000
# Grids (cells per model size) that merge touching parts Decimate cannot join.
_MERGE_GRIDS = (512, 256, 128, 64, 32)
_STUCK_FACTOR = 1.25

# Outline comparison.
_OUTLINE_VIEWS = ((10, 15), (55, 15), (100, 15), (145, 15), (30, 80))
_OUTLINE_RESOLUTION = 72
_OUTLINE_SAMPLES = 150_000
_DENSITY_RESOLUTION = 216
_DENSITY_SAMPLES = 500_000
_DENSITY_BLOCKS = 12
_CLEARLY_BETTER = 0.01
_NEARLY_PERFECT = 0.97

# Visibility rays.
_RAY_COUNT = 24
_GRAZING = 0.08
_FACE_PROBES = ((1 / 3, 1 / 3, 1 / 3), (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8))


def _sphere_directions(count: int) -> np.ndarray:
    """Return *count* evenly spread unit vectors."""
    index = np.arange(count) + 0.5
    z = 1 - 2 * index / count
    radius = np.sqrt(1 - z * z)
    angle = np.pi * (1 + 5**0.5) * index
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


_RAYS = _sphere_directions(_RAY_COUNT)

# ===========================================================================
# Reading what is visible
# ===========================================================================


def _read_mesh(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    mesh.calc_loop_triangles()
    verts = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return verts.reshape(-1, 3).astype(np.float64), tris.reshape(-1, 3)


def _read_evaluated(obj_eval: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the triangles of an evaluated object, or ``None`` without a surface."""
    try:
        mesh = obj_eval.to_mesh()
    except RuntimeError:  # e.g. a curve without any geometry
        return None
    if mesh is None:
        return None
    try:
        verts, tris = _read_mesh(mesh)
    finally:
        obj_eval.to_mesh_clear()
    return (verts, tris) if len(tris) else None


def _wanted_instances(depsgraph: Any, wanted: set[int]):
    """Yield visible depsgraph entries that belong to the *wanted* objects."""
    for instance in depsgraph.object_instances:
        obj = instance.object
        if obj is None or obj.type not in _SURFACE_TYPES or not instance.show_self:
            continue
        owner = instance.parent if instance.is_instance else obj
        if owner is not None and owner.original.as_pointer() in wanted:
            yield instance


def _scene_depsgraphs(wanted: set[int], context: Any):
    """Yield an up-to-date depsgraph for every scene that holds a *wanted* object."""
    for scene in bpy.data.scenes:
        if not any(obj.as_pointer() in wanted for obj in scene.objects):
            continue
        if scene == context.scene:
            yield context.evaluated_depsgraph_get()
            continue
        depsgraph = scene.view_layers[0].depsgraph
        if depsgraph is not None:
            depsgraph.update()
            yield depsgraph


def _place_copies(groups: list[tuple[np.ndarray, np.ndarray, list[np.ndarray]]]) -> tuple[np.ndarray, np.ndarray]:
    """Write every copy of every mesh into one world-space mesh."""
    total = sum(len(tris) * len(matrices) for _verts, tris, matrices in groups)
    rng = np.random.default_rng(1)
    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    offset = 0
    for verts, tris, matrices in groups:
        placed = matrices
        if total > _MAX_SOURCE_TRIANGLES and len(matrices) > _MIN_THINNED_COPIES:
            count = max(_MIN_THINNED_COPIES, int(len(matrices) * _MAX_SOURCE_TRIANGLES / total))
            placed = [matrices[i] for i in rng.permutation(len(matrices))[:count]]
        for matrix in placed:
            all_verts.append(verts @ matrix[:3, :3].T + matrix[:3, 3])
            mirrored = np.linalg.det(matrix[:3, :3]) < 0
            all_tris.append((tris[:, [0, 2, 1]] if mirrored else tris).astype(np.int64) + offset)
            offset += len(verts)
    return np.concatenate(all_verts), np.concatenate(all_tris)


def collect_visible_geometry(objects: list, context: Any = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the surface that *objects* show in the viewport.

    Covers modifiers, curves, text and instances (Geometry Nodes, particles,
    collections). Hidden objects such as boolean cutters are left out.

    Args:
        objects: Objects that make up the model.
        context: Optional Blender context override.

    Returns:
        World-space ``(verts, tris)``, or ``None`` when nothing is visible.
    """
    wanted = {obj.as_pointer() for obj in objects if obj is not None}
    groups: dict[tuple, tuple[np.ndarray, np.ndarray, list[np.ndarray]] | None] = {}
    seen: set[tuple] = set()
    for depsgraph in _scene_depsgraphs(wanted, context or bpy.context):
        for instance in _wanted_instances(depsgraph, wanted):
            obj = instance.object
            key = (obj.original.as_pointer(), obj.data.as_pointer() if obj.data else 0)
            matrix = np.array(instance.matrix_world, dtype=np.float64)
            placement = (key, matrix.round(6).tobytes())
            if placement in seen:
                continue
            seen.add(placement)
            if key not in groups:
                surface = _read_evaluated(obj)
                groups[key] = (surface[0], surface[1], []) if surface else None
            group = groups[key]
            if group is not None:
                group[2].append(matrix)
    filled = [group for group in groups.values() if group is not None]
    return _place_copies(filled) if filled else None


# ===========================================================================
# Mesh helpers
# ===========================================================================


def new_mesh_object(verts: np.ndarray, tris: np.ndarray, name: str = "_proxor_tmp") -> Any:
    """Create an unlinked mesh object; free it with :func:`remove_mesh_object`."""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", np.asarray(verts, dtype=np.float32).ravel())
    mesh.loops.add(len(tris) * 3)
    mesh.loops.foreach_set("vertex_index", np.asarray(tris, dtype=np.int32).ravel())
    mesh.polygons.add(len(tris))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(tris) * 3, 3, dtype=np.int32))
    if bpy.app.version < (3, 6, 0):  # derived from loop_start in newer versions
        mesh.polygons.foreach_set("loop_total", np.full(len(tris), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    return bpy.data.objects.new(name, mesh)


def remove_mesh_object(obj: Any) -> None:
    """Delete a temporary object together with its mesh."""
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)


def compact(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop vertices no triangle uses."""
    used, inverse = np.unique(tris, return_inverse=True)
    return verts[used], inverse.reshape(-1, 3)


def scaled_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Return face normals whose length is twice the triangle area."""
    corner = verts[tris[:, 0]]
    return np.cross(verts[tris[:, 1]] - corner, verts[tris[:, 2]] - corner)


def _unique_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the first index of every distinct ``(N, 3)`` row, and each row's number."""
    base = int(rows.max()) + 1
    if base**3 < np.iinfo(np.int64).max:  # one number per row sorts much faster
        rows = rows.astype(np.int64)
        keys = (rows[:, 0] * base + rows[:, 1]) * base + rows[:, 2]
        _keys, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    else:
        _rows, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def weld(verts: np.ndarray, tris: np.ndarray, tolerance: float = _WELD_FACTOR) -> tuple[np.ndarray, np.ndarray]:
    """Merge coincident vertices and drop collapsed and duplicate triangles."""
    low = verts.min(axis=0)
    size = max(float(np.linalg.norm(verts.max(axis=0) - low)), 1e-12)
    cells = np.round((verts - low) / (size * tolerance)).astype(np.int64)
    first, inverse = _unique_rows(cells)
    tris = inverse[tris]
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    if not len(tris):
        return verts[first], tris
    keep, _inverse = _unique_rows(np.sort(tris, axis=1))
    return verts[first], tris[np.sort(keep)]


def _decimate(verts: np.ndarray, tris: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Collapse edges with Blender's own Decimate modifier."""
    if len(tris) <= target:
        return verts, tris
    obj = new_mesh_object(verts, tris)
    try:
        bpy.context.scene.collection.objects.link(obj)
        modifier = obj.modifiers.new("Decimate", "DECIMATE")
        modifier.ratio = target / len(tris)
        modifier.use_collapse_triangulate = True
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        surface = _read_evaluated(obj.evaluated_get(depsgraph))
    finally:
        with contextlib.suppress(ReferenceError):
            remove_mesh_object(obj)
    return surface or (verts, tris[:0])


def _sample_surface(
    verts: np.ndarray,
    tris: np.ndarray,
    cumulative: np.ndarray,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Spread *count* points by *cumulative* weight; returns points and their triangles."""
    rng = np.random.default_rng(seed)
    chosen = np.searchsorted(cumulative, rng.random(count) * cumulative[-1], side="right")
    chosen = np.minimum(chosen, len(tris) - 1)
    corners = tris[chosen]
    root = np.sqrt(rng.random((count, 1)))
    along = rng.random((count, 1))
    points = verts[corners[:, 0]] * (1 - root) + root * (
        verts[corners[:, 1]] * (1 - along) + verts[corners[:, 2]] * along
    )
    return points, chosen


# ===========================================================================
# Loose pieces
# ===========================================================================


def piece_ids(vertex_count: int, tris: np.ndarray) -> np.ndarray:
    """Number the connected pieces; returns one id per triangle."""
    labels = np.arange(vertex_count)
    while True:
        lowest = labels[tris].min(axis=1)
        updated = labels.copy()
        for corner in range(3):
            np.minimum.at(updated, tris[:, corner], lowest)
            np.minimum.at(updated, labels[tris[:, corner]], lowest)
        updated = updated[updated]
        if np.array_equal(updated, labels):
            return np.unique(labels[tris[:, 0]], return_inverse=True)[1].reshape(-1)
        labels = updated


def _thin_loose_pieces(verts: np.ndarray, tris: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep a random share of too many small pieces, enlarged to cover the same area.

    Decimate cannot go below a few triangles per piece, so leaves, bolts and
    similar parts have to be dropped before it can reach the target.
    """
    piece = piece_ids(len(verts), tris)
    count = int(piece.max()) + 1
    if count * _TRIANGLES_PER_PIECE <= target:
        return verts, tris
    area = np.bincount(piece, np.linalg.norm(scaled_normals(verts, tris), axis=1), count)
    big = area > area.sum() * _BIG_PIECE_AREA_SHARE
    small = np.flatnonzero(~big & (area > 0))
    affordable = max(1, target // _TRIANGLES_PER_PIECE)
    if len(small) <= affordable:
        return verts, tris

    # Weighted choice without repetition: larger pieces are more likely to stay.
    draws = -np.log(1.0 - np.random.default_rng(1).random(len(small))) / area[small]
    kept = np.zeros(count, dtype=bool)
    kept[small[np.argsort(draws)[:affordable]]] = True
    scale = min(_MAX_PIECE_SCALE, math.sqrt(area[small].sum() / area[kept].sum()))

    selected = big[piece] | kept[piece]
    tris, piece = tris[selected], piece[selected]
    owner = np.full(len(verts), -1)
    owner[tris.ravel()] = np.repeat(piece, 3)
    moved = np.flatnonzero(owner >= 0)
    moved = moved[kept[owner[moved]]]
    members = np.maximum(np.bincount(owner[moved], minlength=count), 1)
    centers = np.column_stack([np.bincount(owner[moved], verts[moved, axis], count) / members for axis in range(3)])
    center = centers[owner[moved]]
    verts = verts.copy()
    verts[moved] = center + (verts[moved] - center) * scale
    return compact(verts, tris)


def visible_share(verts: np.ndarray, tris: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Return which share of the visible surface each loose piece makes up."""
    used = verts[np.unique(tris)]
    low, high = used.min(axis=0), used.max(axis=0)
    radius = max(float(np.linalg.norm(high - low)) / 2 * 1.05, 1e-12)
    area = np.cumsum(np.linalg.norm(scaled_normals(verts, tris), axis=1))
    share = np.zeros(int(piece.max()) + 1)
    for index, direction in enumerate(_sphere_directions(_LOOK_DIRECTIONS)):
        points, chosen = _sample_surface(verts, tris, area, _LOOK_SAMPLES, index)
        points = points - (low + high) / 2
        right = np.cross(direction, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        plane = points @ np.column_stack((right, np.cross(right, direction)))
        cells = ((plane / radius + 1) * _LOOK_RESOLUTION / 2).astype(np.int64)
        pixel = cells[:, 0] * _LOOK_RESOLUTION + cells[:, 1]
        order = np.lexsort((points @ direction, pixel))
        nearest = order[np.unique(pixel[order], return_index=True)[1]]
        share += np.bincount(piece[chosen[nearest]], minlength=len(share))
    return share / max(share.sum(), 1.0)


def _drop_hidden_pieces(verts: np.ndarray, tris: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the most visible pieces when there are too many to afford."""
    piece = piece_ids(len(verts), tris)
    count = int(piece.max()) + 1
    affordable = max(1, target // _TRIANGLES_PER_VISIBLE_PIECE)
    if count <= affordable:
        return verts, tris
    share = visible_share(verts, tris, piece)
    keep = np.zeros(count, dtype=bool)
    keep[np.argsort(-share)[:affordable]] = True
    return compact(verts, tris[(keep & (share > 0))[piece]])


# ===========================================================================
# Hidden and flipped faces
# ===========================================================================


def _probe_faces(tree: Any, points: np.ndarray, normals: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """Return which faces see the outside from their front and from their back."""
    facing = normals @ _RAYS.T
    order = np.argsort(-np.abs(facing), axis=1)
    rays = [Vector(ray) for ray in _RAYS]
    front = np.zeros(len(points), dtype=bool)
    back = np.zeros(len(points), dtype=bool)
    for index in range(len(points)):
        above = Vector(points[index] + normals[index] * offset)
        below = Vector(points[index] - normals[index] * offset)
        for ray in order[index]:
            side = facing[index, ray]
            if abs(side) < _GRAZING or (front[index] and back[index]):
                break
            if side > 0 and not front[index]:
                front[index] = tree.ray_cast(above, rays[ray])[0] is None
            elif side < 0 and not back[index]:
                back[index] = tree.ray_cast(below, rays[ray])[0] is None
    return front, back


def _visible_sides(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tell for every triangle whether its front and back can be seen from outside."""
    normals = scaled_normals(verts, tris)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPSILON)
    offset = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) * 1e-5
    tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
    front = np.zeros(len(tris), dtype=bool)
    back = np.zeros(len(tris), dtype=bool)
    for weights in _FACE_PROBES:  # corners are only tried while a face looks hidden
        todo = np.flatnonzero(~(front | back))
        if not len(todo):
            break
        points = np.einsum("ijk,j->ik", verts[tris[todo]], np.array(weights))
        front[todo], back[todo] = _probe_faces(tree, points, normals[todo], offset)
    return front, back


def _visible_draft(verts: np.ndarray, tris: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Simplify part of the way and drop hidden faces.

    Args:
        verts: World-space vertices.
        tris: Vertex indices per triangle.
        target: Triangles the finished proxy should have.

    Returns:
        ``(verts, tris, target)`` with the target lowered for sheets such as
        leaves and cloth, which are drawn from both sides and cost double.
    """
    source = verts, tris
    enough = target * _FIRST_PASS_FACTOR
    verts, tris = _decimate(*source, enough)
    for grid in _MERGE_GRIDS:
        if len(tris) <= enough * _STUCK_FACTOR:
            break
        verts, tris = _decimate(*weld(*source, 1 / grid), enough)
    if not target < len(tris) <= enough * MAX_OVERSHOOT:
        return verts, tris[:0] if len(tris) > target else tris, target
    front, back = _visible_sides(verts, tris)
    seen = front | back
    if np.count_nonzero(seen) < _MIN_TRIANGLES:
        return verts, tris, target
    target = max(_MIN_TRIANGLES, int(target / (1 + (front & back)[seen].mean())))
    verts, tris = compact(verts, tris[seen])
    return verts, tris, target


def _face_outward(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop hidden faces and turn or double the others so they show from outside."""
    if not len(tris):
        return verts, tris
    front, back = _visible_sides(verts, tris)
    # The back side gets its own vertices, so its normals do not cancel the front's.
    both = np.concatenate((tris[front], tris[back][:, [0, 2, 1]] + len(verts)))
    if len(both) < _MIN_TRIANGLES:
        return verts, tris
    return compact(np.concatenate((verts, verts)), both)


# ===========================================================================
# Outline comparison
# ===========================================================================


class OutlineReference:
    """Outline of the original model, used to score proxies against it."""

    def __init__(self, verts: np.ndarray, tris: np.ndarray) -> None:
        used = verts[np.unique(tris)]
        low, high = used.min(axis=0), used.max(axis=0)
        self._center = (low + high) / 2
        self._radius = max(float(np.linalg.norm(high - low)) / 2 * 1.05, 1e-12)
        self._masks = self._outlines(verts, tris, culled=False)
        self._density = self._local_density(verts, tris, culled=False)

    def _outlines(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        *,
        culled: bool,
        side: int = _OUTLINE_RESOLUTION,
        samples: int = _OUTLINE_SAMPLES,
    ) -> np.ndarray:
        normals = scaled_normals(verts, tris)
        area = np.linalg.norm(normals, axis=1)
        masks = np.zeros((len(_OUTLINE_VIEWS), side * side), dtype=bool)
        for index, (azimuth, elevation) in enumerate(_OUTLINE_VIEWS):
            a, e = math.radians(azimuth), math.radians(elevation)
            view = -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            right = np.array([-math.sin(a), math.cos(a), 0.0])
            # Culled faces are not drawn, exactly as in the viewport.
            total = np.cumsum(np.where(normals @ view < 0, area, 0.0) if culled else area)
            if total[-1] <= 0:
                continue
            points, _chosen = _sample_surface(verts, tris, total, samples, index)
            plane = (points - self._center) @ np.column_stack((right, np.cross(right, view)))
            cells = np.floor((plane / self._radius + 1) * side / 2).astype(np.int64)
            cells = cells[((cells >= 0) & (cells < side)).all(axis=1)]
            masks[index, cells[:, 0] * side + cells[:, 1]] = True
        return masks

    def _local_density(self, verts: np.ndarray, tris: np.ndarray, *, culled: bool) -> np.ndarray:
        side, blocks = _DENSITY_RESOLUTION, _DENSITY_BLOCKS
        masks = self._outlines(verts, tris, culled=culled, side=side, samples=_DENSITY_SAMPLES)
        return masks.reshape(-1, blocks, side // blocks, blocks, side // blocks).mean(axis=(2, 4))

    def coverage(self, verts: np.ndarray, tris: np.ndarray) -> float:
        """Return how much of the picture a proxy fills, relative to the original."""
        return float(self._local_density(verts, tris, culled=True).sum() / max(self._density.sum(), _EPSILON))

    def density_match(self, verts: np.ndarray, tris: np.ndarray) -> float:
        """Return how well a proxy is as dense as the original everywhere, from 0 to 1.

        Unlike :meth:`match` this suits foliage: single leaves need not line up,
        but a solid blob in place of a sparse crown scores low.
        """
        if not len(tris):
            return 0.0
        density = self._local_density(verts, tris, culled=True)
        both = np.maximum(density, self._density).sum()
        return float(np.minimum(density, self._density).sum() / max(both, _EPSILON))

    def match(self, verts: np.ndarray, tris: np.ndarray) -> float:
        """Return how well a proxy covers the original outline, from 0 to 1."""
        if not len(tris):
            return 0.0
        masks = self._outlines(verts, tris, culled=True)
        return float(np.count_nonzero(masks & self._masks) / max(np.count_nonzero(masks | self._masks), 1))


# ===========================================================================
# Public entry points
# ===========================================================================


def _best_shell(
    verts: np.ndarray,
    tris: np.ndarray,
    reference: OutlineReference,
    target: int,
) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """Return the visible shell that matches the outline best, and its match."""
    welded = weld(verts, tris)
    best, best_match = (verts, tris[:0]), 0.0
    if not len(welded[1]):
        return best, best_match

    def attempts() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        *draft, budget = _visible_draft(*_drop_hidden_pieces(*welded, target), target)
        yield _decimate(*draft, budget)
        for grid in _MERGE_GRIDS:
            if len(draft[1]):
                yield _decimate(*weld(*draft, 1 / grid), budget)
        *draft, budget = _visible_draft(*_thin_loose_pieces(*welded, target), target)
        yield _decimate(*draft, budget)

    for attempt in attempts():
        shell = _face_outward(*attempt)
        match = reference.match(*shell) if len(shell[1]) <= target * MAX_OVERSHOOT else 0.0
        if match > best_match:
            best, best_match = shell, match
        if best_match >= _NEARLY_PERFECT:
            break
    return best, best_match


def simplify(
    verts: np.ndarray,
    tris: np.ndarray,
    reference: OutlineReference,
    target: int = TARGET_TRIANGLES,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simplify a model to about *target* triangles.

    Args:
        verts: World-space vertices.
        tris: Vertex indices per triangle.
        reference: Outline of the same model.
        target: Triangles to aim for.

    Returns:
        ``(verts, tris, match)``. ``tris`` is empty and ``match`` is 0 when the
        model cannot be simplified this way.
    """
    limit = target * MAX_OVERSHOOT
    shell, shell_match = _best_shell(verts, tris, reference, target)
    small = len(tris) <= target
    if shell_match >= _NEARLY_PERFECT and not small:
        return shell[0], shell[1], shell_match

    plain = compact(*_decimate(verts, tris, target))
    plain_match = reference.match(*plain) if len(plain[1]) <= limit else 0.0
    # Small models stay as they are, larger ones prefer the uncluttered shell.
    use_plain = plain_match >= shell_match - _CLEARLY_BETTER if small else plain_match > shell_match + _CLEARLY_BETTER
    best, match = (plain, plain_match) if use_plain else (shell, shell_match)
    return best[0], best[1] if match > 0 else best[1][:0], match


def smooth_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Return area-weighted unit vertex normals."""
    faces = scaled_normals(verts, tris)
    normals = np.zeros_like(verts)
    for corner in range(3):
        np.add.at(normals, tris[:, corner], faces)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), _EPSILON)


def edges(tris: np.ndarray) -> np.ndarray:
    """Return the unique edges as ``(E, 2)`` vertex indices."""
    pairs = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    return np.unique(np.sort(pairs, axis=1), axis=0)


__all__ = [
    "GEOMETRY_TYPES",
    "GOOD_MATCH",
    "OutlineReference",
    "collect_visible_geometry",
    "compact",
    "edges",
    "new_mesh_object",
    "piece_ids",
    "remove_mesh_object",
    "scaled_normals",
    "simplify",
    "smooth_normals",
    "visible_share",
    "weld",
]
