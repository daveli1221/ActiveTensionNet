# Isolated snapshot of /Users/daveli/Documents/GitHub/ActiveTensionNet/atn_model.py
# captured 2026-11-23 for running_atn_isogonal_pbc.ipynb; original left untouched.
# atn_model.py
#
# Active Tension Network model — no T1 transitions.
#
# Edges can shrink to tau_min (where they stay until tension increases again).
# Topology is fixed for the entire simulation.

import numpy as np
from contextlib import contextmanager
import warnings
from dataclasses import dataclass, replace
from scipy.optimize import least_squares
from scipy.linalg import expm
from scipy.spatial import Delaunay, ConvexHull
from pathlib import Path


# -----------------------------
# Data container
# -----------------------------

@dataclass
class ATNResult:
    cell_centers_tension_space: np.ndarray   # (N, 2) nodes of the tension triangulation
    edges: np.ndarray                        # (E, 2) edge list on cell adjacency graph
    triangles: np.ndarray                    # (T, 3) triangles in the tension triangulation
    tensions: np.ndarray                     # (E,) target edge lengths / tension magnitudes
    tricellular_junctions: np.ndarray        # (T, 2) circumcenters of triangles
    cell_polygons: dict                      # node_id -> (k,2) polygon vertices
    edge_to_triangles: dict                  # sorted edge tuple -> list of adjacent triangle ids
    force_balance_residuals: np.ndarray      # (T,) norm of sum_cyc tau_ij n_ij at each junction
    n_crossings: int = 0                     # number of crossing edge pairs (0 = healthy geometry)
    n_clamped: int = 0                       # number of junctions clamped to centroid (obtuse triangles)
    periodic: bool = False                   # True when topology came from periodic tiling
    box: np.ndarray = None                   # (2,) rectangular periodic box lengths
    triangle_shifts: np.ndarray = None       # optional/dynamic (T,3,2) image shifts for triangle vertices
    rest_lengths: np.ndarray = None          # (E,) dynamic L0_ij for mechanosensitive remodeling
    active_tensions: np.ndarray = None       # (E,) persistent remodeled Lambda_ij
    applied_tensions: np.ndarray = None      # (E,) temporary applied Lambda^a_ij
    strains: np.ndarray = None               # (E,) (L_ij - L0_ij) / L0_ij
    n_edges_above_threshold: int = 0
    n_edges_below_threshold: int = 0
    mechanical_energy: float = np.nan


@dataclass
class MechanosensitiveRemodelingParameters:
    rest_length_relaxation_rate: float = 1.0      # k_L
    extension_remodeling_rate: float = 1.0        # k_e
    contraction_remodeling_rate: float = 1.0      # k_c
    critical_strain: float = 0.1                  # epsilon_c
    baseline_active_tension: float = 1.0          # Lambda_0
    vertex_drag: float = 1.0                      # mu; retained for finite-rate vertex models
    remodeling_enabled: bool = True
    active_tension_lower_bound: float = None
    new_edge_initial_tension: str = "baseline"    # 'baseline' or 'local_mean' for future T1 support


@dataclass
class RectangularTensionPulse:
    edge_indices: object
    amplitude: float
    t_on: float
    t_off: float


# -----------------------------
# Geometry helpers
# -----------------------------

def pick_anchor1(points, anchor0=0):
    """
    Pick a second anchor point for gauge fixing: the point farthest from anchor0
    along the x-axis. Ensures the gauge axis is well-defined regardless of lattice size.
    """
    x_distances = np.abs(points[:, 0] - points[anchor0, 0])
    x_distances[anchor0] = -1
    return int(np.argmax(x_distances))


def hexagonal_patch_points(n_layers=4, a=1.0):
    """
    Build a hexagonal patch of a triangular lattice.

    n_layers : radius of hexagon (number of rings around center)
    a        : lattice spacing
    """
    pts = []
    for q in range(-n_layers, n_layers + 1):
        for r in range(-n_layers, n_layers + 1):
            s = -q - r
            if abs(s) <= n_layers:
                x = a * (q + 0.5 * r)
                y = a * (np.sqrt(3) / 2 * r)
                pts.append([x, y])
    pts = np.array(pts)
    pts -= pts.mean(axis=0)
    return pts


def triangulation_from_points(points):
    """
    Delaunay triangulation of the lattice points.
    Returns triangles (T,3) and unique undirected edges (E,2).
    """
    tri = Delaunay(points)
    triangles = tri.simplices.copy()
    edge_set = set()
    for t in triangles:
        for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            edge_set.add(tuple(sorted(e)))
    edges = np.array(sorted(edge_set), dtype=int)
    return triangles, edges


def periodic_lattice_points(nx=8, ny=8, a=1.0):
    """
    Triangular-lattice seed points inside one rectangular periodic box.

    The staggered rows match across the y seam only when ny is even.
    """
    if ny % 2 != 0:
        raise ValueError("Use even ny so staggered rows match across the top/bottom seam.")

    dy = np.sqrt(3.0) / 2.0 * a
    box = np.array([nx * a, ny * dy], dtype=float)

    points = []
    for j in range(ny):
        row_shift = 0.5 * a * (j % 2)
        for i in range(nx):
            x = (i * a + row_shift) % box[0]
            y = j * dy
            points.append([x, y])

    return np.array(points, dtype=float), box


def make_periodic_copies(points, box):
    """
    Build a temporary 3-by-3 tiled point cloud for periodic Delaunay.

    Copied points are only used to discover boundary-crossing neighbours.
    """
    shifts = np.array(
        [[sx, sy] for sy in [-1, 0, 1] for sx in [-1, 0, 1]],
        dtype=int,
    )

    extended_points = []
    original_ids = []
    tile_shifts = []
    is_central = []

    for shift in shifts:
        shifted = points + shift * box
        extended_points.append(shifted)
        original_ids.append(np.arange(len(points)))
        tile_shifts.append(np.repeat(shift[None, :], len(points), axis=0))
        is_central.append(np.repeat(np.all(shift == 0), len(points)))

    return (
        np.vstack(extended_points),
        np.concatenate(original_ids),
        np.vstack(tile_shifts),
        np.concatenate(is_central),
    )


def collect_periodic_edges(triangles_ext, original_ids, is_central):
    """
    Convert expanded-domain Delaunay edges to central-domain connectivity.

    Copied vertices are temporary. Edges that touch the central tile are kept,
    and every endpoint is mapped back to its original central-domain id.
    """
    edge_set = set()

    for tri_ext in triangles_ext:
        for a_ext, b_ext in [(tri_ext[0], tri_ext[1]), (tri_ext[1], tri_ext[2]), (tri_ext[2], tri_ext[0])]:
            if not (is_central[a_ext] or is_central[b_ext]):
                continue

            a = int(original_ids[a_ext])
            b = int(original_ids[b_ext])
            if a == b:
                continue

            if a < b:
                key = (a, b)
            else:
                key = (b, a)
            edge_set.add(key)

    edges = np.array(sorted(edge_set), dtype=int)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    return edges[order]


def collect_periodic_triangles(triangles_ext, original_ids, is_central):
    """
    Convert expanded-domain Delaunay triangles to central-domain connectivity.

    Triangle image shifts are recomputed later from current coordinates with
    minimum_image_triangle_shifts().
    """
    triangle_set = set()

    for tri_ext in triangles_ext:
        if not np.any(is_central[tri_ext]):
            continue

        ids = original_ids[tri_ext].astype(int)
        if len(set(ids.tolist())) < 3:
            continue

        triangle_set.add(tuple(sorted(ids.tolist())))

    triangles = np.array(sorted(triangle_set), dtype=int)
    order = np.lexsort((triangles[:, 2], triangles[:, 1], triangles[:, 0]))
    return triangles[order]


def periodic_triangulation_from_points(points, box):
    """
    Build PBC topology by running Delaunay on a temporary 3-by-3 tiled domain.
    """
    extended_points, original_ids, tile_shifts, is_central = make_periodic_copies(points, box)
    tri = Delaunay(extended_points)
    triangles_ext = tri.simplices.copy()
    edges = collect_periodic_edges(
        triangles_ext, original_ids, is_central
    )
    triangles = collect_periodic_triangles(
        triangles_ext, original_ids, is_central
    )
    return triangles, edges


def minimum_image_vectors(points, edges, box):
    """
    Shortest rectangular-PBC displacement for each edge.

    d = r_j - r_i
    cd = round(d / L)
    d = d - L * cd
    """
    d = points[edges[:, 1]] - points[edges[:, 0]]
    cd = np.round(d / box)
    return d - box * cd


def edge_vectors(points, edges, box=None):
    if box is None:
        return points[edges[:, 1]] - points[edges[:, 0]]
    return minimum_image_vectors(points, edges, box)


def base_edge_lengths(points, edges, box=None):
    d = edge_vectors(points, edges, box=box)
    return np.linalg.norm(d, axis=1)


def edge_strains(edge_lengths, rest_lengths):
    edge_lengths = np.asarray(edge_lengths, dtype=float)
    rest_lengths = np.asarray(rest_lengths, dtype=float)
    if np.any(rest_lengths <= 0.0):
        raise ValueError("All rest lengths must be positive to compute strain.")
    return (edge_lengths - rest_lengths) / rest_lengths


def mechanosensitive_remodeling_rates(edge_lengths, rest_lengths, active_tensions, params):
    """
    Local Staddon-style remodeling rates from the pre-update edge state.

    Rest lengths relax continuously toward the current length. Persistent active
    tension remodels only outside +/- critical_strain.
    """
    lengths = np.asarray(edge_lengths, dtype=float)
    rest = np.asarray(rest_lengths, dtype=float)
    active = np.asarray(active_tensions, dtype=float)
    if lengths.shape != rest.shape or lengths.shape != active.shape:
        raise ValueError("edge_lengths, rest_lengths, and active_tensions must have matching shapes.")

    strain = edge_strains(lengths, rest)
    d_length = params.rest_length_relaxation_rate * (lengths - rest)
    d_tension = np.zeros_like(active)

    if params.remodeling_enabled:
        delta = lengths - rest
        extended = strain > params.critical_strain
        contracted = strain < -params.critical_strain
        d_tension[extended] = -params.extension_remodeling_rate * delta[extended]
        d_tension[contracted] = -params.contraction_remodeling_rate * delta[contracted]

    return d_length, d_tension, strain


def update_mechanosensitive_edges(edge_lengths, rest_lengths, active_tensions, dt, params):
    """
    Explicit Euler update for all edge state variables, evaluated simultaneously.
    """
    d_length, d_tension, strain = mechanosensitive_remodeling_rates(
        edge_lengths, rest_lengths, active_tensions, params
    )
    new_rest = np.asarray(rest_lengths, dtype=float) + dt * d_length
    new_active = np.asarray(active_tensions, dtype=float) + dt * d_tension

    n_lower_bound_hits = 0
    if params.active_tension_lower_bound is not None:
        below = new_active < params.active_tension_lower_bound
        n_lower_bound_hits = int(np.sum(below))
        new_active = np.where(below, params.active_tension_lower_bound, new_active)

    return {
        "rest_lengths": new_rest,
        "active_tensions": new_active,
        "rest_length_rates": d_length,
        "active_tension_rates": d_tension,
        "strains": strain,
        "n_edges_above_threshold": int(np.sum(strain > params.critical_strain)),
        "n_edges_below_threshold": int(np.sum(strain < -params.critical_strain)),
        "n_active_tension_lower_bound_hits": n_lower_bound_hits,
    }


def _edge_index_lookup(edges):
    return {tuple(sorted((int(i), int(j)))): k for k, (i, j) in enumerate(edges)}


def resolve_edge_indices(edges, selected_edges):
    if selected_edges is None:
        return np.array([], dtype=int)
    arr = np.asarray(selected_edges)
    if arr.ndim == 1:
        return arr.astype(int)
    lookup = _edge_index_lookup(edges)
    return np.array([lookup[tuple(sorted((int(i), int(j))))] for i, j in arr], dtype=int)


def rectangular_pulse_tensions(edges, pulses, t):
    pulses = [] if pulses is None else pulses
    applied = np.zeros(len(edges), dtype=float)
    for pulse in pulses:
        edge_indices = resolve_edge_indices(edges, pulse.edge_indices)
        if pulse.t_on <= t < pulse.t_off:
            applied[edge_indices] += pulse.amplitude
    return applied


def mechanosensitive_diagnostics(edge_lengths, rest_lengths, active_tensions,
                                 applied_tensions, params):
    strain = edge_strains(edge_lengths, rest_lengths)
    total_tension = np.asarray(active_tensions, dtype=float) + np.asarray(applied_tensions, dtype=float)
    return {
        "edge_lengths": np.asarray(edge_lengths, dtype=float).copy(),
        "rest_lengths": np.asarray(rest_lengths, dtype=float).copy(),
        "strains": strain.copy(),
        "active_tensions": np.asarray(active_tensions, dtype=float).copy(),
        "applied_tensions": np.asarray(applied_tensions, dtype=float).copy(),
        "n_edges_above_threshold": int(np.sum(strain > params.critical_strain)),
        "n_edges_below_threshold": int(np.sum(strain < -params.critical_strain)),
        "mechanical_energy": float(np.sum(total_tension * edge_lengths)),
    }


def random_tensions_from_base(base_lengths, rel_noise=0.08, seed=0, positive_floor=1e-3):
    """
    Random positive tensions around the regular lattice value.
    Uses a lognormal perturbation so all values stay positive.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=rel_noise, size=len(base_lengths))
    tau = base_lengths * np.exp(noise)
    return np.maximum(tau, positive_floor)


def _wrap_points(points, box):
    if box is None:
        return points
    return np.mod(points, box)


def minimum_image_triangle_shifts(points, triangles, box):
    """
    Image shifts that unwrap each triangle around its first vertex.

    For vertex k, shift[k] makes points[tri[k]] + shift[k] * box the nearest
    image to points[tri[0]].
    """
    t = np.asarray(triangles)
    shifts = np.zeros((len(t), 3, 2), dtype=int)
    ref = points[t[:, 0]]
    for k in [1, 2]:
        d = points[t[:, k]] - ref
        shifts[:, k, :] = -np.round(d / box).astype(int)
    return shifts


def triangle_vertices(points, triangles, box=None, triangle_shifts=None):
    t = np.asarray(triangles)
    verts = points[t]
    if box is not None and triangle_shifts is None:
        triangle_shifts = minimum_image_triangle_shifts(points, triangles, box)
    if box is not None:
        verts = verts + triangle_shifts * box
    return verts


def _circumcenters_from_triangle_vertices(verts, return_n_clamped=False):
    a = verts[:, 0]
    b = verts[:, 1]
    c = verts[:, 2]

    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]
    cx, cy = c[:, 0], c[:, 1]

    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    centroid = (a + b + c) / 3.0

    a2 = ax*ax + ay*ay
    b2 = bx*bx + by*by
    c2 = cx*cx + cy*cy

    safe_d = np.where(np.abs(d) < 1e-12, 1.0, d)
    ux = (a2*(by - cy) + b2*(cy - ay) + c2*(ay - by)) / safe_d
    uy = (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax)) / safe_d

    degen = np.abs(d) < 1e-12
    ux = np.where(degen, centroid[:, 0], ux)
    uy = np.where(degen, centroid[:, 1], uy)

    cc = np.stack([ux, uy], axis=1)
    px, py = cc[:, 0], cc[:, 1]
    cross_ab = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    cross_bc = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    cross_ca = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)

    lam_c = cross_ab / safe_d
    lam_a = cross_bc / safe_d
    lam_b = cross_ca / safe_d
    min_lam = np.minimum(np.minimum(lam_a, lam_b), lam_c)

    BLEND_BAND = 0.05
    w = np.clip(min_lam / BLEND_BAND, 0.0, 1.0)
    ux = w * ux + (1.0 - w) * centroid[:, 0]
    uy = w * uy + (1.0 - w) * centroid[:, 1]

    junctions = np.stack([ux, uy], axis=1)
    if return_n_clamped:
        return junctions, int(np.sum(min_lam < BLEND_BAND))
    return junctions


def build_dual_junctions(points, triangles, return_n_clamped=False,
                         box=None, triangle_shifts=None,
                         return_unwrapped=False):
    """
    Tricellular junctions are the circumcenters of tension-space triangles.

    For obtuse triangles the circumcenter lies outside the triangle, which
    causes bonds to cross in the visualiser.  We blend smoothly toward the
    centroid using barycentric coordinates so junction positions vary
    continuously with tensions.

    return_n_clamped : bool
        If True, also return the count of triangles where the circumcenter
        was outside (and was blended toward the centroid).
    """
    verts = triangle_vertices(points, triangles, box=box, triangle_shifts=triangle_shifts)
    out = _circumcenters_from_triangle_vertices(verts, return_n_clamped=return_n_clamped)
    if return_n_clamped:
        junctions_unwrapped, n_clamped = out
        junctions = _wrap_points(junctions_unwrapped, box)
        if return_unwrapped:
            return junctions, junctions_unwrapped, n_clamped
        return junctions, n_clamped

    junctions_unwrapped = out
    junctions = _wrap_points(junctions_unwrapped, box)
    if return_unwrapped:
        return junctions, junctions_unwrapped
    return junctions


def build_edge_to_triangles(triangles):
    edge_to_triangles = {}
    for tid, tri in enumerate(triangles):
        for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]:
            e = tuple(sorted(e))
            edge_to_triangles.setdefault(e, []).append(tid)
    return edge_to_triangles


def build_cell_polygons(points, triangles, junctions):
    """
    For each node (cell), its dual polygon is formed by the circumcenters of
    its neighbouring triangles, sorted by angle.
    """
    n = len(points)
    tri_list_by_node = {i: [] for i in range(n)}
    for tid, tri in enumerate(triangles):
        for v in tri:
            tri_list_by_node[v].append(tid)

    polys = {}
    for i in range(n):
        tids = tri_list_by_node[i]
        verts = junctions[tids]
        center = points[i]
        ang = np.arctan2(verts[:, 1] - center[1], verts[:, 0] - center[0])
        polys[i] = verts[np.argsort(ang)]
    return polys


def build_cell_polygons_periodic(points, triangles, junctions_unwrapped, triangle_shifts, box):
    """
    Build dual polygons for PBC by unwrapping each neighbouring junction around
    the image of the cell centre used in that triangle.
    """
    n = len(points)
    tri_refs_by_node = {i: [] for i in range(n)}
    for tid, tri in enumerate(triangles):
        for local_id, v in enumerate(tri):
            tri_refs_by_node[int(v)].append((tid, local_id))

    polys = {}
    for i in range(n):
        refs = tri_refs_by_node[i]
        if not refs:
            polys[i] = np.empty((0, 2), dtype=float)
            continue

        verts = []
        for tid, local_id in refs:
            node_shift = triangle_shifts[tid, local_id]
            verts.append(junctions_unwrapped[tid] - node_shift * box)

        verts = np.asarray(verts)
        ang = np.arctan2(verts[:, 1] - points[i, 1], verts[:, 0] - points[i, 0])
        polys[i] = _wrap_points(verts[np.argsort(ang)], box)
    return polys


def detect_edge_crossings(points, edges):
    """
    Count crossing pairs among non-adjacent edges in the tension triangulation.
    Returns (n_crossings, crossing_pairs).
    """
    pts = np.asarray(points)
    E = len(edges)
    p = pts[edges[:, 0]]
    r = pts[edges[:, 1]] - p
    edge_nodes = [frozenset(edges[i]) for i in range(E)]
    crossing_pairs = []

    for i in range(E):
        for j in range(i + 1, E):
            if edge_nodes[i] & edge_nodes[j]:
                continue
            P, R = p[i], r[i]
            Q, S = p[j], r[j]
            rxs = R[0]*S[1] - R[1]*S[0]
            if abs(rxs) < 1e-12:
                continue
            diff = Q - P
            t = (diff[0]*S[1] - diff[1]*S[0]) / rxs
            u = (diff[0]*R[1] - diff[1]*R[0]) / rxs
            if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                crossing_pairs.append((i, j))

    return len(crossing_pairs), crossing_pairs


def compute_force_balance_residuals(points, triangles, junctions, edges, tensions,
                                    box=None, triangle_shifts=None):
    """
    At each tricellular junction, compute |sum_cyc tau_ij * n_ij|.
    Should be ~0 for a force-balanced geometry.
    """
    edge_to_tau = {tuple(sorted((edges[k, 0], edges[k, 1]))): tensions[k]
                   for k in range(len(edges))}
    residuals = np.zeros(len(triangles), dtype=float)
    tri_verts = triangle_vertices(points, triangles, box=box, triangle_shifts=triangle_shifts)
    for tid, tri in enumerate(triangles):
        p = tri_verts[tid]
        force_sum = np.zeros(2, dtype=float)
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            edge_key = tuple(sorted((tri[a], tri[b])))
            tau = edge_to_tau[edge_key]
            edge_vec = p[b] - p[a]
            length = np.linalg.norm(edge_vec)
            if length < 1e-14:
                continue
            t_hat = edge_vec / length
            n_hat = np.array([-t_hat[1], t_hat[0]])
            force_sum += tau * n_hat
        residuals[tid] = np.linalg.norm(force_sum)
    return residuals


# -----------------------------
# Embedding solver
# -----------------------------

def total_tissue_area_from_triangles(points, triangles, box=None, triangle_shifts=None):
    """Sum of triangle areas in tension space (shoelace formula)."""
    verts = triangle_vertices(points, triangles, box=box, triangle_shifts=triangle_shifts)
    a = verts[:, 0]
    b = verts[:, 1]
    c = verts[:, 2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) \
          - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return 0.5 * np.sum(np.abs(cross))


def physical_cell_areas(points, triangles, box=None):
    """Areas of unwrapped dual polygons; NaN for open nonperiodic cells."""
    if box is None:
        polygons = build_cell_polygons(points, triangles, build_dual_junctions(points, triangles))
        boundary = {v for edge, tids in build_edge_to_triangles(triangles).items()
                    if len(tids) == 1 for v in edge}
    else:
        shifts = minimum_image_triangle_shifts(points, triangles, box)
        _, unwrapped = build_dual_junctions(
            points, triangles, box=box, triangle_shifts=shifts, return_unwrapped=True)
        refs = [[] for _ in points]
        for tid, tri in enumerate(triangles):
            for local, cell in enumerate(tri):
                refs[cell].append(unwrapped[tid] - shifts[tid, local] * box)
        polygons = {}
        for cell, verts in enumerate(refs):
            verts = np.asarray(verts).reshape(-1, 2)
            delta = verts - points[cell]
            order = np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))
            polygons[cell] = verts[order]
        boundary = set()
    areas = np.full(len(points), np.nan)
    for cell, polygon in polygons.items():
        if cell not in boundary and len(polygon) >= 3:
            # Center first to avoid cancellation for translated periodic images.
            x, y = (polygon - polygon.mean(axis=0)).T
            areas[cell] = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return areas


def compute_cell_areas(result):
    """Physical cell areas indexed by cell ID (all cells for PBC)."""
    return physical_cell_areas(result.cell_centers_tension_space, result.triangles, result.box)


def _resolve_cell_area_reference(points, triangles, box, reference):
    initial = physical_cell_areas(points, triangles, box)
    mask = np.isfinite(initial)
    if not np.any(mask):
        raise ValueError("Area reference requires closed cell polygons")
    values = initial if reference is None else np.asarray(reference, dtype=float)
    if np.ndim(values) == 0:
        values = np.full(len(points), float(values))
    targets = np.array(values, dtype=float, copy=True)
    if targets.shape != initial.shape:
        raise ValueError("cell_area_reference must be a scalar or one value per cell")
    if np.any(~np.isfinite(targets[mask])) or np.any(targets[mask] <= 0):
        raise ValueError("Cell area references must be finite and positive for closed cells")
    targets[~mask] = np.nan
    return targets


def solve_tension_embedding_gauge_fixed(points_template, edges, tensions,
                                        triangles=None,
                                        box=None,
                                        triangle_shifts=None,
                                        anchor0=0, anchor1=1,
                                        x_init=None,
                                        target_area=None,
                                        area_weight=0.0,
                                        ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                        max_nfev=10000,
                                        verbose=False,
                                        cell_area_reference=None,
                                        cell_area_weight=0.0):
    """
    Solve for point positions so that edge lengths match target tensions.

    Gauge fixing removes global translation and rotation:
      - anchor0: fix x and y
      - anchor1: fix y only

    Optional area constraint: if target_area and area_weight are set, a soft
    penalty sqrt(area_weight) * (A - target_area) / sqrt(target_area) is
    appended to the edge-length residuals to keep the tissue area constant.
    """
    if not np.isfinite(cell_area_weight) or cell_area_weight < 0:
        raise ValueError("cell_area_weight must be finite and nonnegative")
    cell_targets = None
    if cell_area_weight > 0:
        if triangles is None:
            raise ValueError("Area references require triangles")
        cell_targets = _resolve_cell_area_reference(
            points_template, triangles, box, cell_area_reference)
        cell_mask = np.isfinite(cell_targets)
    pts_ref = points_template.copy()
    n = len(pts_ref)
    pts0 = pts_ref.copy() if x_init is None else x_init.copy()

    free_rows, free_cols = [], []
    for i in range(n):
        if i == anchor0:
            continue
        elif i == anchor1:
            free_rows.append(i); free_cols.append(0)       # x only
        else:
            free_rows.append(i); free_cols.append(0)       # x
            free_rows.append(i); free_cols.append(1)       # y
    free_rows = np.array(free_rows, dtype=int)
    free_cols = np.array(free_cols, dtype=int)

    x0 = pts0[free_rows, free_cols].copy()

    def unpack(x):
        pts = pts_ref.copy()
        pts[free_rows, free_cols] = x
        return pts

    _use_area = (target_area is not None) and (area_weight > 0.0) and (triangles is not None)
    _sqrt_aw = np.sqrt(area_weight) if _use_area else 0.0

    def residuals(x):
        pts = unpack(x)
        vec = edge_vectors(pts, edges, box=box)
        lengths = np.linalg.norm(vec, axis=1)
        res = [lengths - tensions]
        if _use_area:
            area = total_tissue_area_from_triangles(
                pts, triangles, box=box, triangle_shifts=triangle_shifts
            )
            scale = max(float(target_area) ** 0.5, 1e-6)
            res.append(np.array([_sqrt_aw * (area - target_area) / scale]))
        if cell_targets is not None:
            areas = physical_cell_areas(pts, triangles, box)
            res.append(np.sqrt(cell_area_weight) * (areas[cell_mask] - cell_targets[cell_mask])
                       / np.sqrt(cell_targets[cell_mask]))
        return np.concatenate(res)

    sol = least_squares(residuals, x0, method="trf",
                        ftol=ftol, xtol=xtol, gtol=gtol,
                        max_nfev=max_nfev,
                        verbose=2 if verbose else 0)
    pts = unpack(sol.x)
    return pts, sol


def rebuild_atn_from_tensions(points_reference, edges, triangles, tensions,
                              box=None, triangle_shifts=None,
                              anchor0=0, anchor1=1, x_init=None,
                              target_area=None, area_weight=0.0,
                              ftol=1e-6, xtol=1e-6, gtol=1e-6,
                              max_nfev=10000, verbose=False,
                              cell_area_reference=None, cell_area_weight=0.0):
    """
    Given a new set of tensions, solve the embedding and return an ATNResult.
    """
    points, opt = solve_tension_embedding_gauge_fixed(
        points_template=points_reference,
        edges=edges,
        triangles=triangles,
        tensions=tensions,
        box=box,
        triangle_shifts=triangle_shifts,
        anchor0=anchor0,
        anchor1=anchor1,
        x_init=x_init,
        target_area=target_area,
        area_weight=area_weight,
        cell_area_reference=cell_area_reference,
        cell_area_weight=cell_area_weight,
        ftol=ftol, xtol=xtol, gtol=gtol,
        max_nfev=max_nfev,
        verbose=verbose,
    )
    periodic = box is not None
    if periodic:
        triangle_shifts_current = minimum_image_triangle_shifts(points, triangles, box)
        junctions, junctions_unwrapped, n_clamped = build_dual_junctions(
            points, triangles,
            box=box,
            triangle_shifts=triangle_shifts_current,
            return_n_clamped=True,
            return_unwrapped=True,
        )
        cell_polygons = build_cell_polygons_periodic(
            points, triangles, junctions_unwrapped, triangle_shifts_current, box
        )
    else:
        triangle_shifts_current = None
        junctions, n_clamped = build_dual_junctions(points, triangles, return_n_clamped=True)
        cell_polygons = build_cell_polygons(points, triangles, junctions)
    edge_to_triangles = build_edge_to_triangles(triangles)
    fb_res = compute_force_balance_residuals(
        points, triangles, junctions, edges, tensions,
        box=box, triangle_shifts=triangle_shifts_current,
    )
    n_crossings = 0
    if not periodic:
        n_crossings, _ = detect_edge_crossings(points, edges)

    result = ATNResult(
        cell_centers_tension_space=points,
        edges=edges,
        triangles=triangles,
        tensions=tensions.copy(),
        tricellular_junctions=junctions,
        cell_polygons=cell_polygons,
        edge_to_triangles=edge_to_triangles,
        force_balance_residuals=fb_res,
        n_crossings=n_crossings,
        n_clamped=n_clamped,
        periodic=periodic,
        box=None if box is None else np.array(box, dtype=float),
        triangle_shifts=None if triangle_shifts_current is None else np.array(triangle_shifts_current, dtype=int),
    )
    result._sol_status = opt.status
    result._sol_nfev = opt.nfev
    return result


# -----------------------------
# Main builder
# -----------------------------

def build_minimal_atn(n_layers=4, a=1.0, rel_noise=0.08, seed=0, verbose=False):
    """
    Build an initial force-balanced ATN geometry.

    Creates a hexagonal patch of cells, assigns random tensions, and solves
    the embedding so that real-space edge lengths match those tensions.

    Parameters
    ----------
    n_layers : int
        Radius of the hexagonal patch (number of rings of cells around centre).
    a : float
        Lattice spacing.
    rel_noise : float
        Relative noise on initial tensions (0 = perfectly uniform).
    seed : int
        Random seed for tension noise.

    Returns
    -------
    ATNResult
    """
    points0 = hexagonal_patch_points(n_layers=n_layers, a=a)
    triangles, edges = triangulation_from_points(points0)
    base_tau = base_edge_lengths(points0, edges)
    tensions = random_tensions_from_base(base_tau, rel_noise=rel_noise, seed=seed)

    anchor0 = 0
    anchor1 = pick_anchor1(points0, anchor0)
    points, _ = solve_tension_embedding_gauge_fixed(
        points0, edges, tensions,
        triangles=triangles,
        anchor0=anchor0, anchor1=anchor1,
        verbose=verbose,
    )

    junctions = build_dual_junctions(points, triangles)
    cell_polygons = build_cell_polygons(points, triangles, junctions)
    edge_to_triangles = build_edge_to_triangles(triangles)
    fb_res = compute_force_balance_residuals(points, triangles, junctions, edges, tensions)
    n_crossings, _ = detect_edge_crossings(points, edges)

    return ATNResult(
        cell_centers_tension_space=points,
        edges=edges,
        triangles=triangles,
        tensions=tensions,
        tricellular_junctions=junctions,
        cell_polygons=cell_polygons,
        edge_to_triangles=edge_to_triangles,
        force_balance_residuals=fb_res,
        n_crossings=n_crossings,
    )


def build_periodic_atn(nx=8, ny=8, a=1.0, rel_noise=0.08, seed=0, verbose=False):
    """
    Build an initial periodic ATN geometry.

    The periodic topology follows the expanded-domain workflow: tile the
    central domain into a temporary 3-by-3 point cloud, run Delaunay there,
    then store only central-domain connectivity.
    """
    points0, box = periodic_lattice_points(nx=nx, ny=ny, a=a)
    triangles, edges = periodic_triangulation_from_points(points0, box)
    base_tau = base_edge_lengths(points0, edges, box=box)
    tensions = random_tensions_from_base(base_tau, rel_noise=rel_noise, seed=seed)

    anchor0 = 0
    anchor1 = pick_anchor1(points0, anchor0)
    points, _ = solve_tension_embedding_gauge_fixed(
        points0, edges, tensions,
        triangles=triangles,
        box=box,
        anchor0=anchor0, anchor1=anchor1,
        verbose=verbose,
    )

    triangle_shifts = minimum_image_triangle_shifts(points, triangles, box)
    junctions, junctions_unwrapped, n_clamped = build_dual_junctions(
        points, triangles,
        box=box,
        triangle_shifts=triangle_shifts,
        return_n_clamped=True,
        return_unwrapped=True,
    )
    cell_polygons = build_cell_polygons_periodic(
        points, triangles, junctions_unwrapped, triangle_shifts, box
    )
    edge_to_triangles = build_edge_to_triangles(triangles)
    fb_res = compute_force_balance_residuals(
        points, triangles, junctions, edges, tensions,
        box=box, triangle_shifts=triangle_shifts,
    )

    return ATNResult(
        cell_centers_tension_space=points,
        edges=edges,
        triangles=triangles,
        tensions=tensions,
        tricellular_junctions=junctions,
        cell_polygons=cell_polygons,
        edge_to_triangles=edge_to_triangles,
        force_balance_residuals=fb_res,
        n_crossings=0,
        n_clamped=n_clamped,
        periodic=True,
        box=box,
        triangle_shifts=triangle_shifts,
    )


# -----------------------------
# Plotting
# -----------------------------

def plot_atn(result, ax=None, show_cell_ids=False, show_tension_edges=False):
    """Plot the dual tissue geometry (cell polygons + tricellular junctions)."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    for cid, poly in result.cell_polygons.items():
        if len(poly) >= 3:
            closed = np.vstack([poly, poly[0]])
            ax.plot(closed[:, 0], closed[:, 1], 'k-', lw=1.0, alpha=0.8)
            if show_cell_ids:
                center = poly.mean(axis=0)
                ax.text(center[0], center[1], str(cid), fontsize=8, ha='center', va='center')

    ax.scatter(result.tricellular_junctions[:, 0],
               result.tricellular_junctions[:, 1],
               s=12, c='crimson', label='tricellular junctions', zorder=3)

    if show_tension_edges:
        pts = result.cell_centers_tension_space
        box = result.box
        vecs = edge_vectors(pts, result.edges, box=box)
        for edge_id, ((i, j), tau) in enumerate(zip(result.edges, result.tensions)):
            p = pts[i]
            q = p + vecs[edge_id]
            seg = np.vstack([p, q])
            ax.plot(seg[:, 0], seg[:, 1], color='steelblue', alpha=0.25, lw=0.8)

        if result.periodic and result.box is not None:
            xhi, yhi = result.box
            ax.plot([0, xhi, xhi, 0, 0], [0, 0, yhi, yhi, 0],
                    color='crimson', alpha=0.65, lw=1.0)

    ax.set_aspect('equal')
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc='best')
    return ax


# -----------------------------
# Simulation
# -----------------------------

@contextmanager
def _simulation_progress(n_steps, enabled):
    """Optional tqdm progress, closed even if the embedding solver raises."""
    steps = range(1, n_steps + 1)
    if not enabled:
        yield steps
        return
    try:
        from tqdm.auto import tqdm
    except ImportError:
        warnings.warn("Install tqdm in this kernel (%pip install tqdm) for simulation ETA.")
        yield steps
        return
    with tqdm(steps, total=n_steps, desc="ATN simulation", unit="step",
              dynamic_ncols=True, mininterval=0.5) as progress:
        yield progress


def simulate_atn(
    initial_result,
    n_steps=100,
    dt=0.01,
    sigma=0.05,
    tau_min=0.1,
    tau_max=10.0,
    seed=0,
    store_every=1,
    feedback="none",
    tau_relax=1.0,
    mechanosensitive_params=None,
    pulses=None,
    return_diagnostics=False,
    area_constraint=False,
    target_area=None,
    area_weight=0.0,
    stop_on_crossing=True,
    ftol=1e-6, xtol=1e-6, gtol=1e-6,
    max_nfev=10000,
    tau_reference=1.0,
    expvacf_restore_time=10.0,
    show_progress=True,
    verbose=False,
    reference_mode=None,
    cell_area_reference=None,
    cell_area_weight=1.0,
    frame_callback=None,
    retain_results=True,
):
    """
    Simulate tension dynamics on a fixed ATN topology (no T1 transitions).

    Tensions evolve by the Euler-Maruyama scheme:
        tau^{n+1} = tau^n + f(tau^n) * dt + sigma * dW,   dW ~ N(0, dt)

    After each step, tensions are clipped to [tau_min, tau_max].
    Edges that shrink to tau_min stay there until tension increases again.

    Parameters
    ----------
    initial_result : ATNResult
        Starting geometry from build_minimal_atn().
    n_steps : int
        Number of simulation steps.
    dt : float
        Time step.
    sigma : float
        Noise amplitude (tension fluctuations).
    tau_min, tau_max : float
        Hard bounds on tensions after each step.
    seed : int
        Random seed.
    store_every : int
        Store a frame every this many steps (1 = every step).
    feedback : str
        Tension feedback rule:
          'none'     — pure noise, no drift:       d tau = sigma dW
          'negative' — relaxation toward zero:     d tau = -(1/tau_relax) tau dt + sigma dW
          'expVACF' — persistent tension rate with homeostatic restoration (see below)
          'restoring' — relaxation toward a fixed reference: d tau = -(tau - tau_reference)/tau_relax dt + sigma dW
          'positive' — exponential growth:         d tau = +(1/tau_relax) tau dt + sigma dW
          'contrast' — amplify deviations from mean: d tau = +(1/tau_relax)(tau - mean) dt + sigma dW
    tau_relax : float
        Relaxation timescale for feedback rules (ignored when feedback='none').
    tau_reference : float, array of shape (E,), or None
        Fixed well center for feedback='restoring' or 'expVACF' (default 1.0). None uses
        each edge's initial tension. An array specifies a reference per edge.
        References must lie within [tau_min, tau_max]. Use dt << tau_relax;
        explicit Euler requires 0 < dt / tau_relax < 2 for stability.
    expvacf_restore_time : float
        For feedback='expVACF', the nominal slow restoration time (default 10).
        d tau = q dt; d q = [-q/tau_relax
        - (tau-tau_reference)/(tau_relax*expvacf_restore_time)] dt + sigma dW.
        Here sigma drives the RATE, unlike other feedback options. tau_relax
        is the rate persistence time. Choose expvacf_restore_time >> tau_relax
        for an approximately exponential short-lag rate ACF. Both must be
        positive. Exact linear stochastic stepping is used before clipping.
        Rates start at zero; discard a transient before measuring correlations.
        At a bound, outward rate is reset to zero. Clipping and nonlinear
        geometry can change the observed real-space VACF.
    area_constraint : bool
        If True, enforce a soft global area constraint during each embedding solve.
    target_area : float or None
        Target tissue area. If None, uses the area of the initial geometry.
    area_weight : float
        Strength of the area constraint (try 500 as a starting point).
    stop_on_crossing : bool
        If True (default), raise an error and stop if edge crossings are detected.

    reference_mode : None, 'tension', 'area', or 'both'
        None preserves legacy behavior. Explicit modes require feedback='expVACF'
        or 'restoring'. 'area' disables tension restoration but keeps the same
        noise and (for expVACF) rate persistence. 'both' enables both references.
    cell_area_reference : scalar, (N,) array, or None
        Fixed physical cell area targets; None uses initial areas. All PBC cells
        participate; open nonperiodic cells are excluded. Not a global area target.
    cell_area_weight : positive float
        Adds weight * sum((A_i-A_i*)**2/A_i*) to the embedding objective in area
        modes. Instantaneous soft restoration, not delayed active feedback or
        an explicit pressure-balanced vertex model; can compromise tension fit.
    show_progress : bool
        Display tqdm progress and estimated remaining time (default True).
    verbose : bool
        Print detailed per-step diagnostics (default False).

    frame_callback : callable or None
        Called as frame_callback(step, result) for initial and stored frames.
        Standard tension integrator only. Exceptions propagate to the caller.
    retain_results : bool
        False avoids retaining trajectory frames and returns an empty list.
        Use with frame_callback to stream long trajectories to disk.

    Returns
    -------
    results : list of ATNResult
        Stored frames (includes the initial frame as frame 0).
    """
    # Optional streaming hook; default behavior and numerical integration are unchanged.
    # callback(step, result) runs on the initial and each stored frame.
    if feedback in ("mechanosensitive", "staddon") and (frame_callback is not None or not retain_results):
        raise ValueError("Streaming callbacks are supported only by the standard tension integrator.")
    if reference_mode not in (None, "tension", "area", "both"):
        raise ValueError("reference_mode must be None, 'tension', 'area', or 'both'")
    if reference_mode is not None and feedback not in ("restoring", "expVACF"):
        raise ValueError("Explicit reference modes require restoring or expVACF feedback")
    use_cell_area = reference_mode in ("area", "both")
    use_tension_reference = reference_mode != "area"
    if use_cell_area and (not np.isfinite(cell_area_weight) or cell_area_weight <= 0):
        raise ValueError("Area modes require finite positive cell_area_weight")
    if cell_area_reference is not None and not use_cell_area:
        raise ValueError("cell_area_reference requires reference_mode='area' or 'both'")
    if feedback in ("mechanosensitive", "staddon"):
        results, diagnostics = simulate_mechanosensitive_atn(
            initial_result=initial_result,
            n_steps=n_steps,
            dt=dt,
            params=mechanosensitive_params,
            pulses=pulses,
            store_every=store_every,
            area_constraint=area_constraint,
            target_area=target_area,
            area_weight=area_weight,
            stop_on_crossing=stop_on_crossing,
            ftol=ftol, xtol=xtol, gtol=gtol,
            max_nfev=max_nfev,
            verbose=verbose, show_progress=show_progress,
        )
        return (results, diagnostics) if return_diagnostics else results

    rng = np.random.default_rng(seed)

    edges = np.array(initial_result.edges, dtype=int)
    triangles = np.array(initial_result.triangles, dtype=int)
    box = None if initial_result.box is None else np.array(initial_result.box, dtype=float)
    triangle_shifts = None

    points_reference = initial_result.cell_centers_tension_space.copy()
    current_points = points_reference.copy()
    current_tau = initial_result.tensions.copy()
    cell_targets = (_resolve_cell_area_reference(points_reference, triangles, box, cell_area_reference)
                    if use_cell_area else None)

    if feedback in ("restoring", "expVACF"):
        if not np.isfinite(tau_relax) or tau_relax <= 0:
            raise ValueError("restoring feedback requires finite tau_relax > 0.")
        if feedback == "restoring" and (not np.isfinite(dt) or not 0 < dt / tau_relax < 2):
            raise ValueError("restoring feedback requires 0 < dt / tau_relax < 2.")
        reference = np.asarray(
            current_tau if tau_reference is None else tau_reference, dtype=float
        )
        if reference.ndim != 0 and reference.shape != current_tau.shape:
            raise ValueError("tau_reference must be a scalar or have one value per edge.")
        if (not np.all(np.isfinite(reference))
                or not tau_min <= tau_max
                or np.any(reference < tau_min) or np.any(reference > tau_max)):
            raise ValueError("tau_reference must be finite and within [tau_min, tau_max].")
        reference = reference.copy()

    if feedback == "expVACF":
        if (not np.isfinite(expvacf_restore_time) or expvacf_restore_time <= 0
                or not np.isfinite(dt) or dt <= 0
                or not np.isfinite(sigma) or sigma < 0):
            raise ValueError("expVACF requires positive finite dt and restore time, and finite sigma >= 0.")
        gamma = 1.0 / tau_relax
        omega2 = 1.0 / (tau_relax * expvacf_restore_time) if use_tension_reference else 0.0
        generator = np.array([[0., 1.], [-omega2, -gamma]])
        transition = expm(generator * dt)
        # Unit-noise stationary covariance gives the exact step covariance.
        if use_tension_reference:
            stationary = np.diag([1. / (2 * gamma * omega2), 1. / (2 * gamma)])
            covariance = stationary - transition @ stationary @ transition.T
        else:
            # Integrated OU rate has no stationary tension variance. Van Loan's
            # block exponential gives its exact finite-step noise covariance.
            diffusion = np.array([[0., 0.], [0., 1.]])
            block = np.block([[generator, diffusion],
                              [np.zeros((2, 2)), -generator.T]])
            covariance = expm(block * dt)[:2, 2:] @ transition.T
        values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
        noise_factor = sigma * (vectors * np.sqrt(np.maximum(values, 0.)))
        tension_rate = np.zeros_like(current_tau)

    anchor0 = 0
    anchor1 = pick_anchor1(points_reference, anchor0)

    if area_constraint and target_area is None:
        target_area = total_tissue_area_from_triangles(
            initial_result.cell_centers_tension_space,
            initial_result.triangles,
            box=box,
            triangle_shifts=triangle_shifts,
        )

    results = [initial_result] if retain_results else []
    if frame_callback is not None:
        frame_callback(0, initial_result)

    _status_map = {-1: "maxfev", 0: "???", 1: "gtol", 2: "ftol", 3: "xtol", 4: "both"}

    with _simulation_progress(n_steps, show_progress) as progress:
        log = getattr(progress, "write", print)
        for step in progress:

            # ---- tension update (Euler-Maruyama) ----
            dW = np.sqrt(dt) * rng.normal(size=len(current_tau))

            if feedback == "expVACF":
                state = np.column_stack((current_tau - reference, tension_rate))
                state = state @ transition.T + rng.normal(size=state.shape) @ noise_factor.T
                current_tau = reference + state[:, 0]
                tension_rate = state[:, 1]
                outward = ((current_tau <= tau_min) & (tension_rate < 0)) | ((current_tau >= tau_max) & (tension_rate > 0))
                tension_rate[outward] = 0.0
                drift = 0.0
            elif feedback == "none":
                drift = 0.0
            elif feedback == "negative":
                drift = -(1.0 / tau_relax) * current_tau
            elif feedback == "restoring":
                drift = -(current_tau - reference) / tau_relax if use_tension_reference else 0.0
            elif feedback == "positive":
                drift = +(1.0 / tau_relax) * current_tau
            elif feedback == "contrast":
                drift = +(1.0 / tau_relax) * (current_tau - np.mean(current_tau))
            else:
                raise ValueError(f"feedback must be 'none', 'negative', 'restoring', 'positive', 'contrast', 'expVACF', 'mechanosensitive', or 'staddon'; got '{feedback}'")

            if feedback != "expVACF":
                current_tau = current_tau + drift * dt + sigma * dW
            current_tau = np.clip(current_tau, tau_min, tau_max)

            # ---- embedding solve ----
            res = rebuild_atn_from_tensions(
                points_reference=points_reference,
                edges=edges,
                triangles=triangles,
                tensions=current_tau,
                box=box,
                triangle_shifts=triangle_shifts,
                anchor0=anchor0,
                anchor1=anchor1,
                x_init=current_points,
                target_area=target_area if area_constraint else None,
                area_weight=area_weight if area_constraint else 0.0,
                cell_area_reference=cell_targets,
                cell_area_weight=cell_area_weight if use_cell_area else 0.0,
                ftol=ftol, xtol=xtol, gtol=gtol,
                max_nfev=max_nfev,
            )

            if res.n_crossings > 0:
                msg = (
                    f"\nEdge crossing detected at step {step}! "
                    f"{res.n_crossings} crossing pair(s).\n"
                    f"Tip: reduce sigma, dt, or tau_min, or increase area_weight."
                )
                if stop_on_crossing:
                    raise RuntimeError(msg)
                else:
                    log(f"WARNING: {msg}")

            current_points = res.cell_centers_tension_space.copy()

            _sol_label = _status_map.get(getattr(res, '_sol_status', '?'), '?')
            _sol_nfev  = getattr(res, '_sol_nfev', '?')
            if verbose:
                log(
                    f"step {step:4d} | "
                    f"tau [{current_tau.min():.3f}, {current_tau.mean():.3f}, {current_tau.max():.3f}] "
                    f"std={current_tau.std():.4f} | "
                    f"clamped={res.n_clamped}/{len(res.triangles)} | "
                    f"cross={res.n_crossings} | "
                    f"solver={_sol_label}({_sol_nfev}nfev)"
                )

            if hasattr(progress, "set_postfix_str"):
                progress.set_postfix_str(
                    f"clamped={res.n_clamped}/{len(res.triangles)}", refresh=False)

            if step % store_every == 0:
                if frame_callback is not None:
                    frame_callback(step, res)
                if retain_results:
                    results.append(res)

    return results


def _with_mechanosensitive_state(result, diagnostics):
    return replace(
        result,
        rest_lengths=diagnostics["rest_lengths"].copy(),
        active_tensions=diagnostics["active_tensions"].copy(),
        applied_tensions=diagnostics["applied_tensions"].copy(),
        strains=diagnostics["strains"].copy(),
        n_edges_above_threshold=diagnostics["n_edges_above_threshold"],
        n_edges_below_threshold=diagnostics["n_edges_below_threshold"],
        mechanical_energy=diagnostics["mechanical_energy"],
    )


def simulate_mechanosensitive_atn(
    initial_result,
    n_steps=100,
    dt=0.01,
    params=None,
    pulses=None,
    store_every=1,
    area_constraint=False,
    target_area=None,
    area_weight=0.0,
    stop_on_crossing=True,
    ftol=1e-6, xtol=1e-6, gtol=1e-6,
    max_nfev=10000,
    verbose=False,
    show_progress=True,
):
    """
    Simulate local mechanosensitive junction remodeling on the fixed ATN topology.

    This is a quasistatic mode, matching the existing code architecture: edge
    state is updated by explicit Euler from the pre-step geometry, then the
    tissue embedding is solved from the total tension
    Lambda_total = Lambda + Lambda^a. It does not implement finite-rate
    overdamped vertex motion or T1 transitions.

    Parameters use the names requested for the Staddon et al. local rule:
      rest_length_relaxation_rate = k_L
      extension_remodeling_rate = k_e
      contraction_remodeling_rate = k_c
      critical_strain = epsilon_c
      baseline_active_tension = Lambda_0
      vertex_drag = mu, retained for future finite-rate vertex dynamics
      remodeling_enabled = True

    Newly created edges are not produced by this fixed-topology model. For
    future T1 support, params.new_edge_initial_tension documents the intended
    configurable policy: 'baseline' or 'local_mean'.
    """
    params = MechanosensitiveRemodelingParameters() if params is None else params
    edges = np.array(initial_result.edges, dtype=int)
    triangles = np.array(initial_result.triangles, dtype=int)
    box = None if initial_result.box is None else np.array(initial_result.box, dtype=float)
    triangle_shifts = None

    points_reference = initial_result.cell_centers_tension_space.copy()
    current_points = points_reference.copy()
    current_lengths = base_edge_lengths(current_points, edges, box=box)
    rest_lengths = current_lengths.copy()
    if params.baseline_active_tension is None:
        active_tensions = np.asarray(initial_result.tensions, dtype=float).copy()
    else:
        active_tensions = np.full(len(edges), params.baseline_active_tension, dtype=float)

    anchor0 = 0
    anchor1 = pick_anchor1(points_reference, anchor0)

    if area_constraint and target_area is None:
        target_area = total_tissue_area_from_triangles(
            initial_result.cell_centers_tension_space,
            initial_result.triangles,
            box=box,
            triangle_shifts=triangle_shifts,
        )

    applied = rectangular_pulse_tensions(edges, pulses, 0.0)
    diag0 = mechanosensitive_diagnostics(
        current_lengths, rest_lengths, active_tensions, applied, params
    )
    results = [_with_mechanosensitive_state(initial_result, diag0)]
    diagnostics = [diag0]

    _status_map = {-1: "maxfev", 0: "???", 1: "gtol", 2: "ftol", 3: "xtol", 4: "both"}

    with _simulation_progress(n_steps, show_progress) as progress:
        log = getattr(progress, "write", print)
        for step in progress:
            t = (step - 1) * dt
            applied = rectangular_pulse_tensions(edges, pulses, t)

            update = update_mechanosensitive_edges(
                current_lengths, rest_lengths, active_tensions, dt, params
            )
            rest_lengths = update["rest_lengths"]
            active_tensions = update["active_tensions"]

            if update["n_active_tension_lower_bound_hits"] and verbose:
                log(
                    f"step {step:4d} | active_tension_lower_bound reached by "
                    f"{update['n_active_tension_lower_bound_hits']} edge(s)"
                )

            total_tensions = active_tensions + applied
            res = rebuild_atn_from_tensions(
                points_reference=points_reference,
                edges=edges,
                triangles=triangles,
                tensions=total_tensions,
                box=box,
                triangle_shifts=triangle_shifts,
                anchor0=anchor0,
                anchor1=anchor1,
                x_init=current_points,
                target_area=target_area if area_constraint else None,
                area_weight=area_weight if area_constraint else 0.0,
                ftol=ftol, xtol=xtol, gtol=gtol,
                max_nfev=max_nfev,
            )

            if res.n_crossings > 0:
                msg = (
                    f"\nEdge crossing detected at step {step}! "
                    f"{res.n_crossings} crossing pair(s).\n"
                    f"Tip: reduce pulse amplitude, dt, or remodeling rates, or increase area_weight."
                )
                if stop_on_crossing:
                    raise RuntimeError(msg)
                log(f"WARNING: {msg}")

            current_points = res.cell_centers_tension_space.copy()
            current_lengths = base_edge_lengths(current_points, edges, box=box)
            diag = mechanosensitive_diagnostics(
                current_lengths, rest_lengths, active_tensions, applied, params
            )
            diagnostics.append(diag)

            _sol_label = _status_map.get(getattr(res, '_sol_status', '?'), '?')
            _sol_nfev = getattr(res, '_sol_nfev', '?')
            if verbose:
                log(
                    f"step {step:4d} | "
                    f"L [{current_lengths.min():.3f}, {current_lengths.mean():.3f}, {current_lengths.max():.3f}] "
                    f"L0 [{rest_lengths.min():.3f}, {rest_lengths.mean():.3f}, {rest_lengths.max():.3f}] "
                    f"Lambda [{active_tensions.min():.3f}, {active_tensions.mean():.3f}, {active_tensions.max():.3f}] "
                    f"thresholds=+{diag['n_edges_above_threshold']}/-{diag['n_edges_below_threshold']} | "
                    f"E={diag['mechanical_energy']:.4f} | solver={_sol_label}({_sol_nfev}nfev)"
                )

            if hasattr(progress, "set_postfix_str"):
                progress.set_postfix_str(
                    f"clamped={res.n_clamped}/{len(res.triangles)}", refresh=False)

            if step % store_every == 0:
                results.append(_with_mechanosensitive_state(res, diag))

    return results, diagnostics


# -----------------------------
# File I/O (LAMMPS-compatible format)
# -----------------------------

def write_atoms_lammpstrj_frame(result, filename, timestep=0, padding=1.0):
    """
    Write one frame of junction positions in LAMMPS dump custom format.
    Columns: type id xu yu zu
    """
    pts = result.tricellular_junctions
    n = len(pts)
    if result.periodic and result.box is not None:
        xlo, ylo = 0.0, 0.0
        xhi, yhi = result.box
        pts_out = _wrap_points(pts, result.box)
    else:
        xlo, ylo = pts.min(axis=0) - padding
        xhi, yhi = pts.max(axis=0) + padding
        pts_out = pts

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(f"{n}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{-0.5:.8f} {0.5:.8f}\n")
        f.write("ITEM: ATOMS type id xu yu zu\n")
        for i, p in enumerate(pts_out, start=1):
            f.write(f"1 {i:d} {p[0]:.8f} {p[1]:.8f} 0.00000000\n")


def build_junction_bonds_with_tension(edge_to_triangles, edges, tensions):
    edge_to_tau = {tuple(sorted((i, j))): tau for (i, j), tau in zip(edges, tensions)}
    bonds = []
    for edge, tids in edge_to_triangles.items():
        if len(tids) == 2:
            a, b = tids
            tau = edge_to_tau[tuple(sorted(edge))]
            bonds.append((a + 1, b + 1, tau))  # 1-based IDs
    return bonds


def write_bonds_localdump_frame(result, filename, timestep=0, padding=1.0):
    """
    Write one frame of bond tensions in LAMMPS-like dump local format.
    Columns: index atom1 atom2 tension
    """
    pts = result.tricellular_junctions
    bonds = build_junction_bonds_with_tension(
        result.edge_to_triangles, result.edges, result.tensions
    )
    if result.periodic and result.box is not None:
        xlo, ylo = 0.0, 0.0
        xhi, yhi = result.box
    else:
        xlo, ylo = pts.min(axis=0) - padding
        xhi, yhi = pts.max(axis=0) + padding

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ENTRIES\n")
        f.write(f"{len(bonds)}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{-0.5:.8f} {0.5:.8f}\n")
        f.write("ITEM: ENTRIES index atom1 atom2 tension\n")
        for bid, (a, b, tau) in enumerate(bonds, start=1):
            f.write(f"{bid:d} {a:d} {b:d} {tau:.8f}\n")


def write_simulation_output(results, output_dir,
                             atom_prefix="atoms", bond_prefix="bonds"):
    """
    Write atom and bond files for each stored frame.

    Creates output_dir/ if it doesn't exist, then writes:
      atoms.00000.data, atoms.00001.data, ...
      bonds.00000.data, bonds.00001.data, ...

    Parameters
    ----------
    results : list of ATNResult
    output_dir : str or Path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for frame, res in enumerate(results):
        frame_str = f"{frame:05d}"
        write_atoms_lammpstrj_frame(res, output_dir / f"{atom_prefix}.{frame_str}.data",
                                    timestep=frame)
        write_bonds_localdump_frame(res, output_dir / f"{bond_prefix}.{frame_str}.data",
                                    timestep=frame)

    print(f"Wrote {len(results)} frames to {output_dir}/")
