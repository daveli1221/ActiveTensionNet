# minimal_atn.py

import time
import numpy as np
from dataclasses import dataclass
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import ConvexHull
from atn_t1 import (apply_all_t1s, T_CRIT_DEFAULT, L_MIN_DEFAULT,
                    _build_edge_to_triangles)


# -----------------------------
# Data containers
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

# -----------------------------
# Geometry helpers
# -----------------------------

def pick_anchor1(points, anchor0=0):
    """
    Pick a second anchor point for gauge fixing: the point farthest from anchor0
    along the x-axis. This ensures the gauge axis is well-defined and reproducible
    regardless of lattice size.
    """
    x_distances = np.abs(points[:, 0] - points[anchor0, 0])
    x_distances[anchor0] = -1  # exclude anchor0 itself
    return int(np.argmax(x_distances))


def pick_non_collinear_points(points, tol=1e-6):
    """
    Pick 3 non-collinear points for gauge fixing.
    Points are nodes in the cell polygon tiling.
    """
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                v1 = points[j] - points[i]
                v2 = points[k] - points[i]
                area = np.abs(v1[0]*v2[1] - v1[1]*v2[0])
                if area > tol:
                    return (i, j, k)
    raise RuntimeError("Could not find non-collinear points")

def hexagonal_patch_points(n_layers=4, a=1.0):
    """
    Build a hexagonal patch of a triangular lattice.

    n_layers = radius of hexagon (number of rings around center)

    a is a simple scaling factor to make the lattice larger or smaller.

    """
    pts = []
    
    # axial-like coordinates for triangular lattice
    for q in range(-n_layers, n_layers + 1):
        for r in range(-n_layers, n_layers + 1):
            s = - q - r
            if abs(s) <= n_layers:
                # convert to Cartesian (triangular lattice basis)
                x = a * (q + 0.5 * r)
                y = a * (np.sqrt(3)/2 * r)
                pts.append([x, y])

    pts = np.array(pts)

    # center it nicely
    pts -= pts.mean(axis=0)

    return pts

def triangulation_from_points(points):
    """
    Delaunay triangulation of the regular lattice.
    From my hexagonal patch of points, build a Delaunay triangulation.
    """
    tri = Delaunay(points)
    triangles = tri.simplices.copy()

    # Unique undirected edges
    edge_set = set()
    for t in triangles:
        for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]:
            edge_set.add(tuple(sorted(e)))
    edges = np.array(sorted(edge_set), dtype=int)
    return triangles, edges


def base_edge_lengths(points, edges):
    d = points[edges[:, 1]] - points[edges[:, 0]]
    return np.linalg.norm(d, axis=1)


def random_tensions_from_base(base_lengths, rel_noise=0.08, seed=0, positive_floor=1e-3):
    """
    Random positive tensions around the regular value.
    Uses a lognormal perturbation so all values remain positive.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=rel_noise, size=len(base_lengths))
    tau = base_lengths * np.exp(noise)
    tau = np.maximum(tau, positive_floor)
    return tau


def pack_variables(points, free_idx):
    return points[free_idx].ravel()

def unpack_variables(x, points_template, free_idx):
    pts = points_template.copy()
    pts[free_idx] = x.reshape((-1, 2))
    return pts

## This is the main solver for the tension embedding problem.

def solve_tension_embedding(points_template, edges, tensions, fixed_ids=(0, 1, 2), x_init=None, verbose=False):
    """
    Solve for point positions so edge lengths match target tensions.

    points_template:
        full array of point positions used both for fixed points and as default initial guess
        this is in tension space, not physical space.
    x_init:
        optional full array of point positions to initialize the free variables
    """
    fixed_ids = np.array(fixed_ids, dtype=int)
    all_ids = np.arange(len(points_template))
    free_idx = np.array([i for i in all_ids if i not in fixed_ids], dtype=int)

    if x_init is None:
        x0 = points_template[free_idx].ravel()
    else:
        x0 = x_init[free_idx].ravel()

    def residuals(x):
        pts = points_template.copy()
        pts[free_idx] = x.reshape((-1, 2))
        vec = pts[edges[:, 1]] - pts[edges[:, 0]]
        lengths = np.linalg.norm(vec, axis=1)
        return lengths - tensions

    sol = least_squares(
        residuals,
        x0,
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=10000,
        verbose=2 if verbose else 0,
    )

    pts = points_template.copy()
    pts[free_idx] = sol.x.reshape((-1, 2))
    return pts, sol

def total_tissue_area_from_junctions(junctions):
    """
    Total tissue area from the convex hull of tricellular junctions via the
    shoelace formula on the hull vertices — faster than ConvexHull.volume
    because it avoids the full QHull pipeline on every solver residual call.

    Note: this measure is sensitive to outlier boundary nodes. Prefer
    total_tissue_area_from_triangles for use inside the solver.
    """
    if len(junctions) < 3:
        return 0.0
    pts = junctions[:, :2]
    hull = ConvexHull(pts)
    v = pts[hull.vertices]
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def total_tissue_area_from_triangles(points, triangles):
    """
    Total tissue area as the sum of signed triangle areas in tension space,
    computed via the vectorised shoelace formula.

    This is robust to outlier boundary nodes: every triangle contributes
    equally, so no single node can satisfy the constraint by stretching far
    from the tissue bulk. Use this as the area_kind inside the solver.
    """
    t = np.asarray(triangles)
    a = points[t[:, 0]]
    b = points[t[:, 1]]
    c = points[t[:, 2]]
    # Signed area of each triangle via cross product; sum of absolute values
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) \
          - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return 0.5 * np.sum(np.abs(cross))

def circumcenter(a, b, c):
    """
    Circumcenter of triangle (a,b,c) in 2D.
    """
    ax, ay = a
    bx, by = b
    cx, cy = c

    d = 2.0 * (ax*(by-cy) + bx*(cy-ay) + cx*(ay-by))
    if np.isclose(d, 0.0):
        # Degenerate triangle fallback
        return (a + b + c) / 3.0

    a2 = ax*ax + ay*ay
    b2 = bx*bx + by*by
    c2 = cx*cx + cy*cy

    ux = (a2*(by-cy) + b2*(cy-ay) + c2*(ay-by)) / d
    uy = (a2*(cx-bx) + b2*(ax-cx) + c2*(bx-ax)) / d
    return np.array([ux, uy], dtype=float)


def build_dual_junctions(points, triangles, circumcenter_clamp=10.0,
                         return_n_clamped=False):
    """
    Tricellular junctions are circumcenters of tension triangles.
    Fully vectorised: no Python loop over triangles.

    For obtuse triangles the circumcenter lies outside the triangle.  When it
    crosses the longest edge it ends up on the wrong side of the shared
    interface between two adjacent triangles, making bonds cross in the
    visualiser.  We detect this with barycentric coordinates: if any
    barycentric coordinate of the circumcenter is negative the circumcenter is
    outside the triangle, and we fall back to the centroid instead.

    circumcenter_clamp : float
        Legacy parameter kept for API compatibility; no longer used.
    return_n_clamped : bool
        If True, return (junctions, n_clamped) instead of just junctions.
        n_clamped is the number of triangles whose circumcenter was outside
        and was replaced by the centroid.
    """
    t = np.asarray(triangles)
    a = points[t[:, 0]]   # (T, 2)
    b = points[t[:, 1]]
    c = points[t[:, 2]]

    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]
    cx, cy = c[:, 0], c[:, 1]

    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))

    centroid = (a + b + c) / 3.0

    a2 = ax*ax + ay*ay
    b2 = bx*bx + by*by
    c2 = cx*cx + cy*cy

    # Use centroid where d≈0 (collinear / degenerate triangle)
    safe_d = np.where(np.abs(d) < 1e-12, 1.0, d)
    ux = (a2*(by - cy) + b2*(cy - ay) + c2*(ay - by)) / safe_d
    uy = (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax)) / safe_d

    degen = np.abs(d) < 1e-12
    ux = np.where(degen, centroid[:, 0], ux)
    uy = np.where(degen, centroid[:, 1], uy)

    # Blend circumcenters that fall outside their own triangle (obtuse triangles)
    # toward the centroid.
    #
    # A hard switch between circumcenter and centroid causes visible flickering
    # when a triangle hovers near the acute/obtuse boundary: one step the
    # circumcenter is just inside (used as-is), next step it is just outside
    # (centroid used instead), producing a large discontinuous jump in the
    # junction position even though the tensions barely changed.
    #
    # Fix: compute a smooth blend weight based on the minimum normalised
    # barycentric coordinate.  When the circumcenter is well inside (all
    # coords positive) the weight is 1 (pure circumcenter).  As it approaches
    # the boundary the weight falls toward 0 (pure centroid) over a soft band
    # of width BLEND_BAND.  This makes the junction position a continuous
    # function of the tensions, eliminating the flicker.
    #
    # Barycentric coordinates of the circumcenter in triangle (a,b,c):
    #   lambda_c = cross_ab / (2 * signed_area)   [= cross_ab / d]
    #   lambda_a = cross_bc / d
    #   lambda_b = cross_ca / d
    # All three are ≥ 0 iff the point is inside.
    cc = np.stack([ux, uy], axis=1)   # (T, 2)
    px, py = cc[:, 0], cc[:, 1]

    cross_ab = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    cross_bc = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    cross_ca = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)

    # Normalised barycentric coordinates (positive inside for CCW triangles).
    # Guard against degenerate triangles (safe_d already excludes |d|<1e-12).
    lam_c = cross_ab / safe_d
    lam_a = cross_bc / safe_d
    lam_b = cross_ca / safe_d

    # Minimum coordinate: negative means outside, zero means on an edge.
    min_lam = np.minimum(np.minimum(lam_a, lam_b), lam_c)

    # Smooth blend weight: 1 when min_lam >= BLEND_BAND (clearly inside),
    # 0 when min_lam <= 0 (on boundary or outside), linear in between.
    BLEND_BAND = 0.05   # fraction of triangle — tune if needed
    w = np.clip(min_lam / BLEND_BAND, 0.0, 1.0)   # (T,)

    # Blended junction = w * circumcenter + (1-w) * centroid
    ux = w * ux + (1.0 - w) * centroid[:, 0]
    uy = w * uy + (1.0 - w) * centroid[:, 1]

    # "clamped" count: triangles where circumcenter is fully or partially outside
    outside = min_lam < BLEND_BAND

    junctions = np.stack([ux, uy], axis=1)
    if return_n_clamped:
        return junctions, int(np.sum(outside))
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
    For each node in the tension triangulation (i.e. each cell), the dual polygon
    is formed by the circumcenters of neighboring triangles, sorted by angle.
    Boundary cells will have truncated/open dual polygons, but this is fine for plotting.
    """
    n = len(points)
    polys = {}

    tri_list_by_node = {i: [] for i in range(n)}
    for tid, tri in enumerate(triangles):
        for v in tri:
            tri_list_by_node[v].append(tid)

    for i in range(n):
        tids = tri_list_by_node[i]
        verts = junctions[tids]
        center = points[i]
        ang = np.arctan2(verts[:, 1] - center[1], verts[:, 0] - center[0])
        order = np.argsort(ang)
        polys[i] = verts[order]
    return polys


def detect_edge_crossings(points, edges):
    """
    Detect crossings between non-adjacent edges in the tension triangulation.

    Two edges cross if their line segments properly intersect (excluding shared
    endpoints). Uses a fully vectorised segment-intersection test so it scales
    to hundreds of edges without a Python loop.

    Returns
    -------
    n_crossings : int
        Number of crossing pairs found.
    crossing_pairs : list of (int, int)
        Indices into `edges` of each crossing pair.
    """
    pts = np.asarray(points)
    E = len(edges)

    # Segment endpoints
    p = pts[edges[:, 0]]   # (E, 2)  start of each edge
    r = pts[edges[:, 1]] - p  # (E, 2)  direction vector

    crossing_pairs = []

    # Build a set of adjacent edge pairs (share a node) to skip
    # represented as frozensets of node indices
    # Two edges are adjacent if they share at least one endpoint
    edge_nodes = [frozenset(edges[i]) for i in range(E)]

    for i in range(E):
        for j in range(i + 1, E):
            # Skip adjacent edges (shared node)
            if edge_nodes[i] & edge_nodes[j]:
                continue

            # Segment i: P + t*R,  t in [0,1]
            # Segment j: Q + u*S,  u in [0,1]
            P, R = p[i], r[i]
            Q, S = p[j], r[j]

            rxs = R[0]*S[1] - R[1]*S[0]   # cross product R x S
            if abs(rxs) < 1e-12:           # parallel or collinear
                continue

            diff = Q - P
            t = (diff[0]*S[1] - diff[1]*S[0]) / rxs
            u = (diff[0]*R[1] - diff[1]*R[0]) / rxs

            if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                crossing_pairs.append((i, j))

    return len(crossing_pairs), crossing_pairs


def compute_force_balance_residuals(points, triangles, junctions, edges, tensions):
    """
    Check sum_cyc tau_ij n_ij at each tricellular junction.

    tau_ij is taken from the explicitly passed tensions array (indexed by edge order),
    and n_ij is the unit normal to the corresponding dual cell edge (perpendicular
    to the tension-triangle edge).

    For a perfect dual construction this should be ~0 up to solver tolerance.
    """
    # Build a lookup from sorted edge tuple -> tension value
    edge_to_tau = {tuple(sorted((edges[k, 0], edges[k, 1]))): tensions[k]
                   for k in range(len(edges))}

    residuals = np.zeros(len(triangles), dtype=float)

    for tid, tri in enumerate(triangles):
        verts = tri
        p = points[verts]

        force_sum = np.zeros(2, dtype=float)

        cyc = [(0, 1), (1, 2), (2, 0)]
        for a, b in cyc:
            edge_key = tuple(sorted((verts[a], verts[b])))
            tau = edge_to_tau[edge_key]
            edge_vec = p[b] - p[a]
            length = np.linalg.norm(edge_vec)
            if length < 1e-14:
                continue
            t_hat = edge_vec / length
            n_hat = np.array([-t_hat[1], t_hat[0]])  # +90 degree rotation
            force_sum += tau * n_hat

        residuals[tid] = np.linalg.norm(force_sum)

    return residuals


# -----------------------------
# Main builder
# -----------------------------

def build_minimal_atn(
    n_layers=4,
    a=1.0,
    rel_noise=0.08,
    seed=0,
    verbose=False
):
    """
    Minimal constant-pressure / free-boundary active tension network geometry.

    Returns a force-balanced tissue geometry as the dual of a tension triangulation.
    """
    points0 = hexagonal_patch_points(n_layers=n_layers, a=a)
    triangles, edges = triangulation_from_points(points0)
    base_tau = base_edge_lengths(points0, edges)
    tensions = random_tensions_from_base(base_tau, rel_noise=rel_noise, seed=seed)

    # Gauge fix: anchor0 fully fixed (removes translation), anchor1 y-fixed (removes rotation).
    # This matches the gauge used during simulation for consistency.
    anchor0 = 0
    anchor1 = pick_anchor1(points0, anchor0)
    points, opt = solve_tension_embedding_gauge_fixed(
        points0, edges, tensions, anchor0=anchor0, anchor1=anchor1, verbose=verbose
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
def kabsch_align_2d(P, Q):
    """
    Align P to Q by the best-fit 2D rotation + translation.
    Returns aligned P.
    P, Q: (N,2)
    """
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)

    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Avoid reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    P_aligned = Pc @ R.T + Q.mean(axis=0)
    return P_aligned

def rescale_result_geometry(result, scale):
    """
    Uniformly rescale all geometric outputs of an ATNResult by `scale`.
    This preserves shape and force-balance structure.
    """
    scaled_points = result.cell_centers_tension_space * scale
    scaled_junctions = result.tricellular_junctions * scale
    scaled_polygons = {cid: poly * scale for cid, poly in result.cell_polygons.items()}

    return ATNResult(
        cell_centers_tension_space=scaled_points,
        edges=result.edges.copy(),
        triangles=result.triangles.copy(),
        tensions=result.tensions * scale,
        tricellular_junctions=scaled_junctions,
        cell_polygons=scaled_polygons,
        edge_to_triangles=result.edge_to_triangles,
        force_balance_residuals=result.force_balance_residuals.copy(),
    )
# -----------------------------
# Plotting
# -----------------------------

def plot_atn(result, ax=None, show_cell_ids=False, show_tension_edges=False):
    """
    Plot the dual tissue geometry.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))

    # Plot cell polygons
    for cid, poly in result.cell_polygons.items():
        if len(poly) >= 3:
            closed = np.vstack([poly, poly[0]])
            ax.plot(closed[:, 0], closed[:, 1], 'k-', lw=1.0, alpha=0.8)
            if show_cell_ids:
                center = poly.mean(axis=0)
                ax.text(center[0], center[1], str(cid), fontsize=8, ha='center', va='center')

    # Plot tricellular junctions
    ax.scatter(
        result.tricellular_junctions[:, 0],
        result.tricellular_junctions[:, 1],
        s=12,
        c='crimson',
        label='tricellular junctions',
        zorder=3
    )

    # Optional: plot tension triangulation
    if show_tension_edges:
        pts = result.cell_centers_tension_space
        for (i, j), tau in zip(result.edges, result.tensions):
            seg = pts[[i, j]]
            ax.plot(seg[:, 0], seg[:, 1], color='steelblue', alpha=0.25, lw=0.8)

    ax.set_aspect('equal')
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Minimal ATN geometry (constant pressure, free boundary)")
    ax.legend(loc='best')
    return ax

def rebuild_atn_from_tensions(points_reference, edges, triangles, tensions,
                              anchor0=0, anchor1=1, x_init=None, verbose=False,
                              target_area=None, area_weight=0.0,
                              area_kind="triangle_sum",
                              edge_min=0.0, edge_weight=0.0,
                              ftol=1e-10, xtol=1e-10, gtol=1e-10,
                              max_nfev=10000):

    points, opt = solve_tension_embedding_gauge_fixed(
        points_template=points_reference,
        edges=edges,
        triangles=triangles,
        tensions=tensions,
        anchor0=anchor0,
        anchor1=anchor1,
        x_init=x_init,
        verbose=verbose,
        target_area=target_area,
        area_weight=area_weight,
        area_kind=area_kind,
        edge_min=edge_min,
        edge_weight=edge_weight,
        ftol=ftol, xtol=xtol, gtol=gtol,
        max_nfev=max_nfev,
    )

    junctions, n_clamped = build_dual_junctions(points, triangles, return_n_clamped=True)
    cell_polygons = build_cell_polygons(points, triangles, junctions)
    edge_to_triangles = build_edge_to_triangles(triangles)
    fb_res = compute_force_balance_residuals(points, triangles, junctions, edges, tensions)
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
    )
    # Attach solver metadata for diagnostics (not part of the dataclass schema)
    result._sol_status = opt.status
    result._sol_nfev   = opt.nfev
    result._sol_cost   = float(opt.cost)
    return result

def simulate_atn_tension_noise(
    initial_result,
    n_steps=100,
    dt=0.01,
    sigma=0.05,
    tau_min=0.1,
    tau_max=1.5,
    seed=0,
    verbose=False,
    store_every=1,
    feedback="none",
    tau_relax=1.0,
    sigma_node=0.01,
    area_constraint=False,
    target_area=None,
    area_weight=0.0,
    area_kind="triangle_sum",
    timing=False,
    ftol=1e-6, xtol=1e-6, gtol=1e-6,
    max_nfev=10000,
    on_frame=None,
    edge_min=0.0,
    edge_weight=0.0,
    stop_on_crossing=True,
    enable_t1=False,
    t1_trigger="primal_length",
    l_min=None,
    T_crit=None,
    tau_new_edge=None,
    t1_verbose=False,
):
    """
    Simulate tension dynamics on an ATN, optionally with T1 transitions.

    T1 transitions
    --------------
    When enable_t1=True, a T1 flip is triggered each step for any interior
    edge that satisfies the chosen trigger criterion.  The topology
    (edges, triangles, edge_to_triangles) is updated in place so the solver
    always sees the current connectivity.  After each flip the two junction
    positions (circumcenters of the affected triangles) are rotated 90° as a
    warm-start for the post-flip embedding solve (Claussen et al. approach).

    t1_trigger : str
        "primal_length" (default, Claussen-style): fire when the physical
        junction-to-junction distance for an edge falls below l_min.  This is
        geometrically natural — the T1 fires when a real-space interface is
        about to vanish, regardless of the tension distribution.
        "tension_ratio" (original Brauns-style): fire when tau/tau_mean > T_crit.
    l_min : float or None
        Junction distance threshold for primal_length trigger.
        Default L_MIN_DEFAULT (0.15 in tension-space units).
    T_crit : float or None
        Relative tension threshold for tension_ratio trigger.
        Default √2 ≈ 1.414 (Brauns et al. 2024).
    tau_new_edge : float or None
        Tension assigned to the new interface after a flip.  If None (default),
        uses the actual distance between the two newly-connected nodes in tension
        space — this starts the solver already satisfied and avoids collapse.
        Pass a fixed float (e.g. tau_min) to force passive initialisation.
    t1_verbose : bool
        If True, print a line for each flip that occurs.

    Original docstring
    ------------------
    Simulate tension dynamics on a fixed ATN topology.

    feedback='none':
        d tau = sigma dW  (pure noise, no drift)

    feedback='positive':
        d tau = +(1/tau_relax) tau dt + sigma dW  (exponential growth)

    feedback='contrast':
        d tau = +(1/tau_relax)(tau - mean(tau)) dt + sigma dW  (amplify deviations)

    feedback='negative':
        d tau = -(1/tau_relax) tau dt + sigma dW  (relaxation toward zero)

    Parameters
    ----------
    tau_min, tau_max : float
        Hard bounds applied to tensions after each step via clipping.
    sigma_node : float
        Noise amplitude added to cell-center positions in tension space each step.
        Note: these are tension-space positions, not physical cell coordinates.
    area_constraint : bool
        If True, enforce a soft global area constraint during each embedding solve.
    target_area : float or None
        Target area for the embedding solve. If None and area_constraint is True,
        the area of the initial geometry is used.
    area_weight : float
        Strength of the soft area residual appended to the least-squares solve.
    area_kind : str
        'triangle_sum' (default, recommended) — sum of all triangle areas in
        tension space. Robust to boundary outliers; no single node can satisfy
        the constraint by stretching away from the tissue bulk.
        'junction_hull' — convex hull of dual junctions. Kept for backwards
        compatibility but susceptible to boundary node artefacts under strong
        feedback.
    timing : bool
        If True, print a per-step timing breakdown showing time spent on
        tension update, embedding solve, and total wall time. A summary
        is printed at the end.
    on_frame : callable or None
        Optional callback invoked for every stored frame immediately after
        it is computed. Signature: on_frame(frame_index, ATNResult).
        Use this to write frames to disk as they are produced rather than
        waiting for the full simulation to finish.
    edge_min : float
        Minimum allowed edge length in tension space. Edges shorter than this
        receive a soft penalty during the embedding solve. Set to 0 to disable.
        A reasonable starting value is 0.2 * mean(tensions).
    edge_weight : float
        Strength of the soft edge-length floor penalty. Higher values enforce
        the floor more stiffly. Start around 100–500 (similar scale to area_weight).
    stop_on_crossing : bool
        If True (default), the simulation raises a RuntimeError and stops as
        soon as any edge crossing is detected, printing which step it occurred
        and which edge pair crossed. Set to False to warn but continue.
    """
    rng = np.random.default_rng(seed)

    # Topology — kept mutable so T1 transitions can update it each step
    edges = np.array(initial_result.edges, dtype=int)
    triangles = np.array(initial_result.triangles, dtype=int)
    edge_to_triangles = dict(initial_result.edge_to_triangles)

    points_reference = initial_result.cell_centers_tension_space.copy()
    current_points = points_reference.copy()
    current_tau = initial_result.tensions.copy()

    anchor0 = 0
    anchor1 = pick_anchor1(points_reference, anchor0)

    # T1 defaults
    _t1_T_crit = T_CRIT_DEFAULT if T_crit is None else float(T_crit)
    _t1_l_min  = L_MIN_DEFAULT  if l_min  is None else float(l_min)
    # tau_new_edge=None is passed through to apply_all_t1s, which uses the
    # actual p-q distance in tension space as the new edge tension (recommended).

    if area_constraint:
        if target_area is None:
            if area_kind == "per_cell":
                # Compute per-cell target areas from the initial geometry.
                # Each interior cell's target is the area of its initial dual polygon.
                _pts0  = initial_result.cell_centers_tension_space
                _tris0 = initial_result.triangles
                _cc0   = initial_result.tricellular_junctions
                # node → triangle fan
                _n2t = {}
                for _tid, _tri in enumerate(_tris0):
                    for _v in _tri:
                        _n2t.setdefault(int(_v), []).append(_tid)
                # boundary nodes
                _e2t0 = {}
                for _tid, _tri in enumerate(_tris0):
                    for _i in range(3):
                        _u, _v = int(_tri[_i]), int(_tri[(_i+1) % 3])
                        _key = tuple(sorted((_u, _v)))
                        _e2t0.setdefault(_key, []).append(_tid)
                _bn0 = set()
                for (_u, _v), _tl in _e2t0.items():
                    if len(_tl) == 1:
                        _bn0.add(_u); _bn0.add(_v)
                # build per-node target area array (full length N; boundary = NaN)
                _N = len(_pts0)
                target_area = np.full(_N, np.nan)
                for _node, _tids in _n2t.items():
                    if _node in _bn0:
                        continue
                    _verts = _cc0[_tids]
                    _ctr   = _pts0[_node]
                    _angs  = np.arctan2(_verts[:,1]-_ctr[1], _verts[:,0]-_ctr[0])
                    _verts = _verts[np.argsort(_angs)]
                    _x, _y = _verts[:,0], _verts[:,1]
                    target_area[_node] = 0.5 * abs(
                        np.dot(_x, np.roll(_y,-1)) - np.dot(_y, np.roll(_x,-1)))
            else:
                target_area = total_tissue_area_from_junctions(
                    initial_result.tricellular_junctions)
    else:
        target_area = None
        area_weight = 0.0

    results = [initial_result]
    frame_count = 0
    _prev_junctions   = initial_result.tricellular_junctions.copy()
    current_junctions = initial_result.tricellular_junctions.copy()
    if on_frame is not None:
        on_frame(frame_count, initial_result)

    # T1 event log: list of dicts {frame, atom_ids}
    # frame    — stored-frame index (same indexing as results / the atoms files)
    # atom_ids — set of 1-based atom IDs whose junction positions jumped this step
    t1_events = []

    # Timing accumulators
    t_tension_total = 0.0
    t_solve_total   = 0.0
    t_total_total   = 0.0

    for step in range(1, n_steps + 1):
        t_step_start = time.perf_counter()

        # ---- tension update ----
        t0 = time.perf_counter()
        dW = np.sqrt(dt) * rng.normal(size=len(current_tau))

        if feedback == "none":
            drift = 0.0
        elif feedback == "positive":
            drift = (1.0 / tau_relax) * current_tau
        elif feedback == "contrast":
            tau_mean = np.mean(current_tau)
            drift = (1.0 / tau_relax) * (current_tau - tau_mean)
        elif feedback == "negative":
            drift = -(1.0 / tau_relax) * current_tau
        else:
            raise ValueError("feedback must be one of: 'none', 'positive', 'contrast', 'negative'")

        current_tau = current_tau + drift * dt + sigma * dW
        current_tau = np.clip(current_tau, tau_min, tau_max)

        # ---- T1 transitions (optional) ----
        if enable_t1:
            # Snapshot triangle array before flip to detect which tids changed.
            _tris_before = triangles.copy()
            # Pass current junctions for the primal_length trigger.
            # apply_all_t1s returns updated junctions with the 90° rotation
            # warm-start applied (Claussen-style) for each flipped pair.
            edges, triangles, current_tau, edge_to_triangles, n_flips, current_points, current_junctions = apply_all_t1s(
                edges, triangles, current_tau, edge_to_triangles,
                trigger=t1_trigger,
                junctions=current_junctions,
                l_min=_t1_l_min,
                T_crit=_t1_T_crit,
                tau_new=tau_new_edge,
                verbose=t1_verbose,
                points=current_points,
            )
            if n_flips > 0:
                if timing or t1_verbose:
                    print(f"  step {step}: {n_flips} T1 flip(s)")
                # Record which atom IDs (1-based triangle IDs) had their junction
                # positions displaced by the flip, for VACF masking later.
                _changed_tids = set(
                    int(tid) for tid in range(len(triangles))
                    if not np.array_equal(triangles[tid], _tris_before[tid])
                )
                # Also flag all triangles adjacent to flipped nodes — their
                # circumcenters shift too even if their vertex list didn't change.
                _flipped_nodes = set()
                for tid in _changed_tids:
                    for n in triangles[tid]:
                        _flipped_nodes.add(int(n))
                for tid in range(len(triangles)):
                    if any(n in _flipped_nodes for n in triangles[tid]):
                        _changed_tids.add(tid)
                _next_frame = frame_count + 1  # frame that will be stored after this step
                t1_events.append({
                    "frame": _next_frame,
                    "atom_ids": {tid + 1 for tid in _changed_tids},  # 1-based
                })
                # After a topology change, re-solve immediately using current_points
                # (which has p,q repositioned by apply_all_t1s) as the warm-start.
                # Keep anchor0/anchor1 fixed to the same nodes chosen at the start
                # of the simulation — changing anchors after a flip would shift the
                # gauge and destabilise the whole network.
                # Use points_reference as the template (defines the gauge frame)
                # and current_points as the initial guess.
                post_flip_pts, _ = solve_tension_embedding_gauge_fixed(
                    points_template=points_reference,
                    edges=edges,
                    triangles=triangles,
                    tensions=current_tau,
                    anchor0=anchor0,
                    anchor1=anchor1,
                    x_init=current_points,
                    target_area=target_area,
                    area_weight=area_weight,
                    area_kind=area_kind,
                    edge_min=edge_min,
                    edge_weight=edge_weight,
                    ftol=ftol, xtol=xtol, gtol=gtol,
                    max_nfev=max_nfev,
                )
                points_reference = post_flip_pts.copy()
                current_points = post_flip_pts.copy()
                # After the post-flip solve, ensure all triangles have consistent CCW
                # winding.  The solver has no orientation constraint, so a very obtuse
                # triangle can flip sign (CW).  When that happens, build_dual_junctions
                # computes the circumcenter on the wrong side of the shared edge, causing
                # crossed bonds in the visualiser.  Fix: swap two vertices to restore CCW.
                n_rewound = 0
                for _tid in range(len(triangles)):
                    _tri = triangles[_tid]
                    _a, _b, _c = (current_points[_tri[0]],
                                  current_points[_tri[1]],
                                  current_points[_tri[2]])
                    _sa = 0.5*(((_b[0]-_a[0])*(_c[1]-_a[1]))
                             - ((_b[1]-_a[1])*(_c[0]-_a[0])))
                    if _sa < 0:
                        # Swap vertices 1 and 2 to flip winding CCW
                        triangles[_tid, 1], triangles[_tid, 2] = (
                            int(triangles[_tid, 2]), int(triangles[_tid, 1])
                        )
                        n_rewound += 1
                        if t1_verbose:
                            print(f"    [rewind] Triangle {_tid} was CW (sa={_sa:.4f}), "
                                  f"swapped vertices 1↔2 → now {list(triangles[_tid])}")
                if n_rewound > 0:
                    # Rebuild edge_to_triangles since triangle vertex order changed
                    edge_to_triangles = _build_edge_to_triangles(triangles)
                    if t1_verbose:
                        print(f"    Rewound {n_rewound} triangle(s) to CCW.")
                # Recompute junctions from the post-flip tension-space positions
                # so the next step's primal_length trigger sees up-to-date geometry.
                current_junctions = build_dual_junctions(current_points, triangles)

        t_tension = time.perf_counter() - t0

        # ---- embedding solve ----
        t0 = time.perf_counter()
        res = rebuild_atn_from_tensions(
            points_reference=points_reference,
            edges=edges,
            triangles=triangles,
            tensions=current_tau,
            anchor0=anchor0,
            anchor1=anchor1,
            x_init=current_points,
            verbose=verbose,
            target_area=target_area,
            area_weight=area_weight,
            area_kind=area_kind,
            edge_min=edge_min,
            edge_weight=edge_weight,
            ftol=ftol, xtol=xtol, gtol=gtol,
            max_nfev=max_nfev,
        )
        t_solve = time.perf_counter() - t0

        # --- Crossing check ---
        if res.n_crossings > 0:
            _, crossing_pairs = detect_edge_crossings(res.cell_centers_tension_space, edges)
            msg = (
                f"\nEdge crossing detected at step {step}! "
                f"{res.n_crossings} crossing pair(s).\n"
                f"  Crossing edge pairs (indices into edges array): {crossing_pairs}\n"
                f"  Tip: increase edge_weight/edge_min, reduce sigma or dt, "
                f"or reduce tau_min."
            )
            if stop_on_crossing:
                # Store what we have so far before raising
                if step % store_every == 0:
                    results.append(res)
                    if on_frame is not None:
                        on_frame(frame_count + 1, res)
                raise RuntimeError(msg)
            else:
                print(f"WARNING: {msg}")

        current_points = res.cell_centers_tension_space.copy()
        # Keep local topology variables in sync with the solved result.
        # rebuild_atn_from_tensions rebuilds edge_to_triangles from the current
        # triangles array, so res.edge_to_triangles is always fresh.
        edge_to_triangles = res.edge_to_triangles
        if sigma_node > 0.0:
            node_dW = np.sqrt(dt) * rng.normal(size=current_points.shape)
            current_points = current_points + sigma_node * node_dW

        t_step = time.perf_counter() - t_step_start
        t_tension_total += t_tension
        t_solve_total   += t_solve
        t_total_total   += t_step

        # Per-step diagnostic: always printed (compact single line)
        _tau = current_tau
        _jdisp = float(np.max(np.linalg.norm(
            res.tricellular_junctions - _prev_junctions, axis=1
        )))
        _prev_junctions   = res.tricellular_junctions.copy()
        current_junctions = res.tricellular_junctions.copy()
        _fb_max = float(np.max(res.force_balance_residuals))
        _status_map = {-1: "maxfev", 0: "???", 1: "gtol", 2: "ftol", 3: "xtol", 4: "both"}
        _sol_status = getattr(res, '_sol_status', '?')
        _sol_nfev   = getattr(res, '_sol_nfev', '?')
        _sol_label  = _status_map.get(_sol_status, str(_sol_status))
        print(
            f"step {step:4d} | "
            f"tau [{_tau.min():.3f}, {_tau.mean():.3f}, {_tau.max():.3f}] "
            f"std={_tau.std():.4f} | "
            f"clamped={res.n_clamped}/{len(res.triangles)} | "
            f"cross={res.n_crossings} | "
            f"fb_max={_fb_max:.3e} | "
            f"jdisp_max={_jdisp:.4f} | "
            f"solver={_sol_label}({_sol_nfev}nfev)"
            + (f" | {t_solve*1e3:.1f}ms" if timing else "")
        )
        if timing:
            print(
                f"       tension: {t_tension*1e3:.2f}ms | "
                f"step total: {t_step*1e3:.2f}ms"
            )

        if step % store_every == 0:
            results.append(res)
            frame_count += 1
            if on_frame is not None:
                on_frame(frame_count, res)

    if timing:
        print(
            f"\n--- Timing summary ({n_steps} steps) ---\n"
            f"  Tension update  : {t_tension_total:.3f} s total, "
            f"{t_tension_total/n_steps*1e3:.2f} ms/step\n"
            f"  Embedding solve : {t_solve_total:.3f} s total, "
            f"{t_solve_total/n_steps*1e3:.2f} ms/step  "
            f"({100*t_solve_total/t_total_total:.0f}% of wall time)\n"
            f"  Total wall time : {t_total_total:.3f} s"
        )

    return results, t1_events



def solve_tension_embedding_gauge_fixed(points_template, edges, tensions,
                                        triangles=None,
                                        anchor0=0, anchor1=1, x_init=None,
                                        verbose=False,
                                        target_area=None,
                                        area_weight=0.0,
                                        area_kind="triangle_sum",
                                        edge_min=0.0,
                                        edge_weight=0.0,
                                        ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                        max_nfev=10000):
    """
    Solve for point positions so edge lengths match target tensions,
    while removing global translation and rotation from the solution.

    Gauge fixing:
      - point anchor0: fix x and y
      - point anchor1: fix y only
    This removes:
      - 2 translations
      - 1 rotation

    points_template : (N,2)
        Reference positions used to define the gauge.
    x_init : (N,2) or None
        Initial guess for the full point set.

    Optional soft area constraint
    -----------------------------
    If target_area is not None and area_weight > 0, an additional residual
    sqrt(area_weight) * (A(pts) - target_area) is appended to the edge-length
    residuals. This keeps the problem in least-squares form and acts like a
    global pressure / area-restoring term during the embedding solve.

    Optional soft edge-length floor
    --------------------------------
    If edge_min > 0 and edge_weight > 0, a penalty residual is appended for
    every edge whose current length falls below edge_min:

        sqrt(edge_weight) * max(0, edge_min - length_ij)

    This is zero for edges above the floor and grows linearly as an edge
    shortens below it, discouraging node crossings without hard constraints.
    edge_min should be set relative to the typical tension magnitude
    (e.g. 0.1–0.3 * mean tension).
    """

    pts_ref = points_template.copy()
    n = len(pts_ref)

    if x_init is None:
        pts0 = pts_ref.copy()
    else:
        pts0 = x_init.copy()

    # Build vectorised index arrays for the free DOFs
    # free_rows[k], free_cols[k] give the (node, xy) index of the k-th free variable.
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
        # Vectorised: no Python loop, single numpy index-assignment
        pts = pts_ref.copy()
        pts[free_rows, free_cols] = x
        return pts

    _use_edge_floor = (edge_min > 0.0) and (edge_weight > 0.0)
    _sqrt_ew = np.sqrt(edge_weight) if _use_edge_floor else 0.0

    # ---- Area constraint setup ----
    # area_kind == "triangle_sum"  → one global residual (sum of triangle areas)
    # area_kind == "junction_hull" → one global residual (convex hull of junctions)
    # area_kind == "per_cell"      → one residual per interior cell (dual polygon area)
    _use_area = (target_area is not None) and (area_weight > 0.0) and (triangles is not None)
    _sqrt_aw  = np.sqrt(area_weight) if _use_area else 0.0

    # For per-cell mode: identify interior nodes and precompute their triangle fans.
    # A node is interior if all of its adjacent edges are shared by two triangles
    # (equivalently, it does not appear in any boundary edge).
    _per_cell = _use_area and (area_kind == "per_cell")
    _interior_nodes = []      # node ids whose cell polygon is closed (interior cells)
    _node_tri_ids   = []      # parallel list: triangle ids around each interior node
    if _per_cell:
        # Build node → triangle fan map
        _node_to_tris = {}
        for tid, tri in enumerate(triangles):
            for v in tri:
                _node_to_tris.setdefault(int(v), []).append(tid)

        # Boundary nodes appear in at least one boundary edge
        _e2t_local = {}
        for tid, tri in enumerate(triangles):
            for i in range(3):
                u, v = int(tri[i]), int(tri[(i+1) % 3])
                key = tuple(sorted((u, v)))
                _e2t_local.setdefault(key, []).append(tid)
        _boundary_nodes_local = set()
        for (u, v), tlist in _e2t_local.items():
            if len(tlist) == 1:
                _boundary_nodes_local.add(u)
                _boundary_nodes_local.add(v)

        for node, tids in _node_to_tris.items():
            if node not in _boundary_nodes_local:
                _interior_nodes.append(node)
                _node_tri_ids.append(tids)

        # Per-cell target: if target_area is a scalar use it as the per-cell target;
        # if it's an array of length N use it directly per interior cell.
        if np.isscalar(target_area):
            _cell_targets = np.full(len(_interior_nodes), float(target_area))
        else:
            _cell_targets = np.array([target_area[n] for n in _interior_nodes], dtype=float)
        # Normalise by sqrt(target_area) so residual has units of length,
        # matching the edge-length residuals in magnitude. This prevents the
        # area constraint from dominating the solver when tensions are large.
        _cell_scales = np.maximum(np.sqrt(_cell_targets), 1e-6)

    def _polygon_area(verts):
        """Signed area of a polygon via the shoelace formula. verts: (k,2)."""
        x, y = verts[:, 0], verts[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def residuals(x):
        pts = unpack(x)
        vec = pts[edges[:, 1]] - pts[edges[:, 0]]
        lengths = np.linalg.norm(vec, axis=1)
        res = [lengths - tensions]

        if _use_area:
            if area_kind == "triangle_sum":
                area = total_tissue_area_from_triangles(pts, triangles)
                scale = max(float(target_area) ** 0.5, 1e-6)   # length units
                res.append(np.array([_sqrt_aw * (area - target_area) / scale]))

            elif area_kind == "junction_hull":
                junctions = build_dual_junctions(pts, triangles)
                area = total_tissue_area_from_junctions(junctions)
                scale = max(float(target_area) ** 0.5, 1e-6)   # length units
                res.append(np.array([_sqrt_aw * (area - target_area) / scale]))

            elif area_kind == "per_cell":
                # Compute all circumcenters once, then extract per-cell polygon areas.
                cc = build_dual_junctions(pts, triangles)   # (T, 2)
                cell_res = np.empty(len(_interior_nodes), dtype=float)
                for k, (nid, tids, tgt, sc) in enumerate(zip(
                        _interior_nodes, _node_tri_ids, _cell_targets, _cell_scales)):
                    verts  = cc[tids]
                    center = pts[nid]
                    angles = np.arctan2(verts[:, 1] - center[1],
                                        verts[:, 0] - center[0])
                    verts  = verts[np.argsort(angles)]
                    cell_res[k] = _sqrt_aw * (_polygon_area(verts) - tgt) / sc
                res.append(cell_res)

        # Soft edge-length floor: penalise edges shorter than edge_min
        if _use_edge_floor:
            shortfall = np.maximum(0.0, edge_min - lengths)
            violations = shortfall[shortfall > 0.0]
            if len(violations) > 0:
                res.append(_sqrt_ew * violations)

        return np.concatenate(res)

    sol = least_squares(
        residuals,
        x0,
        method="trf",
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_nfev=max_nfev,
        verbose=2 if verbose else 0,
    )

    pts = unpack(sol.x)
    return pts, sol

def write_atoms_lammpstrj_frame(result, filename, timestep=0, atom_type=1, padding=1.0):
    """
    Write one frame in proper LAMMPS dump custom format:

    ITEM: TIMESTEP
    ITEM: NUMBER OF ATOMS
    ITEM: BOX BOUNDS ...
    ITEM: ATOMS type id xu yu zu
    """
    pts = result.tricellular_junctions
    n = len(pts)

    xlo, ylo = pts.min(axis=0) - padding
    xhi, yhi = pts.max(axis=0) + padding
    zlo, zhi = -0.5, 0.5

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(f"{n}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{zlo:.8f} {zhi:.8f}\n")
        f.write("ITEM: ATOMS type id xu yu zu\n")
        for i, p in enumerate(pts, start=1):
            x, y = p[:2]
            z = 0.0
            f.write(f"{atom_type:d} {i:d} {x:.8f} {y:.8f} {z:.8f}\n")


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
    Write one frame in a LAMMPS-like dump local format:

    ITEM: TIMESTEP
    ITEM: NUMBER OF ENTRIES
    ITEM: BOX BOUNDS ...
    ITEM: ENTRIES index c_top1 c_top2 c_tension
    """
    pts = result.tricellular_junctions
    bonds = build_junction_bonds_with_tension(
        result.edge_to_triangles,
        result.edges,
        result.tensions
    )

    xlo, ylo = pts.min(axis=0) - padding
    xhi, yhi = pts.max(axis=0) + padding
    zlo, zhi = -0.5, 0.5

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ENTRIES\n")
        f.write(f"{len(bonds)}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{zlo:.8f} {zhi:.8f}\n")
        f.write("ITEM: ENTRIES index atom1 atom2 tension\n")
        for bid, (a, b, tau) in enumerate(bonds, start=1):
            f.write(f"{bid:d} {a:d} {b:d} {tau:.8f}\n")

def write_tensionnet_atoms_frame(result, filename, timestep=0, padding=1.0):
    """
    Write the tension-network nodes (cell centres in tension space) as a
    LAMMPS dump custom file readable by OVITO.

    Format: ITEM: ATOMS type id xu yu zu
    Each atom is one cell; its position is its tension-space coordinate.
    """
    pts = result.cell_centers_tension_space
    n = len(pts)

    xlo, ylo = pts.min(axis=0) - padding
    xhi, yhi = pts.max(axis=0) + padding
    zlo, zhi = -0.5, 0.5

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ATOMS\n")
        f.write(f"{n}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{zlo:.8f} {zhi:.8f}\n")
        f.write("ITEM: ATOMS type id xu yu zu\n")
        for i, p in enumerate(pts, start=1):
            x, y = p[:2]
            f.write(f"1 {i:d} {x:.8f} {y:.8f} 0.00000000\n")


def write_tensionnet_bonds_frame(result, filename, timestep=0, padding=1.0):
    """
    Write the tension-network edges (cell-cell interfaces) as a LAMMPS dump
    local file readable by OVITO.

    Format: ITEM: ENTRIES index atom1 atom2 tension
    Each entry is one edge of the tension triangulation; atom1/atom2 are the
    1-based IDs of the two cell nodes it connects, and tension is tau_ij.
    """
    pts = result.cell_centers_tension_space

    xlo, ylo = pts.min(axis=0) - padding
    xhi, yhi = pts.max(axis=0) + padding
    zlo, zhi = -0.5, 0.5

    edges    = result.edges      # (E, 2) 0-based node indices
    tensions = result.tensions   # (E,)

    with open(filename, "w") as f:
        f.write("ITEM: TIMESTEP\n")
        f.write(f"{timestep}\n")
        f.write("ITEM: NUMBER OF ENTRIES\n")
        f.write(f"{len(edges)}\n")
        f.write("ITEM: BOX BOUNDS pp pp pp\n")
        f.write(f"{xlo:.8f} {xhi:.8f}\n")
        f.write(f"{ylo:.8f} {yhi:.8f}\n")
        f.write(f"{zlo:.8f} {zhi:.8f}\n")
        f.write("ITEM: ENTRIES index atom1 atom2 tension\n")
        for bid, ((a, b), tau) in enumerate(zip(edges, tensions), start=1):
            f.write(f"{bid:d} {a+1:d} {b+1:d} {tau:.8f}\n")


def write_atoms_and_bonds_sequence(results, atoms_dir, bonds_dir,
                                   atom_prefix="atoms",
                                   bond_prefix="bonds",
                                   pad=5):
    """
    Write two files per stored frame:
      atoms_dir/atoms.00000.dat
      bonds_dir/bonds.00000.dat

    Parameters
    ----------
    results : list[ATNResult] or ATNResult
    atoms_dir : str or Path
    bonds_dir : str or Path
    atom_prefix : str
    bond_prefix : str
    pad : int
        zero-padding width for frame number
    """
    if not isinstance(results, (list, tuple)):
        results = [results]

    atoms_dir = Path(atoms_dir)
    bonds_dir = Path(bonds_dir)
    atoms_dir.mkdir(parents=True, exist_ok=True)
    bonds_dir.mkdir(parents=True, exist_ok=True)

    for frame, res in enumerate(results):
        frame_str = f"{frame:0{pad}d}"

        atom_file = atoms_dir / f"{atom_prefix}.{frame_str}.data"
        bond_file = bonds_dir / f"{bond_prefix}.{frame_str}.data"

        write_atoms_lammpstrj_frame(res, atom_file)
        write_bonds_localdump_frame(res, bond_file)

    print(f"Wrote {len(results)} atom files to {atoms_dir}")
    print(f"Wrote {len(results)} bond files to {bonds_dir}")


# -----------------------------
# Simple script usage
# -----------------------------

if __name__ == "__main__":
    res = build_minimal_atn(nx=7, ny=7, a=1.0, rel_noise=0.06, seed=1, verbose=False)
    print("Max force-balance residual at junctions:", np.max(res.force_balance_residuals))
    print("Mean force-balance residual at junctions:", np.mean(res.force_balance_residuals))

    fig, ax = plt.subplots(figsize=(8, 8))
    plot_atn(res, ax=ax, show_cell_ids=False, show_tension_edges=False)
    plt.show()