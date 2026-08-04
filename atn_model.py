# atn_model.py
#
# Active Tension Network model — no T1 transitions.
#
# Edges can shrink to tau_min (where they stay until tension increases again).
# Topology is fixed for the entire simulation.

import time
import numpy as np
from dataclasses import dataclass
from scipy.optimize import least_squares
from scipy.spatial import Delaunay, ConvexHull
import matplotlib.pyplot as plt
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


def base_edge_lengths(points, edges):
    d = points[edges[:, 1]] - points[edges[:, 0]]
    return np.linalg.norm(d, axis=1)


def random_tensions_from_base(base_lengths, rel_noise=0.08, seed=0, positive_floor=1e-3):
    """
    Random positive tensions around the regular lattice value.
    Uses a lognormal perturbation so all values stay positive.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=rel_noise, size=len(base_lengths))
    tau = base_lengths * np.exp(noise)
    return np.maximum(tau, positive_floor)


def build_dual_junctions(points, triangles, return_n_clamped=False):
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
    t = np.asarray(triangles)
    a = points[t[:, 0]]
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

    safe_d = np.where(np.abs(d) < 1e-12, 1.0, d)
    ux = (a2*(by - cy) + b2*(cy - ay) + c2*(ay - by)) / safe_d
    uy = (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax)) / safe_d

    degen = np.abs(d) < 1e-12
    ux = np.where(degen, centroid[:, 0], ux)
    uy = np.where(degen, centroid[:, 1], uy)

    # Smooth blend: circumcenter -> centroid for obtuse triangles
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


def compute_force_balance_residuals(points, triangles, junctions, edges, tensions):
    """
    At each tricellular junction, compute |sum_cyc tau_ij * n_ij|.
    Should be ~0 for a force-balanced geometry.
    """
    edge_to_tau = {tuple(sorted((edges[k, 0], edges[k, 1]))): tensions[k]
                   for k in range(len(edges))}
    residuals = np.zeros(len(triangles), dtype=float)
    for tid, tri in enumerate(triangles):
        p = points[tri]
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

def total_tissue_area_from_triangles(points, triangles):
    """Sum of triangle areas in tension space (shoelace formula)."""
    t = np.asarray(triangles)
    a = points[t[:, 0]]
    b = points[t[:, 1]]
    c = points[t[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) \
          - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return 0.5 * np.sum(np.abs(cross))


def solve_tension_embedding_gauge_fixed(points_template, edges, tensions,
                                        triangles=None,
                                        anchor0=0, anchor1=1,
                                        x_init=None,
                                        target_area=None,
                                        area_weight=0.0,
                                        ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                        max_nfev=10000,
                                        verbose=False):
    """
    Solve for point positions so that edge lengths match target tensions.

    Gauge fixing removes global translation and rotation:
      - anchor0: fix x and y
      - anchor1: fix y only

    Optional area constraint: if target_area and area_weight are set, a soft
    penalty sqrt(area_weight) * (A - target_area) / sqrt(target_area) is
    appended to the edge-length residuals to keep the tissue area constant.
    """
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
        vec = pts[edges[:, 1]] - pts[edges[:, 0]]
        lengths = np.linalg.norm(vec, axis=1)
        res = [lengths - tensions]
        if _use_area:
            area = total_tissue_area_from_triangles(pts, triangles)
            scale = max(float(target_area) ** 0.5, 1e-6)
            res.append(np.array([_sqrt_aw * (area - target_area) / scale]))
        return np.concatenate(res)

    sol = least_squares(residuals, x0, method="trf",
                        ftol=ftol, xtol=xtol, gtol=gtol,
                        max_nfev=max_nfev,
                        verbose=2 if verbose else 0)
    pts = unpack(sol.x)
    return pts, sol


def rebuild_atn_from_tensions(points_reference, edges, triangles, tensions,
                              anchor0=0, anchor1=1, x_init=None,
                              target_area=None, area_weight=0.0,
                              ftol=1e-6, xtol=1e-6, gtol=1e-6,
                              max_nfev=10000, verbose=False):
    """
    Given a new set of tensions, solve the embedding and return an ATNResult.
    """
    points, opt = solve_tension_embedding_gauge_fixed(
        points_template=points_reference,
        edges=edges,
        triangles=triangles,
        tensions=tensions,
        anchor0=anchor0,
        anchor1=anchor1,
        x_init=x_init,
        target_area=target_area,
        area_weight=area_weight,
        ftol=ftol, xtol=xtol, gtol=gtol,
        max_nfev=max_nfev,
        verbose=verbose,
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


# -----------------------------
# Plotting
# -----------------------------

def plot_atn(result, ax=None, show_cell_ids=False, show_tension_edges=False):
    """Plot the dual tissue geometry (cell polygons + tricellular junctions)."""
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
        for (i, j), tau in zip(result.edges, result.tensions):
            seg = pts[[i, j]]
            ax.plot(seg[:, 0], seg[:, 1], color='steelblue', alpha=0.25, lw=0.8)

    ax.set_aspect('equal')
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc='best')
    return ax


# -----------------------------
# Simulation
# -----------------------------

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
    area_constraint=False,
    target_area=None,
    area_weight=0.0,
    stop_on_crossing=True,
    ftol=1e-6, xtol=1e-6, gtol=1e-6,
    max_nfev=10000,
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
          'positive' — exponential growth:         d tau = +(1/tau_relax) tau dt + sigma dW
          'contrast' — amplify deviations from mean: d tau = +(1/tau_relax)(tau - mean) dt + sigma dW
    tau_relax : float
        Relaxation timescale for feedback rules (ignored when feedback='none').
    area_constraint : bool
        If True, enforce a soft global area constraint during each embedding solve.
    target_area : float or None
        Target tissue area. If None, uses the area of the initial geometry.
    area_weight : float
        Strength of the area constraint (try 500 as a starting point).
    stop_on_crossing : bool
        If True (default), raise an error and stop if edge crossings are detected.

    Returns
    -------
    results : list of ATNResult
        Stored frames (includes the initial frame as frame 0).
    """
    rng = np.random.default_rng(seed)

    edges = np.array(initial_result.edges, dtype=int)
    triangles = np.array(initial_result.triangles, dtype=int)

    points_reference = initial_result.cell_centers_tension_space.copy()
    current_points = points_reference.copy()
    current_tau = initial_result.tensions.copy()

    anchor0 = 0
    anchor1 = pick_anchor1(points_reference, anchor0)

    if area_constraint and target_area is None:
        target_area = total_tissue_area_from_triangles(
            initial_result.cell_centers_tension_space,
            initial_result.triangles,
        )

    results = [initial_result]

    _status_map = {-1: "maxfev", 0: "???", 1: "gtol", 2: "ftol", 3: "xtol", 4: "both"}

    for step in range(1, n_steps + 1):

        # ---- tension update (Euler-Maruyama) ----
        dW = np.sqrt(dt) * rng.normal(size=len(current_tau))

        if feedback == "none":
            drift = 0.0
        elif feedback == "negative":
            drift = -(1.0 / tau_relax) * current_tau
        elif feedback == "positive":
            drift = +(1.0 / tau_relax) * current_tau
        elif feedback == "contrast":
            drift = +(1.0 / tau_relax) * (current_tau - np.mean(current_tau))
        else:
            raise ValueError(f"feedback must be 'none', 'negative', 'positive', or 'contrast'; got '{feedback}'")

        current_tau = current_tau + drift * dt + sigma * dW
        current_tau = np.clip(current_tau, tau_min, tau_max)

        # ---- embedding solve ----
        res = rebuild_atn_from_tensions(
            points_reference=points_reference,
            edges=edges,
            triangles=triangles,
            tensions=current_tau,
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
                f"Tip: reduce sigma, dt, or tau_min, or increase area_weight."
            )
            if stop_on_crossing:
                raise RuntimeError(msg)
            else:
                print(f"WARNING: {msg}")

        current_points = res.cell_centers_tension_space.copy()

        _sol_label = _status_map.get(getattr(res, '_sol_status', '?'), '?')
        _sol_nfev  = getattr(res, '_sol_nfev', '?')
        print(
            f"step {step:4d} | "
            f"tau [{current_tau.min():.3f}, {current_tau.mean():.3f}, {current_tau.max():.3f}] "
            f"std={current_tau.std():.4f} | "
            f"clamped={res.n_clamped}/{len(res.triangles)} | "
            f"cross={res.n_crossings} | "
            f"solver={_sol_label}({_sol_nfev}nfev)"
        )

        if step % store_every == 0:
            results.append(res)

    return results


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
    xlo, ylo = pts.min(axis=0) - padding
    xhi, yhi = pts.max(axis=0) + padding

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
        for i, p in enumerate(pts, start=1):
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
