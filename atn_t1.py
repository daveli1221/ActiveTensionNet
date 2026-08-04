# atn_t1.py
#
# T1 transition logic for the Active Tension Network (ATN) framework.
#
# A T1 transition is an edge flip in the tension triangulation.  Two trigger
# modes are supported:
#
#   "primal_length"  (default, Claussen-style)
#       A T1 fires when the physical junction-to-junction distance for an
#       interior edge falls below l_min.  This is geometrically natural: it
#       fires when a real-space interface is about to vanish.
#
#   "tension_ratio"  (original Brauns-style)
#       A T1 fires when tau[e] / tau_mean > T_crit ≈ √2.  This is equivalent
#       to the geometric criterion in the idealised ATN but diverges from it
#       once tensions are heterogeneous.
#
# After each flip the two junction positions (circumcenters of the pair of
# triangles sharing the old edge) are rotated 90° about their midpoint.
# This gives the solver a good warm-start: the new interface direction is
# perpendicular to the old one, exactly as expected for a T1.
#
# Architecture:
#   find_t1_candidates  — identify edges that should flip this step
#   execute_t1_flip     — perform a single edge flip, return updated data structures
#   apply_all_t1s       — apply all qualifying flips in one pass; returns updated
#                         (edges, triangles, tensions, junctions) ready to pass to rebuild_atn.

import numpy as np

# ---------------------------------------------------------------------------
# Trigger defaults
# ---------------------------------------------------------------------------

L_MIN_DEFAULT   = 0.15          # primal junction distance threshold (Claussen-style)
T_CRIT_DEFAULT  = np.sqrt(2.0)  # tension-ratio threshold ≈ 1.414 (Brauns et al.)


# ---------------------------------------------------------------------------
# Boundary detection
# ---------------------------------------------------------------------------

def find_boundary_nodes(edge_to_triangles):
    """
    Return the set of node IDs that lie on the tissue boundary.

    A boundary edge is one shared by exactly one triangle.  Any node that
    appears in at least one boundary edge is a boundary node.  T1 transitions
    involving boundary nodes are suppressed: flipping such an edge would
    detach a cell from the tissue periphery.
    """
    boundary_nodes = set()
    for (u, v), tris in edge_to_triangles.items():
        if len(tris) == 1:          # boundary edge
            boundary_nodes.add(u)
            boundary_nodes.add(v)
    return boundary_nodes


# ---------------------------------------------------------------------------
# Candidate detection
# ---------------------------------------------------------------------------

def find_t1_candidates(edges, tensions, edge_to_triangles,
                       trigger="primal_length",
                       junctions=None, l_min=L_MIN_DEFAULT,
                       T_crit=T_CRIT_DEFAULT, tau_mean=None):
    """
    Return the indices of edges that should undergo a T1 transition.

    Parameters
    ----------
    edges : (E, 2) int array
    tensions : (E,) float array
    edge_to_triangles : dict  sorted-tuple → list of triangle ids
    trigger : str
        "primal_length" (default): fire when junction distance < l_min.
        "tension_ratio": fire when tau/tau_mean > T_crit (Brauns et al.).
    junctions : (T, 2) float array or None
        Physical junction positions (circumcenters of tension triangles).
        Required when trigger="primal_length".
    l_min : float
        Junction distance threshold for primal_length trigger.
    T_crit : float
        Relative tension threshold for tension_ratio trigger.  Default √2.
    tau_mean : float or None
        If None, computed as mean(tensions).  Used only for tension_ratio trigger.

    Returns
    -------
    candidate_indices : list of int
        Edge indices (into `edges`) sorted so the most-needing-flip comes first
        (shortest junction distance or highest tension).
    """
    boundary_nodes = find_boundary_nodes(edge_to_triangles)

    candidate_indices = []

    if trigger == "primal_length":
        if junctions is None:
            raise ValueError("junctions must be provided for primal_length trigger")
        for e_idx in range(len(edges)):
            u, v = int(edges[e_idx, 0]), int(edges[e_idx, 1])
            if u in boundary_nodes or v in boundary_nodes:
                continue
            e_key = tuple(sorted((u, v)))
            tris = edge_to_triangles.get(e_key, [])
            if len(tris) != 2:
                continue
            tid0, tid1 = tris
            primal_len = float(np.linalg.norm(junctions[tid0] - junctions[tid1]))
            if primal_len < l_min:
                candidate_indices.append((e_idx, primal_len))
        # Sort by ascending primal length (shortest = most urgent first)
        candidate_indices.sort(key=lambda x: x[1])
        candidate_indices = [x[0] for x in candidate_indices]

    elif trigger == "tension_ratio":
        if tau_mean is None:
            tau_mean = float(np.mean(tensions))
        if tau_mean < 1e-12:
            return []
        relative_tau = tensions / tau_mean
        for e_idx in range(len(edges)):
            if relative_tau[e_idx] <= T_crit:
                continue
            u, v = int(edges[e_idx, 0]), int(edges[e_idx, 1])
            if u in boundary_nodes or v in boundary_nodes:
                continue
            e_key = tuple(sorted((u, v)))
            tris = edge_to_triangles.get(e_key, [])
            if len(tris) == 2:
                candidate_indices.append(e_idx)
        # Sort by descending tension (most contracted first)
        candidate_indices.sort(key=lambda i: tensions[i], reverse=True)

    else:
        raise ValueError(f"Unknown trigger mode '{trigger}'. Use 'primal_length' or 'tension_ratio'.")

    return candidate_indices


# ---------------------------------------------------------------------------
# Single edge flip
# ---------------------------------------------------------------------------

def execute_t1_flip(edges, triangles, tensions, edge_to_triangles, edge_idx,
                    tau_new=None, junctions=None):
    """
    Execute a single T1 transition (edge flip) in the tension triangulation.

    The flipped edge connects nodes (a, b).  The two adjacent triangles each
    have a third vertex: call them p (from triangle 0) and q (from triangle 1).
    After the flip:
      - The old edge (a, b) is replaced by the new edge (p, q).
      - Triangle 0 becomes (a, p, q) and triangle 1 becomes (b, p, q).

    Junction warm-start (Claussen-style)
    ------------------------------------
    When `junctions` is provided, the two junction positions (circumcenters of
    tid0 and tid1) are rotated 90° about their midpoint after the flip.  This
    gives the solver a geometrically sensible warm-start: the new junction pair
    straddles the new (p,q) edge rather than the old (a,b) edge.

    Parameters
    ----------
    edges : (E, 2) int array
    triangles : (T, 3) int array
    tensions : (E,) float array
    edge_to_triangles : dict  sorted-tuple → list of triangle ids
    edge_idx : int
        Index of the edge to flip.
    tau_new : float or None
        Tension to assign to the new edge.  If None, uses the actual
        current p-q distance in tension space (recommended: solver starts
        already satisfied).
    junctions : (T, 2) float array or None
        Current junction positions.  If provided, the pair (tid0, tid1) is
        rotated 90° in-place as a warm-start for the post-flip solve.

    Returns
    -------
    new_edges, new_triangles, new_tensions, new_edge_to_triangles,
    new_junctions  (same as input junctions if None, or updated array)
    """
    edges     = np.array(edges,     dtype=int)
    triangles = np.array(triangles, dtype=int)
    tensions  = np.array(tensions,  dtype=float)

    a, b = int(edges[edge_idx, 0]), int(edges[edge_idx, 1])
    e_key = tuple(sorted((a, b)))
    tid0, tid1 = edge_to_triangles[e_key]

    tri0 = list(triangles[tid0])
    tri1 = list(triangles[tid1])

    # Sanity checks
    if not (a in tri0 and b in tri0):
        raise ValueError(
            f"T1 flip failed: edge ({a},{b}) claims triangle {tid0}={tri0} "
            f"as adjacent but the triangle does not contain both nodes."
        )
    if not (a in tri1 and b in tri1):
        raise ValueError(
            f"T1 flip failed: edge ({a},{b}) claims triangle {tid1}={tri1} "
            f"as adjacent but the triangle does not contain both nodes."
        )

    p = [v for v in tri0 if v != a and v != b][0]   # opposite vertex in tri0
    q = [v for v in tri1 if v != a and v != b][0]   # opposite vertex in tri1

    if p == q:
        raise ValueError(
            f"T1 flip failed: opposite vertices are identical (p=q={p})."
        )

    # Replace the edge
    new_edges = edges.copy()
    new_edges[edge_idx] = sorted((p, q))

    # Update the two triangles, preserving winding order.
    # tri0: replace b with q  →  (a, ?, p) becomes (a, q, p)  = {a, p, q}
    # tri1: replace a with p  →  (?, b, q) becomes (p, b, q)  = {b, p, q}
    new_triangles = triangles.copy()
    t0 = list(tri0)
    t1 = list(tri1)
    t0[t0.index(b)] = q
    t1[t1.index(a)] = p
    new_triangles[tid0] = t0
    new_triangles[tid1] = t1

    # Assign tension to new edge
    new_tensions = tensions.copy()
    if tau_new is not None:
        new_tensions[edge_idx] = float(tau_new)
    # (if tau_new is None, caller will set it from p-q distance in tension space)

    # Rebuild edge_to_triangles
    new_edge_to_triangles = _build_edge_to_triangles(new_triangles)

    # Junction warm-start: 90° rotation of the two junction positions
    # The old junctions straddle the (a,b) edge; after the flip they should
    # straddle the (p,q) edge, which is perpendicular to (a,b) in a T1.
    # Rotating the pair 90° about their midpoint is the same operation
    # Claussen uses (rotate_about_center with angle=π/2).
    new_junctions = None
    if junctions is not None:
        new_junctions = np.array(junctions, dtype=float)
        j0 = new_junctions[tid0].copy()
        j1 = new_junctions[tid1].copy()
        midpoint = 0.5 * (j0 + j1)
        # Rotate each junction 90° CCW about the midpoint
        def _rot90(pt, center):
            d = pt - center
            return center + np.array([-d[1], d[0]])
        new_junctions[tid0] = _rot90(j0, midpoint)
        new_junctions[tid1] = _rot90(j1, midpoint)

    return new_edges, new_triangles, new_tensions, new_edge_to_triangles, new_junctions


# ---------------------------------------------------------------------------
# Apply all T1s in one pass
# ---------------------------------------------------------------------------

def apply_all_t1s(edges, triangles, tensions, edge_to_triangles,
                  trigger="primal_length",
                  junctions=None, l_min=L_MIN_DEFAULT,
                  T_crit=T_CRIT_DEFAULT, tau_new=None,
                  tau_mean=None, verbose=False, points=None):
    """
    Find all T1 candidate edges and execute their flips sequentially.

    Candidates are identified *before* any flip is executed, then applied one
    by one.  After each flip the topology is updated so subsequent flips see a
    consistent state.

    Parameters
    ----------
    edges, triangles, tensions, edge_to_triangles : current topology/tensions
    trigger : str
        "primal_length" (default) or "tension_ratio".
    junctions : (T, 2) array or None
        Physical junction positions.  Required for primal_length trigger.
        Updated in-place after each flip (90° rotation warm-start).
    l_min : float
        Junction distance threshold for primal_length trigger.
    T_crit : float
        Tension-ratio threshold for tension_ratio trigger.
    tau_new : float or None
        If None (recommended), the new edge tension is set to the actual
        p-q distance in tension space, so the solver starts satisfied.
        Pass a fixed float to force a specific initialisation.
    points : (N, 2) array or None
        Current tension-space node positions.  Used only when tau_new is None
        to compute the p-q distance, and for the geometric validity check.

    Returns
    -------
    new_edges, new_triangles, new_tensions, new_edge_to_triangles,
    n_flips, new_points, new_junctions
    """
    # Snapshot candidates before any modification
    candidates = find_t1_candidates(
        edges, tensions, edge_to_triangles,
        trigger=trigger,
        junctions=junctions, l_min=l_min,
        T_crit=T_crit, tau_mean=tau_mean,
    )

    if not candidates:
        return edges, triangles, tensions, edge_to_triangles, 0, points, junctions

    # Work on mutable copies
    cur_edges     = np.array(edges,     dtype=int)
    cur_triangles = np.array(triangles, dtype=int)
    cur_tensions  = np.array(tensions,  dtype=float)
    cur_e2t       = dict(edge_to_triangles)
    cur_points    = None if points    is None else np.array(points,    dtype=float)
    cur_junctions = None if junctions is None else np.array(junctions, dtype=float)

    n_flips = 0
    for e_idx in candidates:
        # Re-validate: edge may have been invalidated by a prior flip
        a, b = int(cur_edges[e_idx, 0]), int(cur_edges[e_idx, 1])
        e_key = tuple(sorted((a, b)))
        tris = cur_e2t.get(e_key, [])
        if len(tris) != 2:
            if verbose:
                print(f"  T1: skipping edge {e_idx} ({a},{b}) — no longer interior")
            continue

        # Re-check trigger condition with current state
        if trigger == "primal_length":
            if cur_junctions is None:
                continue
            tid0, tid1 = tris
            primal_len = float(np.linalg.norm(cur_junctions[tid0] - cur_junctions[tid1]))
            if primal_len >= l_min:
                if verbose:
                    print(f"  T1: edge {e_idx} junction dist {primal_len:.4f} ≥ l_min={l_min:.4f} — skipping")
                continue
        else:  # tension_ratio
            tm = tau_mean if tau_mean is not None else float(np.mean(cur_tensions))
            if cur_tensions[e_idx] / tm <= T_crit:
                if verbose:
                    print(f"  T1: edge {e_idx} no longer above T_crit — skipping")
                continue

        # Identify opposite vertices for verbose output and geometry check
        tid0, tid1 = cur_e2t[e_key]
        tri0 = list(cur_triangles[tid0])
        tri1 = list(cur_triangles[tid1])
        p = [v for v in tri0 if v != a and v != b][0]
        q = [v for v in tri1 if v != a and v != b][0]

        # Geometric validity check: p and q must be on opposite sides of (a,b)
        if cur_points is not None:
            ab_vec = cur_points[b] - cur_points[a]
            ap = cur_points[p] - cur_points[a]
            aq = cur_points[q] - cur_points[a]
            cross_p = ab_vec[0]*ap[1] - ab_vec[1]*ap[0]
            cross_q = ab_vec[0]*aq[1] - ab_vec[1]*aq[0]
            if cross_p * cross_q >= 0:
                if verbose:
                    print(f"  T1 skip: edge {e_idx} ({a},{b}) — p={p} and q={q} "
                          f"are on the same side (invalid flip geometry).")
                continue

        # Determine tension for new edge
        if tau_new is not None:
            tau_this = float(tau_new)
        elif cur_points is not None:
            tau_this = float(np.linalg.norm(cur_points[q] - cur_points[p]))
            tau_this = max(tau_this, 1e-3)
        else:
            tau_this = float(np.mean(cur_tensions))

        if verbose:
            print(f"  T1 flip: edge {e_idx} ({a},{b}) → ({p},{q}), "
                  f"tau={cur_tensions[e_idx]:.3f}")
            if cur_junctions is not None:
                plen = float(np.linalg.norm(cur_junctions[tid0] - cur_junctions[tid1]))
                print(f"    Junction distance (primal) = {plen:.4f} (l_min={l_min:.4f})")
            print(f"    Junctions (atoms, 1-based): atom {tid0+1} and atom {tid1+1} will rotate 90°")

        cur_edges, cur_triangles, cur_tensions, cur_e2t, cur_junctions = execute_t1_flip(
            cur_edges, cur_triangles, cur_tensions, cur_e2t,
            e_idx, tau_new=tau_this, junctions=cur_junctions
        )
        n_flips += 1

        # If tau_new was explicitly supplied and is much shorter than the current
        # p-q distance, reposition p and q near the midpoint of the old edge.
        if cur_points is not None and tau_new is not None:
            actual_pq = float(np.linalg.norm(cur_points[q] - cur_points[p]))
            if actual_pq > 2.0 * tau_this:
                midpoint = 0.5 * (cur_points[a] + cur_points[b])
                old_vec  = cur_points[b] - cur_points[a]
                old_len  = np.linalg.norm(old_vec)
                perp = (np.array([-old_vec[1], old_vec[0]]) / old_len
                        if old_len > 1e-10 else np.array([0.0, 1.0]))
                offset = 0.5 * tau_this * perp
                cur_points[p] = midpoint + offset
                cur_points[q] = midpoint - offset

    return cur_edges, cur_triangles, cur_tensions, cur_e2t, n_flips, cur_points, cur_junctions


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _build_edge_to_triangles(triangles):
    """Rebuild edge_to_triangles dict from a triangle array."""
    e2t = {}
    for tid, tri in enumerate(triangles):
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            key = tuple(sorted((a, b)))
            e2t.setdefault(key, []).append(tid)
    return e2t
