"""Periodic weighted duals: fixed tension embedding, variable physical cell areas.

Uses an isolated snapshot of the user's PBC implementation. Weights have squared
reference-coordinate units. Physical scale multiplies junctions AND box lengths.
No circumcenter clamping, topology changes, or finite-time area dynamics.
"""
from dataclasses import dataclass
import numpy as np
import warnings
from scipy.optimize import linprog, minimize, LinearConstraint
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import atn_pbc_reference as reference


@dataclass
class PhysicalFrame:
    junctions: np.ndarray             # wrapped physical positions
    junctions_lifted: np.ndarray      # triangle-local periodic images
    polygons: list                    # unwrapped physical polygons
    areas: np.ndarray
    weights: np.ndarray              # mean-zero gauge
    scale: float
    box: np.ndarray                  # physical box, NOT tension box
    min_edge: float
    relative_area_rms: float
    iterations: int
    area_target_met: bool = True


class PeriodicDual:
    """Affine weighted-junction map and linear fixed-topology constraints."""
    def __init__(self, result):
        if result.box is None:
            raise ValueError('This solver requires a periodic rectangular box')
        self.points = np.asarray(result.cell_centers_tension_space)
        self.triangles = np.asarray(result.triangles)
        self.box = np.asarray(result.box)
        self.n = len(self.points)
        shifts = reference.minimum_image_triangle_shifts(
            self.points, self.triangles, self.box)
        verts = self.points[self.triangles] + shifts * self.box
        d = verts[:, 1:] - verts[:, :1]
        matrices = 2 * d
        if np.any(np.abs(np.linalg.det(matrices)) < 1e-10):
            raise ValueError('Degenerate tension triangle')
        # Local origin avoids cancellation under periodic translations.
        rhs = np.sum(d*d, axis=2)
        self.q0 = verts[:, 0] + np.linalg.solve(matrices, rhs[..., None])[..., 0]
        wrhs = np.zeros((len(verts), 2, self.n))
        for t, (i, j, k) in enumerate(self.triangles):
            wrhs[t, :, i] = 1
            wrhs[t, 0, j] = -1
            wrhs[t, 1, k] = -1
        self.qw = np.linalg.solve(matrices, wrhs)
        self.poly0, self.polyw = [], []
        edge0, edgew = [], []
        owners, neighbors, distances = [], [], []
        for cell in range(self.n):
            tids, local = np.where(self.triangles == cell)
            # Sort incident triangles, not moving polygon vertices: preserve topology.
            centers = verts[tids].mean(axis=1) - shifts[tids, local] * self.box
            delta = centers - self.points[cell]
            order = np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))
            tids, local = tids[order], local[order]
            p0 = self.q0[tids] - shifts[tids, local] * self.box
            pw = self.qw[tids]
            self.poly0.append(p0)
            self.polyw.append(pw)
            for a, ta in enumerate(tids):
                b = (a + 1) % len(tids)
                common = set(self.triangles[ta]) & set(self.triangles[tids[b]])
                other = list(common - {cell})
                if len(other) != 1:
                    raise ValueError('Invalid cyclic triangle connectivity')
                direction = self.points[other[0]] - self.points[cell]
                direction -= self.box * np.round(direction / self.box)
                owners.append(cell)
                neighbors.append(other[0])
                distances.append(np.linalg.norm(direction))
                tangent = np.array([-direction[1], direction[0]])
                tangent /= np.linalg.norm(tangent)
                edge0.append((p0[b] - p0[a]) @ tangent)
                edgew.append(tangent @ (pw[b] - pw[a]))
        self.edge0, self.edgew = np.array(edge0), np.array(edgew)
        self.owners = np.asarray(owners)
        self.neighbors = np.asarray(neighbors)
        self.distances = np.asarray(distances)
        sizes = np.array([len(p) for p in self.poly0])
        self.starts = np.r_[0, np.cumsum(sizes)[:-1]]
        self.next_vertex = np.concatenate([np.roll(np.arange(a, a+n), -1)
                                          for a, n in zip(self.starts, sizes)])
        self.flat0 = np.concatenate(self.poly0)
        self.flatw = np.concatenate(self.polyw)
        # w = gauge @ x enforces sum(w)=0 without a redundant unknown.
        self.gauge = np.vstack([np.eye(self.n - 1), -np.ones(self.n - 1)])

    def geometry(self, weights):
        vertices = self.flat0 + np.einsum('vcn,n->vc', self.flatw, weights)
        # Cell-local origins prevent cancellation; cyclic order is fixed.
        local = vertices - self.points[self.owners]
        nxt = local[self.next_vertex]
        cross = local[:, 0]*nxt[:, 1] - local[:, 1]*nxt[:, 0]
        areas = 0.5*np.add.reduceat(cross, self.starts)
        return list(np.split(vertices, self.starts[1:])), areas

    def area_jacobian(self, weights):
        """Exact dA_i/dw_j for fixed-topology periodic power cells.

        Moving bisector ij by dw/(2*|rj-ri|) changes area by edge length
        times displacement: a sparse weighted graph Laplacian.
        """
        lengths = self.edge0 + self.edgew @ weights
        coeff = lengths/(2*self.distances)
        return coo_matrix((np.r_[coeff, -coeff],
            (np.r_[self.owners, self.owners], np.r_[self.owners, self.neighbors])),
            shape=(self.n, self.n)).tocsr()

    def fit(self, targets=None, weights=None, regulate=True, free_scale=True,
            scale=1.0, min_edge=1e-6, maxiter=500, area_tolerance=1e-4,
            progress_callback=None, on_area_mismatch="raise"):
        if on_area_mismatch not in ("raise", "warn"):
            raise ValueError("on_area_mismatch must be raise or warn")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Physical scale must be finite and positive')
        if not np.isfinite(area_tolerance) or area_tolerance <= 0 or min_edge <= 0 or maxiter < 1:
            raise ValueError('Positive area tolerance, minimum edge, and iteration limit required')
        w0 = np.zeros(self.n) if weights is None else np.asarray(weights, dtype=float).copy()
        if w0.shape != (self.n,) or not np.isfinite(w0).all():
            raise ValueError('One finite weight per cell is required')
        w0 -= w0.mean()
        target = None
        if targets is not None:
            target = np.broadcast_to(np.asarray(targets, float), (self.n,)).copy()
            if np.any(~np.isfinite(target)) or np.any(target <= 0):
                raise ValueError('Area targets must be finite and positive')
        if regulate and target is None:
            raise ValueError('Area regulation requires fixed targets')
        # A valid weighted tiling has reference total area prod(box). Hence a
        # freely fitted scale is fixed analytically by the requested total area.
        if regulate and free_scale:
            scale = np.sqrt(target.sum() / np.prod(self.box))
        if regulate and not np.isclose(target.sum(), scale**2*np.prod(self.box), rtol=1e-8):
            raise ValueError('Targets incompatible with the fixed physical box; enable free_scale')
        iterations = 0
        weights = w0
        edge_floor = min_edge/scale
        if regulate:
            # Recover a feasible starting point if the preceding weights no longer
            # satisfy this frame's edge constraints. Never silently change topology.
            if np.min(self.edge0+self.edgew@weights) <= edge_floor:
                if np.min(self.edge0) > edge_floor:
                    weights = np.zeros(self.n)
                else:
                    # Maximize a bounded interior margin, pinning the last weight.
                    lp = linprog(np.r_[np.zeros(self.n-1), -1.],
                        A_ub=np.column_stack([-self.edgew[:, :-1], np.ones(len(self.edge0))]),
                        b_ub=self.edge0-edge_floor,
                        bounds=[(None,None)]*(self.n-1)+[(0, float(np.mean(self.distances)))],
                        method='highs')
                    if not lp.success or lp.x[-1] <= 1e-12:
                        raise RuntimeError('No strictly feasible starting dual for fixed topology')
                    weights = np.r_[lp.x[:-1], 0.]
                    weights -= weights.mean()
            # Stop on the actual geometric error, not absolute objective changes.
            solve_tolerance = min(1e-8, 0.1*area_tolerance)
            for iteration in range(maxiter+1):
                _, ref_areas = self.geometry(weights)
                residual = scale**2*ref_areas-target
                relative_rms = float(np.sqrt(np.mean((residual/target)**2)))
                if progress_callback is not None:
                    progress_callback(iteration, relative_rms)
                if relative_rms <= solve_tolerance:
                    break
                if iteration == maxiter:
                    break
                jac = scale**2*self.area_jacobian(weights)
                # The total-area equation is redundant. Pin one increment, solve
                # the sparse Laplacian, then restore the mean-zero gauge.
                step = np.r_[spsolve(jac[:-1, :-1], -residual[:-1]), 0.]
                step -= step.mean()
                if not np.isfinite(step).all():
                    raise RuntimeError('Singular area response; inspect topology/connectivity')
                lengths = self.edge0 + self.edgew@weights
                dl = self.edgew@step
                shrinking = dl < 0
                alpha = 1.0
                if np.any(shrinking):
                    alpha = min(alpha, 0.99*np.min((lengths[shrinking]-edge_floor)/(-dl[shrinking])))
                cost = 0.5*np.sum(residual**2/target)
                accepted = False
                for _ in range(40):
                    candidate = weights+alpha*step
                    _, candidate_areas = self.geometry(candidate)
                    candidate_residual = scale**2*candidate_areas-target
                    candidate_cost = 0.5*np.sum(candidate_residual**2/target)
                    if (alpha > 1e-14 and np.all(candidate_areas > 0)
                            and np.min(self.edge0+self.edgew@candidate) >= edge_floor
                            and candidate_cost <= cost*(1-1e-4*alpha)):
                        weights = candidate
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break
                iterations = iteration+1
            # Newton seeks zero area error. If blocked by an edge constraint,
            # obtain the best feasible compromise with exact objective gradients.
            _, check_areas = self.geometry(weights)
            if np.sqrt(np.mean(((scale**2*check_areas-target)/target)**2)) > solve_tolerance:
                def unpack(x):
                    w = np.r_[x, 0.]
                    return w-w.mean()
                def value_gradient(x):
                    w = unpack(x)
                    _, a = self.geometry(w)
                    residual = scale**2*a-target
                    value = 0.5*np.sum(residual**2/target)/target.sum()
                    gradient = scale**2*self.area_jacobian(w).T@(residual/target)/target.sum()
                    return value, np.asarray(gradient[:-1])
                fallback_iterations = 0
                def report_fallback(x):
                    nonlocal fallback_iterations
                    fallback_iterations += 1
                    if progress_callback is not None:
                        _, a = self.geometry(unpack(x))
                        progress_callback(iterations+fallback_iterations,
                            float(np.sqrt(np.mean(((scale**2*a-target)/target)**2))))
                opt = minimize(value_gradient, weights[:-1]-weights[-1], jac=True,
                    method='SLSQP', constraints=[LinearConstraint(self.edgew[:, :-1],
                        edge_floor-self.edge0, np.inf)], callback=report_fallback,
                    options={'maxiter':maxiter, 'ftol':1e-15})
                if not opt.success:
                    raise RuntimeError(f'Constrained area optimizer failed: {opt.message}')
                weights = unpack(opt.x)
                iterations += opt.nit
        polygons, areas = self.geometry(weights)
        lengths = scale * (self.edge0 + self.edgew @ weights)
        if lengths.min() < min_edge * 0.99 or np.any(areas <= 0):
            raise RuntimeError('Weighted dual invalid: collapsed/reversed edge or cell; topology change required')
        if not np.isclose(areas.sum(), np.prod(self.box), rtol=1e-8, atol=1e-9):
            raise RuntimeError('Periodic polygons do not tile the reference box')
        areas *= scale**2
        error = np.nan if target is None else float(np.sqrt(np.mean(((areas-target)/target)**2)))
        if regulate and error > area_tolerance:
            active = int(np.count_nonzero(lengths <= min_edge*(1+1e-3)+1e-10))
            message = (f'Constrained area fit exceeds tolerance: relative RMS={error:.8g}, '
                       f'tolerance={area_tolerance:g}, minimum edge={lengths.min():.8g}, '
                       f'active directed edge constraints={active}. '
                       'Targets may require a topology change; optimizer convergence alone '
                       'does not prove global infeasibility. Set on_area_mismatch="warn" '
                       'only to explicitly accept a valid geometry with residual area error.')
            if on_area_mismatch == 'raise':
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning)
        q = scale * (self.q0 + np.einsum('tcn,n->tc', self.qw, weights))
        return PhysicalFrame(q % (scale*self.box), q,
                             [scale*p for p in polygons], areas, weights,
                             scale, scale*self.box, float(lengths.min()), error, iterations,
                             not regulate or error <= area_tolerance)


def construct_trajectory(tension_frames, targets=None, regulate=True,
                         free_scale=True, initial_scale=1.0, show_progress=False,
                         progress_desc="Physical cell fitting", **fit_options):
    """Replay identical prescribed tension frames through the new physical map."""
    first = PeriodicDual(tension_frames[0]).fit(regulate=False, scale=initial_scale)
    if targets is None:
        targets = first.areas.copy()
    physical = []
    weights = np.zeros(len(first.areas))
    iterator = enumerate(tension_frames)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, total=len(tension_frames), desc=progress_desc, unit='frame')
    try:
        for step, frame in iterator:
            def report(iteration, error):
                if show_progress:
                    iterator.set_postfix(frame=step, iteration=iteration,
                                         relative_RMS=f'{error:.2e}', refresh=True)
            try:
                fit = PeriodicDual(frame).fit(targets=targets, weights=weights,
                    regulate=regulate, free_scale=free_scale, scale=initial_scale,
                    progress_callback=report, **fit_options)
            except (ValueError, RuntimeError) as exc:
                failure = RuntimeError(f'Physical frame {step}: {exc}')
                failure.partial_frames = physical
                failure.failed_frame = step
                raise failure from exc
            physical.append(fit)
            weights = fit.weights
    finally:
        if show_progress:
            iterator.close()
    return physical


def junction_velocities(frames, dt):
    """Unwrap in fractional coordinates, then restore each physical box.

    Includes affine motion if box sizes change. Requires frame-to-frame motion
    smaller than half a box in fractional coordinates.
    """
    fractions = np.array([f.junctions/f.box for f in frames])
    delta = np.diff(fractions, axis=0)
    delta -= np.round(delta)
    lifted = np.concatenate([fractions[:1], fractions[:1] + np.cumsum(delta, axis=0)])
    positions = lifted * np.array([f.box for f in frames])[:, None, :]
    return np.diff(positions, axis=0) / dt


def vector_acf(velocities, max_lag):
    """Uncentered mean dot-product VACF; no imposed COM subtraction."""
    return np.array([np.mean(np.sum(velocities[:len(velocities)-lag]
                     * velocities[lag:], axis=-1)) for lag in range(max_lag+1)])


def area_rate_crosscorrelation(frames, dt, max_lag):
    """<delta A_i(t) dA_i/dt(t+lag)> pooled over cells and time.

    delta A is centered per cell; area rates use interval midpoints.
    """
    areas = np.array([f.areas for f in frames])
    mid = 0.5*(areas[1:]+areas[:-1])
    mid -= mid.mean(axis=0)
    rate = np.diff(areas, axis=0)/dt
    return np.array([np.mean(mid[:len(mid)-lag]*rate[lag:])
                     for lag in range(max_lag+1)])


def junction_speed_area_covariance(frames, triangles, dt, max_lag):
    """Connected covariance <speed(t) adjacent_area(t+lag)>.

    Central velocities, instantaneous COM motion removed, temporal centering per
    junction. Unnormalized so nearly constant regulated areas are not amplified.
    Positive lag means area follows speed; matches the existing analysis pairing.
    """
    forward = junction_velocities(frames, dt)
    velocity = 0.5 * (forward[:-1] + forward[1:])
    velocity -= velocity.mean(axis=1, keepdims=True)
    speed = np.linalg.norm(velocity, axis=-1)
    areas = np.array([f.areas for f in frames])[1:-1, triangles].mean(axis=2)
    speed -= speed.mean(axis=0)
    areas -= areas.mean(axis=0)
    lags = np.arange(-max_lag, max_lag+1)
    covariance = []
    for lag in lags:
        if lag < 0:
            covariance.append(np.mean(speed[-lag:] * areas[:lag]))
        elif lag > 0:
            covariance.append(np.mean(speed[:-lag] * areas[lag:]))
        else:
            covariance.append(np.mean(speed * areas))
    return lags*dt, np.array(covariance)


def as_analysis_frames(tension_frames, physical_frames):
    """Legacy analysis views; physical and tension boxes are explicitly distinct.

    Use tension_frames for tension-coordinate analyses, not the physical box in
    these views. No original frame is mutated.
    """
    from types import SimpleNamespace
    if len(tension_frames) != len(physical_frames):
        raise ValueError('Tension and physical frame counts differ')
    return [SimpleNamespace(
        tricellular_junctions=p.junctions,
        cell_polygons={i: poly for i, poly in enumerate(p.polygons)},
        box=p.box, periodic=True, triangles=t.triangles, edges=t.edges,
        tensions=t.tensions, edge_to_triangles=t.edge_to_triangles,
        cell_centers_tension_space=t.cell_centers_tension_space,
        tension_box=t.box,
    ) for t, p in zip(tension_frames, physical_frames)]


def construct_clamped_trajectory(tension_frames, initial_scale=1.0, show_progress=False):
    """Legacy circumcenter-to-centroid blending for a fixed-topology preview.

    No area fitting or T1s. Reuses the original clamp exactly. This is an
    approximate physical construction, not an isogonal/force-balance guarantee.
    Minimum edge is the unsigned rendered interface length, not a validity margin.
    """
    if not np.isfinite(initial_scale) or initial_scale <= 0:
        raise ValueError('Physical scale must be finite and positive')
    result = []
    iterator = enumerate(tension_frames)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, total=len(tension_frames),
                        desc='Legacy clamped physical geometry', unit='frame')
    try:
        for index, frame in iterator:
            points = np.asarray(frame.cell_centers_tension_space)
            triangles = np.asarray(frame.triangles)
            box = np.asarray(frame.box, dtype=float)
            shifts = reference.minimum_image_triangle_shifts(points, triangles, box)
            _, lifted, count = reference.build_dual_junctions(
                points, triangles, box=box, triangle_shifts=shifts,
                return_unwrapped=True, return_n_clamped=True)
            polygons = []
            for cell in range(len(points)):
                tids, local = np.where(triangles == cell)
                vertices = lifted[tids] - shifts[tids, local]*box
                delta = vertices-points[cell]
                order = np.argsort(np.arctan2(delta[:,1], delta[:,0]))
                polygons.append(initial_scale*vertices[order])
            areas = []
            for polygon in polygons:
                p = polygon-polygon.mean(axis=0)
                areas.append(0.5*abs(np.sum(p[:,0]*np.roll(p[:,1],-1)
                                           -p[:,1]*np.roll(p[:,0],-1))))
            physical_box = initial_scale*box
            q = initial_scale*lifted
            pairs = np.asarray([v for v in frame.edge_to_triangles.values() if len(v)==2])
            d = q[pairs[:,1]]-q[pairs[:,0]]
            d -= physical_box*np.round(d/physical_box)
            if not np.isfinite(q).all() or not np.isfinite(areas).all():
                raise RuntimeError(f'Nonfinite clamped geometry at frame {index}')
            physical = PhysicalFrame(q % physical_box, q, polygons, np.asarray(areas),
                np.zeros(len(points)), initial_scale, physical_box,
                float(np.linalg.norm(d,axis=1).min()), np.nan, 0)
            physical.n_clamped = count
            physical.geometry_mode = 'legacy_clamped'
            result.append(physical)
            if show_progress:
                iterator.set_postfix(clamped=f'{count}/{len(triangles)}', refresh=False)
    finally:
        if show_progress:
            iterator.close()
    return result
