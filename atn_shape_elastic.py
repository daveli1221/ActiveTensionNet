"""Paper-style shape elasticity in the exact, periodic isogonal subspace.

Claussen et al., PNAS 121 e2321928121 (2024), Eqs. 3-4:
https://arxiv.org/html/2311.16384v3
This adapts the objective, not the full published simulation: the rectangular
box/scale and topology stay fixed, and tension dynamics are supplied externally.
Unlike their vertex angle penalty, weighted duals impose edge directions exactly.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize
from atn_isogonal import PeriodicDual, PhysicalFrame


@dataclass
class ShapeFrame(PhysicalFrame):
    shape_energy: float = np.nan  # mean cell energy, in physical length squared
    shape_relative_rms: float = np.nan
    shape_tensors: object = None


def isotropic_reference(area):
    """S0 = 3*l0*I, with area = 3*sqrt(3)*l0**2/2 for a hexagon."""
    area = np.asarray(area, dtype=float)
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError('Reference area must be finite and positive')
    return (3*np.sqrt(2*area/(3*np.sqrt(3))))[..., None, None]*np.eye(2)


def shape_tensor_map(dual, scale=1.):
    """Return S(w)=S_base+S_map@w for positive, fixed-direction edges.

    Because e=L*u with fixed unit tangent u, e outer e / |e|=L*u outer u.
    Consequently the shape energy is a convex quadratic in cell weights.
    """
    direction = dual.points[dual.neighbors] - dual.points[dual.owners]
    direction -= dual.box*np.round(direction/dual.box)
    tangent = np.column_stack([-direction[:, 1], direction[:, 0]])/dual.distances[:, None]
    outer = np.einsum('ei,ej->eij', tangent, tangent)
    base = scale*np.add.reduceat(dual.edge0[:, None, None]*outer, dual.starts)
    mapping = scale*np.add.reduceat(
        outer[:, :, :, None]*dual.edgew[:, None, None, :], dual.starts)
    return base, mapping


def fit_shape(dual, reference_shape, *, weights=None, scale=1.,
              mod_bulk=1., mod_shear=1., min_edge=1e-5, maxiter=1000,
              optimizer_tolerance=1e-12, stop_on_collapse=True):
    """Minimize mean lambda*tr(S-S0)^2 + mu*||S-S0||_F^2.

    No per-cell area target is imposed. S0 need not be attainable. Convergence
    concerns the constrained energy minimum, not a zero shape residual.
    Stops at the positive edge floor by default (T1s are not implemented).
    """
    if not np.isfinite([scale, mod_bulk, mod_shear, min_edge, optimizer_tolerance]).all():
        raise ValueError('Shape parameters must be finite')
    if scale <= 0 or min_edge <= 0 or mod_bulk < 0 or mod_shear <= 0:
        raise ValueError('Require scale, min_edge, shear > 0 and bulk >= 0')
    if optimizer_tolerance <= 0 or maxiter < 1:
        raise ValueError('Positive optimizer tolerance and iteration limit required')
    target = np.broadcast_to(np.asarray(reference_shape, float), (dual.n, 2, 2)).copy()
    if (not np.isfinite(target).all() or not np.allclose(target, target.swapaxes(1, 2))
            or np.any(np.linalg.eigvalsh(target) <= 0)):
        raise ValueError('Reference tensors must be finite, symmetric, positive definite')
    w0 = np.zeros(dual.n) if weights is None else np.asarray(weights, float)
    if w0.shape != (dual.n,) or not np.isfinite(w0).all():
        raise ValueError('One finite weight per cell is required')
    base, mapping = shape_tensor_map(dual, scale)
    # Pin last weight and normalize variables/energy for scale-independent accuracy.
    weight_unit = np.mean(dual.distances)**2
    tensor_unit = np.sqrt(np.mean(np.sum(target**2, axis=(1, 2))))
    m = mapping[..., :-1]*weight_unit
    delta = base-target
    matrix = np.concatenate([
        np.sqrt(mod_shear)*m.reshape(-1, dual.n-1),
        np.sqrt(mod_bulk)*np.trace(m, axis1=1, axis2=2)])
    offset = np.concatenate([
        np.sqrt(mod_shear)*delta.ravel(),
        np.sqrt(mod_bulk)*np.trace(delta, axis1=1, axis2=2)])
    norm = tensor_unit*np.sqrt(dual.n)
    matrix, offset = matrix/norm, offset/norm
    constraint_matrix = dual.edgew[:, :-1]*weight_unit
    lower = min_edge/scale-dual.edge0
    x = np.linalg.lstsq(matrix, -offset, rcond=None)[0]
    iterations = 1
    if np.any(constraint_matrix@x < lower):
        x0 = (w0[:-1]-w0[-1])/weight_unit
        if np.any(constraint_matrix@x0 < lower):
            feasible = linprog(np.zeros(dual.n-1), A_ub=-constraint_matrix,
                b_ub=-lower, bounds=[(None, None)]*(dual.n-1), method='highs')
            if not feasible.success:
                raise RuntimeError('No feasible positive-edge shape at fixed topology')
            x0 = feasible.x
        def objective(x):
            residual = matrix@x+offset
            return float(residual@residual), 2*matrix.T@residual
        opt = minimize(objective, x0, jac=True, method='SLSQP',
            constraints=[LinearConstraint(constraint_matrix, lower, np.inf)],
            options={'ftol': optimizer_tolerance, 'maxiter': maxiter})
        if not opt.success:
            raise RuntimeError(f'Shape optimizer failed: {opt.message}')
        x, iterations = opt.x, opt.nit
    w = np.r_[x*weight_unit, 0.]
    w -= w.mean()
    lengths = scale*(dual.edge0+dual.edgew@w)
    if lengths.min() < min_edge*.99:
        raise RuntimeError('Shape solution violates the positive-edge constraint')
    if stop_on_collapse and lengths.min() <= min_edge*1.001+1e-10:
        raise RuntimeError('Shape optimum reaches the edge floor; T1 topology change required')
    polygons, areas = dual.geometry(w)
    if np.any(areas <= 0) or not np.isclose(areas.sum(), np.prod(dual.box), rtol=1e-8):
        raise RuntimeError('Shape polygons do not form a positive-area periodic tiling')
    tensors = base+np.einsum('cijn,n->cij', mapping, w)
    delta = tensors-target
    energy = np.mean(mod_shear*np.sum(delta**2, axis=(1, 2))
                     + mod_bulk*np.trace(delta, axis1=1, axis2=2)**2)
    q = scale*(dual.q0+np.einsum('tcn,n->tc', dual.qw, w))
    # No area target: relative_area_rms is intentionally undefined in shape mode.
    return ShapeFrame(q % (scale*dual.box), q, [scale*p for p in polygons],
        areas*scale**2, w, scale, scale*dual.box, float(lengths.min()), np.nan,
        iterations, True, float(energy),
        float(np.sqrt(np.mean(np.sum(delta**2, axis=(1, 2))))/tensor_unit), tensors)


def construct_shape_trajectory(tension_frames, *, reference_shape=None,
        reference_area=None, initial_scale=1., show_progress=False, **fit_options):
    """Fit a fixed S0 through a prescribed history, retaining valid prefix on failure.

    Default S0 is isotropic, using the initial box area per cell. Physical scale
    stays at initial_scale; reference_area sets preferred size, not a constraint.
    """
    if len(tension_frames) == 0:
        raise ValueError('At least one tension frame is required')
    first = PeriodicDual(tension_frames[0])
    if reference_shape is not None and reference_area is not None:
        raise ValueError('Specify reference_shape or reference_area, not both')
    if reference_shape is None:
        if reference_area is None:
            reference_area = np.prod(first.box)*initial_scale**2/first.n
        reference_shape = isotropic_reference(reference_area)
    frames, weights = [], None
    iterator = enumerate(tension_frames)
    if show_progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, total=len(tension_frames), desc='Isogonal shape elasticity')
    try:
        for step, frame in iterator:
            try:
                dual = PeriodicDual(frame)
                if dual.n != first.n or not np.allclose(dual.box, first.box):
                    raise ValueError('Shape trajectory requires fixed cell count and box')
                if not np.array_equal(dual.triangles, first.triangles):
                    raise ValueError('Shape trajectory requires fixed topology')
                result = fit_shape(dual, reference_shape, weights=weights,
                    scale=initial_scale, **fit_options)
            except (ValueError, RuntimeError) as exc:
                failure = RuntimeError(f'Physical frame {step}: {exc}')
                failure.partial_frames, failure.failed_frame = frames, step
                raise failure from exc
            frames.append(result)
            weights = result.weights
            if show_progress:
                iterator.set_postfix(energy=f'{result.shape_energy:.3g}',
                                     min_edge=f'{result.min_edge:.3g}', refresh=False)
    finally:
        if show_progress:
            iterator.close()
    return frames
