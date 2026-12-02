"""Junction motion relative to its selected adjoining cell's centroid.

Target = adjoining cell with largest positive radial approach velocity.
Relative speed = |v_junction - v_centroid|; approach speed is its inward projection.
Targets are selected at each origin t. Each lag pairs with the SAME cell, never
with the target selected at t+lag. Pair tracks split at gaps or lost adjacency.
Experimental adjacency is inferred from local masks and must be inspected.
"""
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


def _contiguous(table, min_length=1):
    # frame, identity, remaining values
    a = np.asarray(table, float)
    if a.size == 0:
        return
    a = a[np.lexsort((a[:, 0], a[:, 1]))]
    for group in np.split(a, np.flatnonzero(np.diff(a[:, 1]))+1):
        for seg in np.split(group, np.flatnonzero(np.diff(group[:, 0]) != 1)+1):
            if len(seg) >= min_length:
                yield seg


def _velocities(table, dt, box=None):
    """Input frame,id,x,y,[area]; output central rows with vx,vy appended."""
    if dt <= 0:
        raise ValueError('dt must be positive.')
    output = []
    for seg in _contiguous(table, 3):
        steps = np.diff(seg[:, 2:4], axis=0)
        if box is not None:
            steps -= box*np.round(steps/box)
        v = (steps[:-1]+steps[1:])/(2*dt)
        output.append(np.column_stack([seg[1:-1], v]))
    return np.concatenate(output) if output else np.empty((0, np.asarray(table).shape[1]+2))


def _polygon(poly, box):
    poly = np.asarray(poly, float)
    if len(poly) < 3 or not np.isfinite(poly).all():
        return None
    sides = np.roll(poly, -1, axis=0)-poly
    if box is not None:
        sides -= box*np.round(sides/box)
    if not np.allclose(sides.sum(axis=0), 0, atol=1e-8):
        return None
    p = np.vstack([np.zeros(2), np.cumsum(sides[:-1], axis=0)])
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    s = cross.sum()
    if abs(s) <= 2e-12:
        return None
    c = poly[0]+((p+q)*cross[:, None]).sum(axis=0)/(3*s)
    if box is not None:
        c %= box
    return c, abs(s)/2


def _candidate_values(junction, cells, box=None, min_approach=0.):
    """junction: x,y,vx,vy; cells: id,x,y,area,vx,vy."""
    cells = np.asarray(cells, float)
    if len(cells) < 3:
        return None
    direction = cells[:, 1:3]-junction[:2]
    if box is not None:
        direction -= box*np.round(direction/box)
    distance = np.linalg.norm(direction, axis=1)
    if np.any(distance <= 1e-12):
        return None
    relative = junction[2:4]-cells[:, 4:6]
    approach = np.sum(relative*direction/distance[:, None], axis=1)
    speed = np.linalg.norm(relative, axis=1)
    winner = int(np.argmax(approach))
    selected = np.zeros(len(cells), bool)
    # Ambiguous ties do not pick a cell arbitrarily.
    if approach[winner] > min_approach and np.sum(np.isclose(
            approach, approach[winner], rtol=1e-8, atol=1e-12)) == 1:
        selected[winner] = True
    return speed, approach, selected


def _finish(rows, dt, min_length, label):
    """Rows: frame,junction_id,cell_id,relative_speed,approach_speed,area,selected."""
    rows = np.asarray(rows, float).reshape(-1, 7)
    sequences = []
    if len(rows):
        rows = rows[np.lexsort((rows[:, 0], rows[:, 2], rows[:, 1]))]
        changes = np.any(np.diff(rows[:, 1:3], axis=0) != 0, axis=1)
        for pair in np.split(rows, np.flatnonzero(changes)+1):
            for seg in np.split(pair, np.flatnonzero(np.diff(pair[:, 0]) != 1)+1):
                if len(seg) >= min_length and np.any(seg[:, 6]):
                    sequences.append(seg)
    selected = sum(int(s[:, 6].sum()) for s in sequences)
    if not selected:
        raise ValueError('No eligible approaching junction–cell pairs. '
                         'Check matching, track lengths and min_approach.')
    print(f'{label}: {len(sequences):,} continuous junction–cell segments; '
          f'{selected:,} selected time origins. Minimum segment: {min_length} samples.')
    return {'sequences': sequences, 'dt': dt, 'label': label}


def simulation_target_cells(frames, dt, min_length=20, min_approach=0.):
    """Use physical polygons, junction positions and triangle cell connectivity."""
    if len(frames) < 3 or min_length < 2:
        raise ValueError('Need >=3 frames and min_length >=2.')
    box = np.asarray(frames[0].box, float) if frames[0].periodic else None
    triangles = np.asarray(frames[0].triangles)
    cell_rows, junction_rows = [], []
    for t, f in enumerate(frames):
        if not np.array_equal(f.triangles, triangles):
            raise ValueError('Simulation junction connectivity changed.')
        if box is not None and not np.allclose(f.box, box):
            raise ValueError('Fixed box required.')
        boundary = set() if f.periodic else {
            c for edge, tids in f.edge_to_triangles.items() if len(tids)==1 for c in edge}
        for cid, poly in f.cell_polygons.items():
            if cid in boundary:
                continue
            result = _polygon(poly, box)
            if result is not None:
                c, a = result
                cell_rows.append((t, cid, *c, a))
        junction_rows.extend((t, j, *p) for j, p in enumerate(f.tricellular_junctions)
                             if np.isfinite(p).all())
    if not cell_rows or not junction_rows:
        raise ValueError('No valid geometry.')
    cv = _velocities(np.asarray(cell_rows), dt, box)
    jv = _velocities(np.asarray(junction_rows), dt, box)
    lookup = {(int(r[0]), int(r[1])): r[1:] for r in cv}
    rows = []
    for r in jv:
        t, jid = int(r[0]), int(r[1])
        ids = triangles[jid]
        if any((t, int(cid)) not in lookup for cid in ids):
            continue
        cells = np.array([lookup[t, int(cid)] for cid in ids])
        values = _candidate_values(r[2:], cells, box, min_approach)
        if values is None:
            continue
        speed, approach, selected = values
        rows.extend((t, jid, c[0], s, u, c[3], chosen)
                    for c, s, u, chosen in zip(cells, speed, approach, selected))
    return _finish(rows, dt, min_length, 'Simulation')


def experimental_target_cells(analysis_spots, masks, cell_maps, dt=10., pixel_size=1.,
                              radius_px=5, min_length=20, min_approach=0.,
                              preview_frame=None):
    """Allow >=3 adjacent mask labels (including multicellular junctions).

    All labels in the search disk must have >=2 pixels and a valid tracked cell
    centroid velocity. Ambiguous/missing candidates reject that junction/frame.
    Inspect the membership preview; local-mask matching is an estimate.
    """
    if pixel_size <= 0 or radius_px < 1 or min_length < 2:
        raise ValueError('Check calibration, radius and min_length.')
    T, H, W = masks.shape
    if len(cell_maps) != T:
        raise ValueError('Need one cell mapping per frame.')
    yy, xx = np.indices((H, W), dtype=float)
    cell_rows = []
    for t, mapping in enumerate(cell_maps):
        labels = np.asarray(masks[t], np.int64).ravel()
        n = np.bincount(labels)
        sx = np.bincount(labels, weights=xx.ravel())
        sy = np.bincount(labels, weights=yy.ravel())
        for lab, cid in mapping.items():
            if lab > 0 and lab < len(n) and n[lab] > 0:
                cell_rows.append((t, cid, sx[lab]/n[lab]*pixel_size,
                                  sy[lab]/n[lab]*pixel_size, n[lab]*pixel_size**2))
    if not cell_rows:
        raise ValueError('No tracked cells.')
    cv = _velocities(np.asarray(cell_rows), dt)
    spots = np.asarray(analysis_spots, float).copy()
    spots[:, 2:4] *= pixel_size
    jv = _velocities(spots, dt)
    lookup = {(int(r[0]), int(r[1])): r[1:] for r in cv}
    rows, preview, multiplicity = [], [], defaultdict(int)
    radius = int(radius_px)
    preview_frame = T//2 if preview_frame is None else int(preview_frame)
    for r in jv:
        t, jid = int(r[0]), int(r[1])
        x, y = r[2:4]/pixel_size
        xi, yi = int(round(x)), int(round(y))
        if xi-radius < 0 or yi-radius < 0 or xi+radius >= W or yi+radius >= H:
            continue
        crop = masks[t, yi-radius:yi+radius+1, xi-radius:xi+radius+1]
        gy, gx = np.mgrid[yi-radius:yi+radius+1, xi-radius:xi+radius+1]
        labs, n = np.unique(crop[(gx-x)**2+(gy-y)**2 <= radius**2], return_counts=True)
        keep = labs > 0
        labs, n = labs[keep], n[keep]
        if len(labs) < 3 or np.any(n < 2):
            continue
        if any(int(lab) not in cell_maps[t] for lab in labs):
            continue
        ids = [cell_maps[t][int(lab)] for lab in labs]
        if any((t, cid) not in lookup for cid in ids):
            continue
        cells = np.array([lookup[t, cid] for cid in ids])
        values = _candidate_values(r[2:], cells, min_approach=min_approach)
        if values is None:
            continue
        speed, approach, selected = values
        multiplicity[len(labs)] += 1
        rows.extend((t, jid, c[0], s, u, c[3], chosen)
                    for c, s, u, chosen in zip(cells, speed, approach, selected))
        if t == preview_frame and selected.any():
            chosen = int(np.flatnonzero(selected)[0])
            preview.append((x, y, labs.copy(), chosen,
                            cells[chosen, 1:3]/pixel_size))
    print('Matched junction/frame counts by number of candidate cells:', dict(sorted(multiplicity.items())))
    result = _finish(rows, dt, min_length, 'Experiment')
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, idx in zip(axes.ravel(), np.linspace(0, len(preview)-1, min(6, len(preview)), dtype=int)):
        x, y, labs, chosen, center = preview[idx]
        pad = max(20, 3*radius)
        x0, x1 = max(0, int(x)-pad), min(W, int(x)+pad+1)
        y0, y1 = max(0, int(y)-pad), min(H, int(y)+pad+1)
        crop = masks[preview_frame, y0:y1, x0:x1]
        display = np.zeros(crop.shape, int)
        for lab in labs:
            display[crop == lab] = 1
        display[crop == labs[chosen]] = 2
        ax.imshow(display, cmap='viridis', vmin=0, vmax=2,
                  extent=(x0-.5, x1-.5, y1-.5, y0-.5), interpolation='nearest')
        for lab in labs:
            ax.contour(np.arange(x0, x1), np.arange(y0, y1),
                       (crop == lab).astype(float), levels=[.5],
                       colors='white', linewidths=.4, alpha=.7)
        ax.plot(x, y, 'r+')
        ax.plot(*center, 'wo', ms=4)
        ax.plot([x, center[0]], [y, center[1]], 'w--', lw=.8)
        ax.add_patch(plt.Circle((x,y), radius, color='red', fill=False))
        ax.set_xlim(x0-.5, x1-.5); ax.set_ylim(y1-.5,y0-.5)
        ax.set_title(f'{len(labs)} candidates; selected cell in yellow')
    fig.suptitle(f'Target matching at frame {preview_frame}; white dot = selected centroid')
    plt.show()
    result['preview_figure'] = fig
    return result


def plot_target_cell_correlation(data, max_lag=30, metric='relative_speed',
                                 time_unit='min', length_unit='px',
                                 subtract_pair_means=True):
    """Selected-origin Pearson correlation; target held fixed across each lag.

    Pair temporal means are computed on the complete eligible pair segment,
    including times when it was not selected. At each lag Pearson centering and
    normalization use only the supported selected-origin pairs. This conditional
    statistic differs from the earlier unconditional pooled covariance curve.
    """
    if metric not in ('relative_speed', 'approach_speed'):
        raise ValueError("metric must be 'relative_speed' or 'approach_speed'.")
    column = 3 if metric == 'relative_speed' else 4
    sequences = data['sequences']
    limit = min(int(max_lag), max(map(len,sequences))-1)
    if limit < 0:
        raise ValueError('max_lag must be nonnegative.')
    lags = np.arange(-limit, limit+1)
    # count, sum x, sum y, sum x², sum y², sum xy
    totals = np.zeros((len(lags),6))
    raw = []
    for seq in sequences:
        x, y = seq[:, column].copy(), seq[:, 5].copy()
        chosen = seq[:, 6].astype(bool)
        raw.append(np.column_stack([x[chosen], y[chosen]]))
        if subtract_pair_means:
            x -= x.mean(); y -= y.mean()
        for i, k in enumerate(lags):
            if abs(k) >= len(seq):
                continue
            if k >= 0:
                sel = chosen[:len(seq)-k]
                a, b = x[:len(seq)-k][sel], y[k:][sel]
            else:
                sel = chosen[-k:]
                a, b = x[-k:][sel], y[:len(seq)+k][sel]
            totals[i] += [len(a), a.sum(), b.sum(), a@a, b@b, a@b]
    counts = totals[:,0].astype(int)
    corr = np.full(len(lags), np.nan)
    for i, (n,sx,sy,sxx,syy,sxy) in enumerate(totals):
        if n < 3:
            continue
        vx, vy = sxx-sx*sx/n, syy-sy*sy/n
        if vx > 0 and vy > 0:
            corr[i] = np.clip((sxy-sx*sy/n)/np.sqrt(vx*vy), -1, 1)
    raw = np.concatenate(raw)
    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    ax.plot(lags*data['dt'], corr, color='#ae017e')
    ax.axhline(0, color='gray', ls='--', lw=.8)
    ax.axvline(0, color='gray', ls=':', lw=.8)
    ax.set(xlabel=f'Lag [{time_unit}]', ylabel='Conditional Pearson correlation',
           title='Speed(t) vs same cell area(t + lag)')
    fig.suptitle(f"{data['label']}: approaching junction and selected cell")
    plt.show()
    return {'lag':lags*data['dt'],'correlation':corr,'counts':counts,'figure':fig,
            'metric':metric,'subtract_pair_means':subtract_pair_means}
