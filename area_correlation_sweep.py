"""Area-correlation sweep; paired seeds, matched analysis, resumable group outputs."""
# Additional projected-velocity correlations; existing analysis is unchanged.
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from junction_target_cell_analysis import _velocities, _polygon


def pc_displacement(a, b, box=None):
    d = np.asarray(b, float) - np.asarray(a, float)
    return d if box is None else d - box * np.round(d / box)


def pc_append(rows, t, junction, target, velocity, direction, observable):
    length = np.linalg.norm(direction)
    if length > 1e-12 and np.isfinite([*velocity, *direction, observable]).all():
        rows.append((t, junction, target, np.dot(velocity, direction / length), observable))


def pc_correlate(rows, dt, max_lag, min_length=20, title='', time_unit='min',
                 relative_std_floor=1e-10, plot=True):
    """Rows: frame, junction ID, target ID, signed projection, area/length.

    All origins are used, including negative projections. Split each pair at
    missing frames/lost adjacency. Subtract each contiguous segment's temporal
    means, then compute pooled Pearson correlation on supported pairs at each
    lag. Positive lag pairs projection(t) with observable(t+lag).
    Weight is one per pair/time observation, not one per junction or segment.
    """
    if dt <= 0 or min_length < 3 or max_lag < 0:
        raise ValueError('Require positive dt, min_length >= 3, max_lag >= 0.')
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[1:3])].append(row)
    segments, skipped = [], 0
    for group in grouped.values():
        a = np.asarray(sorted(group, key=lambda r: r[0]), float)
        if np.any(np.diff(a[:, 0]) == 0):
            raise ValueError('Duplicate pair/frame observation.')
        for segment in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 1) + 1):
            if len(segment) < min_length:
                continue
            xy = segment[:, 3:5].copy()
            # Suppress numerically constant area/length (e.g. exact area fitting).
            if np.std(xy[:, 1]) <= relative_std_floor * max(np.max(abs(xy[:, 1])), 1e-300):
                skipped += 1
                continue
            xy -= xy.mean(axis=0)
            segments.append(xy)
    if not segments:
        print(f'{title}: no eligible varying segments (constant segments skipped: {skipped}).')
        return {'lag': np.array([]), 'correlation': np.array([]), 'counts': np.array([], int),
                'segments': 0, 'constant_segments_skipped': skipped}
    limit = min(int(max_lag), max(map(len, segments)) - 1)
    lags = np.arange(-limit, limit + 1)
    counts, correlations = [], []
    for lag in lags:
        parts = []
        for xy in segments:
            n = len(xy)
            if abs(lag) >= n:
                continue
            x = xy[:n-lag, 0] if lag >= 0 else xy[-lag:, 0]
            y = xy[lag:, 1] if lag >= 0 else xy[:n+lag, 1]
            parts.append(np.column_stack((x, y)))
        paired = np.concatenate(parts)
        counts.append(len(paired))
        paired -= paired.mean(axis=0)
        norms = np.linalg.norm(paired, axis=0)
        correlations.append(np.clip(paired[:, 0] @ paired[:, 1] / np.prod(norms), -1, 1)
                            if len(paired) >= 3 and np.all(norms > 0) else np.nan)
    fig = None
    if plot:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        ax.plot(lags * dt, correlations, color='#ae017e')
        ax.axhline(0, color='gray', ls='--', lw=.8)
        ax.axvline(0, color='gray', ls=':', lw=.8)
        ax.set(title=title, ylabel='Pearson correlation', xlabel=f'Lag [{time_unit}]')
        finite = np.asarray(correlations)[np.isfinite(correlations)]
        if finite.size:
            low, high = float(finite.min()), float(finite.max())
            padding = max(0.08 * (high - low), 0.02 * max(abs(low), abs(high)), 1e-6)
            ax.set_ylim(low - padding, high + padding)
        plt.show()
    print(f'{title}: {len(segments)} segments; {skipped} numerically constant segments skipped.')
    return {'lag': lags * dt, 'correlation': np.asarray(correlations),
            'counts': np.asarray(counts), 'segments': len(segments),
            'constant_segments_skipped': skipped, 'figure': fig}

# Sweep Stage 1 dynamics and the Stage 2 bulk/shear ratio against cell-area correlation.
import argparse
import csv
import hashlib
import json
from pathlib import Path
import atn_pbc_reference as atn
from atn_shape_elastic import construct_shape_trajectory
from atn_isogonal import as_analysis_frames

DEFAULT_CONFIG = {
    'tau_relax': [20.0, 40.0, 70.0],
    'restore_time': [100.0, 200.0, 300.0],
    'bulk_shear_ratio': [0.25, 1.0, 4.0],
    'seeds': [3],  # Screening only; validate finalists with additional independent seeds.
    'relative_tension_std': 0.15,
    'mean_tension': 5.0, 'nx': 8, 'ny': 8,
    'initial_seed': 1, 'initial_disorder': 0.02,
    'dt': 0.05, 'store_every': 10, 'minutes_per_sim_time': 1.0,
    'sample_minutes': 10.0, 'post_burn_minutes': 2000.0,
    'minimum_burn_stored_frames': 1000, 'burn_restore_multiples': 5.0,
    'max_lag_minutes': 300.0, 'min_samples': 20,
    'experiment_minutes_per_frame': 10.0,
    'score_exclude_near_zero_minutes': 20.0,
    'minimum_physical_edge': 1e-5,
}


def sweep_area_correlation(frames, sample_minutes, max_lag_minutes, min_samples):
    """All three signed raw-velocity projections, central difference, same as experiment."""
    if len(frames) < min_samples + 2:
        raise ValueError('Too few frames for correlation.')
    box = np.asarray(frames[0].box, float)
    triangles = np.asarray(frames[0].triangles)
    positions = []
    for t, f in enumerate(frames):
        if not f.periodic or not np.allclose(f.box, box) or not np.array_equal(f.triangles, triangles):
            raise ValueError('Require fixed periodic box and fixed topology.')
        positions.extend((t, j, *p) for j, p in enumerate(f.tricellular_junctions) if np.isfinite(p).all())
    velocity = _velocities(np.asarray(positions).reshape(-1, 4), sample_minutes, box)
    by_frame = defaultdict(list)
    for r in velocity:
        by_frame[int(r[0])].append(r)
    rows = []
    areas = []
    for t, vrows in by_frame.items():
        geometry = {int(cid): _polygon(poly, box) for cid, poly in frames[t].cell_polygons.items()}
        for r in vrows:
            j = int(r[1]); ids = triangles[j]
            if len(ids) != 3 or any(geometry.get(int(cid)) is None for cid in ids):
                continue
            for cid in ids:
                center, area = geometry[int(cid)]
                pc_append(rows, t, j, int(cid), r[-2:], pc_displacement(r[2:4], center, box), area)
        areas.append([geometry[cid][1] for cid in sorted(geometry) if geometry[cid] is not None])
    result = pc_correlate(rows, sample_minutes, int(max_lag_minutes/sample_minutes), min_samples, plot=False)
    if len(result['lag']) == 0:
        raise ValueError('No varying area segments.')
    # Secondary check against area variability; normalized correlation alone is insufficient.
    if len({len(a) for a in areas}) == 1:
        a = np.asarray(areas)
        result['area_temporal_cv_mean'] = float(np.mean(a.std(axis=0)/a.mean(axis=0)))
    return result


def load_experiment(path, cfg):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True))
    meta = json.loads(Path(path).with_suffix('.json').read_text())
    unit = meta['lag_unit'].strip().lower()
    factors = {'frame': cfg['experiment_minutes_per_frame'], 'frames': cfg['experiment_minutes_per_frame'],
               'min': 1., 'minutes': 1., 's': 1/60., 'seconds': 1/60.}
    if unit not in factors:
        raise ValueError(f'Unsupported lag unit {unit}')
    if meta.get('velocity_difference') != 'central difference':
        raise ValueError('This sweep matches the central-difference experimental area export.')
    interval = float(meta['sample_interval']) * factors[unit]
    if not np.isclose(interval, cfg['sample_minutes']):
        raise ValueError('Simulation sample_minutes must match the experimental sample interval.')
    lag = data['lag'] * factors[unit]
    keep = np.isfinite(data['correlation']) & (abs(lag) <= cfg['max_lag_minutes'])
    return lag[keep], data['correlation'][keep]


def score_curve(result, exp_lag, exp_corr, cfg):
    lag, rho = result['lag'], result['correlation']
    if lag.min() > exp_lag.min() or lag.max() < exp_lag.max() or not np.isfinite(rho).all():
        raise ValueError('Simulation must cover the full experimental lag range with finite correlations.')
    predicted = np.interp(exp_lag, lag, rho)
    outside = abs(exp_lag) >= cfg['score_exclude_near_zero_minutes']
    if not outside.any():
        raise ValueError('No experimental lags outside exclusion window.')
    return dict(rmse_all=float(np.sqrt(np.mean((predicted-exp_corr)**2))),
                rmse_outside_zero=float(np.sqrt(np.mean((predicted[outside]-exp_corr[outside])**2))),
                peak_lag_minutes=float(lag[np.argmax(rho)]),
                trough_lag_minutes=float(lag[np.argmin(rho)]),
                peak_correlation=float(np.max(rho)), trough_correlation=float(np.min(rho)),
                area_temporal_cv_mean=result.get('area_temporal_cv_mean'))


def run_sweep(cfg, experiment, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    exp_lag, exp_corr = load_experiment(experiment, cfg)
    manifest = {'config': cfg, 'experiment': str(Path(experiment).resolve()),
                'experiment_sha256': hashlib.sha256(Path(experiment).read_bytes()).hexdigest(),
                'experiment_metadata_sha256': hashlib.sha256(Path(experiment).with_suffix('.json').read_bytes()).hexdigest()}
    config_path = output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != manifest:
        raise ValueError('Output directory belongs to different settings/data; choose a new directory.')
    config_path.write_text(json.dumps(manifest, indent=2)+'\n')
    saved_minutes = cfg['dt']*cfg['store_every']*cfg['minutes_per_sim_time']
    stride = int(round(cfg['sample_minutes']/saved_minutes))
    if stride < 1 or not np.isclose(stride*saved_minutes, cfg['sample_minutes']):
        raise ValueError('Sample interval must be an integer multiple of saved interval.')
    records = []
    for tau in cfg['tau_relax']:
        for restore in cfg['restore_time']:
            for seed in cfg['seeds']:
                group = f'tau{tau:g}_restore{restore:g}_seed{seed}'
                stages = [('stage1', None)] + [('stage2', r) for r in cfg['bulk_shear_ratio']]
                tags = [group+'_'+stage+(f'_ratio{ratio:g}' if ratio is not None else '') for stage,ratio in stages]
                if all((output/(tag+'.json')).exists() for tag in tags):
                    records.extend(json.loads((output/(tag+'.json')).read_text()) for tag in tags)
                    print('Reusing completed group:', group, flush=True);continue
                burn = max(cfg['minimum_burn_stored_frames'], int(np.ceil(
                    cfg['burn_restore_multiples']*restore/(cfg['dt']*cfg['store_every']))))
                post_frames = int(np.ceil(cfg['post_burn_minutes']/saved_minutes))
                sigma = np.sqrt(2)*cfg['relative_tension_std']*cfg['mean_tension']/(tau*np.sqrt(restore))
                print('Running',group,'burn frames',burn,'sigma',sigma,flush=True)
                group_error = None
                try:
                    initial = atn.build_periodic_atn(nx=cfg['nx'],ny=cfg['ny'],a=cfg['mean_tension'],
                        rel_noise=cfg['initial_disorder'],seed=cfg['initial_seed'])
                    history = atn.simulate_atn(initial,n_steps=(burn+post_frames)*cfg['store_every'],
                        dt=cfg['dt'],store_every=cfg['store_every'],feedback='expVACF',reference_mode='tension',
                        tau_reference=cfg['mean_tension'],sigma=sigma,tau_relax=tau,expvacf_restore_time=restore,
                        seed=seed,area_constraint=False,area_weight=0.,cell_area_weight=0.,show_progress=False,verbose=False)
                    if len(history) < burn+post_frames+1:
                        raise RuntimeError('Truncated Stage 1 trajectory; not ranked.')
                    sampled = history[burn::stride]
                except (ValueError,RuntimeError) as exc:
                    group_error = str(exc)
                for (stage,ratio),tag in zip(stages,tags):
                    record = dict(tag=tag,stage=stage,tau_relax=tau,restore_time=restore,
                                  bulk_shear_ratio=ratio,seed=seed,sigma=float(sigma),burn_stored_frames=burn)
                    try:
                        if group_error: raise RuntimeError(group_error)
                        frames = sampled
                        if stage == 'stage2':
                            # Shape selection is instantaneous: fit only sampled post-burn frames.
                            shape = construct_shape_trajectory(sampled,initial_scale=1.,mod_bulk=ratio,mod_shear=1.,
                                min_edge=cfg['minimum_physical_edge'],optimizer_tolerance=1e-12,stop_on_collapse=True)
                            frames = as_analysis_frames(sampled,shape)
                        result = sweep_area_correlation(frames,cfg['sample_minutes'],cfg['max_lag_minutes'],cfg['min_samples'])
                        record.update(status='ok',**score_curve(result,exp_lag,exp_corr,cfg))
                        np.savetxt(output/(tag+'.csv'),np.column_stack([result['lag'],result['correlation'],result['counts']]),
                            delimiter=',',header='lag_minutes,correlation,pair_count',comments='')
                    except (ValueError,RuntimeError) as exc:
                        record.update(status='failed',error=str(exc))
                    (output/(tag+'.json')).write_text(json.dumps(record,indent=2)+'\n');records.append(record)
                    print(tag,record['status'],record.get('rmse_outside_zero',record.get('error')),flush=True)
                if group_error is None:
                    del history, sampled
    good = sorted((r for r in records if r['status']=='ok'),key=lambda r:r['rmse_outside_zero'])
    fields = sorted(set().union(*(r.keys() for r in records)))
    with (output/'ranking.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(good+[r for r in records if r['status']!='ok'])
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    ax.plot(exp_lag,exp_corr,'k',lw=2,label='Experiment')
    for r in good[:5]:
        a=np.genfromtxt(output/(r['tag']+'.csv'),delimiter=',',names=True)
        ax.plot(a['lag_minutes'],a['correlation'],label=r['tag'])
    ax.axhline(0,color='gray',ls='--',lw=.7);ax.set(xlabel='Lag [min]',ylabel='Cell-area cross-correlation')
    ax.legend(fontsize=7);fig.savefig(output/'best_area_overlays.png',dpi=180);plt.close(fig)
    return good


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Matched-sampling area-correlation screening sweep')
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run_sweep(json.loads(args.config.read_text()),args.experiment,args.output)
