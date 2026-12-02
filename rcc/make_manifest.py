"""Write one JSON line per parameter combination; safe to run on a login node."""
import argparse, itertools, json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('rcc/manifest.jsonl'))
p.add_argument('--seeds',type=int,nargs='+',default=[3]);a=p.parse_args()
if a.output.exists():raise SystemExit(f'Refusing to overwrite existing manifest: {a.output}')
a.output.parent.mkdir(parents=True,exist_ok=True)
rows=[]
for tau,restore,ratio,sd,seed in itertools.product([30.,50.,70.,100.],[100.,200.,300.],[.25,1.,4.],[.01,.05,.10,.15],a.seeds):
 rows.append(dict(task_id=len(rows),tau_relax=tau,restore_time=restore,bulk_shear_ratio=ratio,
  relative_tension_std=sd,seed=seed,nx=8,ny=8,mean_tension=5.,initial_seed=1,initial_disorder=.02,
  dt=.05,store_every=10,minutes_per_sim_time=1.,sample_minutes=10.,post_burn_minutes=5000.,
  min_burn_frames=1000,burn_restore_multiples=5.,max_lag_minutes=300.,min_samples=20,
  chunk_frames=100,minimum_physical_edge=1e-5))
a.output.write_text(''.join(json.dumps(r)+'\n' for r in rows))
print(f'{len(rows)} tasks; array indices 0-{len(rows)-1}; manifest: {a.output}')
