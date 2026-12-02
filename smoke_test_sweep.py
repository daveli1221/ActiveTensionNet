import sys, tempfile, json
from pathlib import Path
import area_correlation_sweep as s
import numpy as np
cfg=dict(s.DEFAULT_CONFIG,tau_relax=[.2],restore_time=[1.],bulk_shear_ratio=[1.],nx=4,ny=4,
 dt=.05,store_every=1,sample_minutes=.05,post_burn_minutes=2.,minimum_burn_stored_frames=0,
 burn_restore_multiples=.1,max_lag_minutes=.25,min_samples=10,score_exclude_near_zero_minutes=.05,
 relative_tension_std=.01)
with tempfile.TemporaryDirectory() as d:
 p=Path(d);lag=np.arange(-5,6)*.05
 np.savetxt(p/'exp.csv',np.column_stack([lag,-.1*np.sin(lag),np.ones(len(lag))*100]),
 delimiter=',',header='lag,correlation,pair_count',comments='')
 (p/'exp.json').write_text(json.dumps({'lag_unit':'min','sample_interval':.05,'velocity_difference':'central difference'}))
 good=s.run_sweep(cfg,p/'exp.csv',p/'out')
 assert len(good)==2,good
 again=s.run_sweep(cfg,p/'exp.csv',p/'out');assert good==again
 assert (p/'out'/'ranking.csv').exists()
 print('PASS: real small simulation, Stage 2 shape fit, matched sampling, scoring, files, resume.')
