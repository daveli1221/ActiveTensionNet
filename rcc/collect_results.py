"""Collect completed RCC task curves into the existing comparison notebook's format."""
import argparse,csv,json,sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from area_correlation_sweep import load_experiment,score_curve
p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
p.add_argument('--experiment',type=Path,default=Path('analysis_outputs/cross_correlations/experimental_projected_velocity_cell_area.csv'))
a=p.parse_args();out=a.run_dir/'summary';out.mkdir(exist_ok=True);records=[]
for task in sorted(a.run_dir.glob('task_*')):
 if not (task/'status.json').exists():continue
 status=json.loads((task/'status.json').read_text())
 if status['status']!='complete':print('Not ranked:',task.name,status['status']);continue
 cfg=json.loads((task/'config.json').read_text())
 cfg.update(experiment_minutes_per_frame=10.,score_exclude_near_zero_minutes=20.)
 lag,rho=load_experiment(a.experiment,cfg)
 for stage in ['stage1','stage2']:
  src=task/(stage+'_area_correlation.csv');data=np.atleast_1d(np.genfromtxt(src,delimiter=',',names=True))
  result={'lag':data['lag_minutes'],'correlation':data['correlation'],'counts':data['pair_count']}
  tag=task.name+'_'+stage;shutil.copyfile(src,out/(tag+'.csv'))
  records.append(dict(tag=tag,status='ok',stage=stage,tau_relax=cfg['tau_relax'],restore_time=cfg['restore_time'],
   bulk_shear_ratio=cfg['bulk_shear_ratio'] if stage=='stage2' else '',relative_tension_std=cfg['relative_tension_std'],seed=cfg['seed'],
   **score_curve(result,lag,rho,cfg)))
if not records:raise SystemExit('No completed tasks to rank.')
records.sort(key=lambda r:r['rmse_outside_zero'])
with (out/'ranking.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('Comparison notebook SWEEP_DIR:',out.resolve())
