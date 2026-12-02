"""One RCC task: save tensions and both geometries incrementally; never overwrite a run.
Chunks are analysis trajectories, NOT exact stochastic restart checkpoints.
"""
import argparse,json,os,signal,sys,subprocess,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import atn_pbc_reference as atn
from atn_isogonal import PeriodicDual,as_analysis_frames
from atn_shape_elastic import fit_shape,isotropic_reference
from junction_target_cell_analysis import _polygon
from area_correlation_sweep import sweep_area_correlation


def atomic_json(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def polygons_data(polygons,box):
 ids=sorted(polygons) if isinstance(polygons,dict) else range(len(polygons))
 ps=[np.asarray(polygons[i]) for i in ids]
 offsets=np.r_[0,np.cumsum([len(p) for p in ps])]
 areas=[];perimeters=[]
 for p in ps:
  result=_polygon(p,box);areas.append(np.nan if result is None else result[1])
  sides=np.roll(p,-1,axis=0)-p;sides-=box*np.round(sides/box)
  perimeters.append(np.linalg.norm(sides,axis=1).sum())
 return dict(polygon_vertices=np.concatenate(ps),polygon_offsets=offsets,
             cell_ids=np.asarray(list(ids)),areas=np.array(areas),perimeters=np.array(perimeters))


class Chunks:
 def __init__(self,path,limit):
  self.path=path;path.mkdir();self.limit=limit;self.rows=[];self.count=0;self.parts=0
 def add(self,row):
  self.rows.append(row)
  if len(self.rows)>=self.limit:self.flush()
 def flush(self):
  if not self.rows:return
  # Fixed topology preserves each cell's vertex count. Reject incompatible shapes explicitly.
  arrays={k:np.stack([r[k] for r in self.rows]) for k in self.rows[0]}
  final=self.path/f'part_{self.parts:05d}.npz';tmp=final.with_suffix('.tmp')
  with tmp.open('wb') as f:
   np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
  tmp.replace(final);self.count+=len(self.rows);self.parts+=1;self.rows=[]


def run(cfg,output):
 if not 0<cfg['relative_tension_std']<.2:raise ValueError('Relative SD must be between 0 and 0.2.')
 saved=cfg['dt']*cfg['store_every'];minute=cfg['minutes_per_sim_time']
 stride=int(round(cfg['sample_minutes']/(saved*minute)))
 if stride<1 or not np.isclose(stride*saved*minute,cfg['sample_minutes']):raise ValueError('Invalid sampling interval.')
 burn=max(cfg['min_burn_frames'],int(np.ceil(cfg['burn_restore_multiples']*cfg['restore_time']/saved)))
 nsteps=(burn+int(np.ceil(cfg['post_burn_minutes']/(saved*minute))))*cfg['store_every']
 output.mkdir(parents=True,exist_ok=False)
 try:commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],text=True).strip()
 except subprocess.CalledProcessError:commit='unavailable'
 sigma=np.sqrt(2)*cfg['relative_tension_std']*cfg['mean_tension']/(cfg['tau_relax']*np.sqrt(cfg['restore_time']))
 atomic_json(output/'config.json',dict(cfg,sigma=float(sigma),burn_stored_frames=burn,n_steps=nsteps,git_commit=commit,
   slurm_job_id=os.getenv('SLURM_JOB_ID'),slurm_array_task_id=os.getenv('SLURM_ARRAY_TASK_ID'),
   restart_supported=False,trajectory_units='simulation length; time_minutes explicitly stored'))
 s1=Chunks(output/'stage1',cfg['chunk_frames']);s2=Chunks(output/'stage2',cfg['chunk_frames'])
 stats={'status':'running','last_step':0};atomic_json(output/'status.json',stats)
 sampled1=[];sampled2=[];weights=None;target=None;pairs=None;started=time.monotonic()
 stop={'requested':False}
 def request_stop(signum,frame):stop['requested']=True
 old_handlers={sig:signal.signal(sig,request_stop) for sig in (signal.SIGTERM,signal.SIGUSR1)}
 def record(step,f):
  nonlocal weights,target,pairs
  if stop['requested']:raise InterruptedError('Scheduler requested termination; saved chunks remain usable.')
  if pairs is None:
   pairs=np.array([t for t in f.edge_to_triangles.values() if len(t)==2],int)
   np.savez_compressed(output/'topology.npz',edges=f.edges,triangles=f.triangles,physical_edge_junctions=pairs)
   target=isotropic_reference(np.prod(f.box)/len(f.cell_centers_tension_space))
  d=f.tricellular_junctions[pairs[:,1]]-f.tricellular_junctions[pairs[:,0]];d-=f.box*np.round(d/f.box)
  row=dict(step=np.array(step),time_minutes=np.array(step*cfg['dt']*minute),box=f.box,
    tensions=f.tensions,tension_space_points=f.cell_centers_tension_space,junctions=f.tricellular_junctions,
    edge_lengths=np.linalg.norm(d,axis=1),n_clamped=np.array(f.n_clamped),n_crossings=np.array(f.n_crossings),
    force_balance_residuals=f.force_balance_residuals,**polygons_data(f.cell_polygons,f.box))
  row['triangle_shifts']=atn.minimum_image_triangle_shifts(f.cell_centers_tension_space,f.triangles,f.box)
  s1.add(row);stats['last_step']=step
  shape=fit_shape(PeriodicDual(f),target,weights=weights,scale=1.,mod_bulk=cfg['bulk_shear_ratio'],mod_shear=1.,
     min_edge=cfg['minimum_physical_edge'],optimizer_tolerance=1e-12,stop_on_collapse=True)
  weights=shape.weights
  d=shape.junctions[pairs[:,1]]-shape.junctions[pairs[:,0]];d-=shape.box*np.round(d/shape.box)
  s2.add(dict(step=np.array(step),time_minutes=np.array(step*cfg['dt']*minute),box=shape.box,
    junctions=shape.junctions,junctions_lifted=shape.junctions_lifted,weights=shape.weights,
    edge_lengths=np.linalg.norm(d,axis=1),shape_energy=np.array(shape.shape_energy),shape_tensors=shape.shape_tensors,
    min_edge=np.array(shape.min_edge),iterations=np.array(shape.iterations),**polygons_data(shape.polygons,shape.box)))
  frame=step//cfg['store_every']
  if frame>=burn and (frame-burn)%stride==0:
   sampled1.append(f);sampled2.append(shape)
  if frame%cfg['chunk_frames']==0:
   stats.update(stage1_frames_written=s1.count,stage2_frames_written=s2.count,elapsed_seconds=time.monotonic()-started)
   atomic_json(output/'status.json',stats);print(json.dumps(stats),flush=True)
 try:
  initial=atn.build_periodic_atn(nx=cfg['nx'],ny=cfg['ny'],a=cfg['mean_tension'],rel_noise=cfg['initial_disorder'],seed=cfg['initial_seed'])
  atn.simulate_atn(initial,n_steps=nsteps,dt=cfg['dt'],store_every=cfg['store_every'],feedback='expVACF',
   reference_mode='tension',tau_reference=cfg['mean_tension'],tau_relax=cfg['tau_relax'],expvacf_restore_time=cfg['restore_time'],
   sigma=sigma,seed=cfg['seed'],area_constraint=False,cell_area_weight=0.,show_progress=False,verbose=False,
   frame_callback=record,retain_results=False)
  s1.flush();s2.flush()
  for label,frames in [('stage1',sampled1),('stage2',as_analysis_frames(sampled1,sampled2))]:
   result=sweep_area_correlation(frames,cfg['sample_minutes'],cfg['max_lag_minutes'],cfg['min_samples'])
   np.savetxt(output/(label+'_area_correlation.csv'),np.column_stack([result['lag'],result['correlation'],result['counts']]),
    delimiter=',',header='lag_minutes,correlation,pair_count',comments='')
  stats['status']='complete'
 except BaseException as exc:
  stats.update(status='interrupted' if isinstance(exc,InterruptedError) else 'failed',error=str(exc))
  raise
 finally:
  try:s1.flush();s2.flush()
  finally:
   stats.update(stage1_frames_written=s1.count,stage2_frames_written=s2.count,elapsed_seconds=time.monotonic()-started)
   atomic_json(output/'status.json',stats)
   for sig,handler in old_handlers.items():signal.signal(sig,handler)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--task-id',type=int,required=True)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=[json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
 if not 0<=a.task_id<len(rows):raise SystemExit('Task ID outside manifest')
 run(rows[a.task_id],a.output/f'task_{a.task_id:04d}')
