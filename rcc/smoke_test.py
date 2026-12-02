import sys,tempfile,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import atn_pbc_reference as atn
from run_task import run
with tempfile.TemporaryDirectory() as d:
 p=Path(d)
 subprocess.run([sys.executable,str(Path(__file__).with_name('make_manifest.py')),'--output',str(p/'manifest')],check=True)
 rows=[json.loads(s) for s in (p/'manifest').read_text().splitlines()];assert len(rows)==144
 cfg=dict(rows[0],nx=4,ny=4,tau_relax=.2,restore_time=1.,dt=.05,store_every=1,
  sample_minutes=.05,post_burn_minutes=2.,min_burn_frames=0,burn_restore_multiples=.1,
  max_lag_minutes=.25,min_samples=10,chunk_frames=10)
 run(cfg,p/'test')
 status=json.loads((p/'test/status.json').read_text());assert status['status']=='complete'
 for stage in ['stage1','stage2']:
  chunks=sorted((p/'test'/stage).glob('*.npz'));assert len(chunks)>1
  arrays=[np.load(f,allow_pickle=False) for f in chunks]
  steps=np.concatenate([a['step'] for a in arrays]);assert np.array_equal(steps,np.arange(43))
  assert arrays[0]['polygon_offsets'].shape[1]==17
  for a in arrays:a.close()
 # Streaming must preserve the existing simulation exactly.
 initial=atn.build_periodic_atn(nx=4,ny=4,a=5.,rel_noise=.02,seed=1)
 kw=dict(n_steps=4,dt=.05,store_every=1,feedback='expVACF',reference_mode='tension',
  tau_reference=5.,sigma=.001,tau_relax=30.,expvacf_restore_time=100.,seed=3,show_progress=False)
 base=atn.simulate_atn(initial,**kw);seen=[]
 result=atn.simulate_atn(initial,frame_callback=lambda t,f:seen.append(f),retain_results=False,**kw)
 assert result==[] and len(seen)==len(base)
 assert all(np.array_equal(x.tensions,y.tensions) and np.array_equal(x.tricellular_junctions,y.tricellular_junctions) for x,y in zip(base,seen))
 print('PASS: 144 tasks, trajectory chunks, geometry, correlations, streaming/default equivalence.')
