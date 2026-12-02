RCC ATN jobs (Midway3/caslake)

FILES
  make_manifest.py: 144 rows for one seed (3). SD/mean = .01,.05,.10,.15;
  persistence=30,50,70,100; restore=100,200,300; bulk/shear=.25,1,4.
  run_task.py: one row per task; Stage 1 tensions and Stage 1/2 shape saved.
  array.sbatch: 8 CPUs, 32 GB RAM, 8 hours, max 8 simultaneous tasks.
  check_io.py: create/write/fsync/read/rename check for your actual output directory.

SETUP IN YOUR RCC TERMINAL (from cloned repository)
  python -m pip install -r requirements-sweep.txt
  export ATN_PYTHON="$(command -v python)"
  export ATN_ACCOUNT=pi-npmitchell
  # Confirm the exact account using sacctmgr before submission; above is provisional.
  export ATN_RUN_DIR=/project/npmitchell/dave2/atn_runs/pilot_001
  bash rcc/submit.sh --array=0-0

First use one task to verify I/O, shape construction, runtime and memory. This is
still a full-length run. For the full array use a NEW run directory and:
  bash rcc/submit.sh

Tasks continue after SSH disconnect. Never run simulation code on the login node.
Monitor: squeue -u zwli
Inspect: sacct -j JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode
Logs: logs/atn_JOBID_TASKID.out and .err, created relative to submission directory.
For validation without submission, prepare a fresh directory and use
  bash rcc/submit.sh --test-only
Then submit the prepared manifest with:
  sbatch --account="$ATN_ACCOUNT" --array=0-0 rcc/array.sbatch
Do not run submit.sh again on a directory with an existing manifest.
Do not pull source changes while jobs are running; use a fixed checkout.

OUTPUTS per task_NNNN/
  config.json: actual settings, derived noise amplitude, burn-in, commit, job IDs.
  topology.npz: tension edges/triangles and physical edge endpoint identities.
  stage1/part_*.npz: time, tensions, tension-space node positions, junctions,
    periodic shifts/box, cell polygon vertices/offsets, area, perimeter,
    edge lengths, clamped counts and force residuals.
  stage2/part_*.npz: matching physical geometry, isogonal weights and shape energy.
  status.json: running/complete/failed/interrupted, last step and saved frame counts.
  stage1_area_correlation.csv and stage2_area_correlation.csv: post-burn curves.
Each part stacks saved frames on axis 0. Load with numpy.load(..., allow_pickle=False).
For cell i in frame f, polygon vertices are vertices[f, offsets[f,i]:offsets[f,i+1]].
Use the step/time arrays to align stages; a Stage 2 failure can leave Stage 1 ahead.

Both stages are saved at every stored frame, including burn-in, in chunks of 100.
Default dt=.05 and store_every=10 means .5 simulation-time units between saved frames;
minutes_per_sim_time=1. Correlations are sampled separately every 10 min.
Post-burn duration is 5000 min. Burn-in is max(1000 stored frames, 5 restoring times).
These longer runs with full shape export need a new RCC runtime benchmark.
Noise SD is a stationary unclipped target, not a guaranteed bound on realized SD.
The runner stops on a shape-collapse failure; it does not implement T1 transitions.

RECOVERY AND I/O
Atomic chunk renames protect completed chunks; a clean Python failure flushes the
buffer. SIGUSR1/SIGTERM requests a stop at the next saved frame. SIGKILL, node loss,
or storage failure can lose the current buffer. Chunks are NOT exact restart
checkpoints. Failed tasks must restart into a new run directory; existing outputs
are never overwritten. If dave2 has I/O problems, run check_io.py first and send
its exact error. The test does not guarantee sustained storage performance.
Do not silently fall back to another directory. Copy completed outputs to backed-up
storage according to your group's policy. Collect completed results for the comparison notebook:
  python rcc/collect_results.py --run-dir "$ATN_RUN_DIR"
Then set SWEEP_DIR in notebooks/compare_sweep_with_experiment.ipynb to
$ATN_RUN_DIR/summary. Failed/incomplete tasks are not ranked.
