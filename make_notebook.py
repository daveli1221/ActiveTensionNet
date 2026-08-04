import json

nb = {
 'nbformat': 4,
 'nbformat_minor': 5,
 'metadata': {
  'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
  'language_info': {'name': 'python', 'version': '3.10.0'}
 },
 'cells': []
}

def code_cell(src):
    return {'cell_type': 'code', 'id': '', 'metadata': {}, 'outputs': [],
            'execution_count': None, 'source': src}

def md_cell(src):
    return {'cell_type': 'markdown', 'id': '', 'metadata': {}, 'source': src}

cells = [

md_cell(
"## Active Tension Network — no T1 transitions\n\n"
"Import the two helper modules, then follow three steps:\n"
"1. Build an initial tissue geometry\n"
"2. Run the tension simulation\n"
"3. Analyse and plot"
),

code_cell(
"import numpy as np\n"
"import matplotlib.pyplot as plt\n"
"\n"
"import importlib\n"
"import atn_model, atn_analysis\n"
"importlib.reload(atn_model)\n"
"importlib.reload(atn_analysis)\n"
"from atn_model import *\n"
"from atn_analysis import *"
),

md_cell(
"### 1. Build initial geometry\n\n"
"`build_minimal_atn` creates a hexagonal patch of cells and finds a\n"
"force-balanced embedding (real-space edge lengths match the tensions)."
),

code_cell(
"res0 = build_minimal_atn(n_layers=6, a=1.0, rel_noise=0.1, seed=1)\n"
"\n"
"print(f'Nodes (cells): {len(res0.cell_centers_tension_space)}')\n"
"print(f'Edges (interfaces): {len(res0.edges)}')\n"
"print(f'Junctions (tricellular): {len(res0.tricellular_junctions)}')\n"
"print(f'Max force-balance residual: {res0.force_balance_residuals.max():.2e}')\n"
"\n"
"fig, ax = plt.subplots(figsize=(7, 7))\n"
"plot_atn(res0, ax=ax)\n"
"plt.tight_layout()\n"
"plt.show()"
),

md_cell(
"### 2. Run the simulation\n\n"
"Tensions evolve by Euler-Maruyama:\n\n"
"    tau(n+1) = tau(n) + f(tau(n)) * dt + sigma * dW,   dW ~ N(0, dt)\n\n"
"After each step, tensions are clipped to [tau_min, tau_max].\n"
"Edges that hit tau_min stay there until tension rises again -- no topology changes.\n\n"
"Set `feedback` to choose the drift term f(tau):\n"
"- `'none'`     -- pure noise, no drift\n"
"- `'negative'` -- relaxation toward zero: f = -tau / tau_relax\n"
"- `'contrast'` -- amplify deviations from mean: f = (tau - mean(tau)) / tau_relax"
),

code_cell(
"# --- parameters ---\n"
"feedback  = 'none'   # 'none', 'negative', 'positive', or 'contrast'\n"
"tau_relax = 5.0      # relaxation timescale (used when feedback != 'none')\n"
"seed      = 3\n"
"\n"
"traj = simulate_atn(\n"
"    initial_result=res0,\n"
"    n_steps=200,\n"
"    dt=0.05,\n"
"    sigma=0.1,\n"
"    tau_min=0.1,\n"
"    tau_max=10.0,\n"
"    seed=seed,\n"
"    store_every=1,\n"
"    feedback=feedback,\n"
"    tau_relax=tau_relax,\n"
"    area_constraint=True,\n"
"    area_weight=500.0,\n"
")\n"
"\n"
"print(f'Simulation complete: {len(traj)} stored frames')\n"
"\n"
"# Save output files\n"
"name = f'atn_feedback{feedback}_seed{seed}'\n"
"write_simulation_output(traj, output_dir='simulation/' + name)"
),

md_cell(
"### 3a. Junction velocity autocorrelation (VACF)\n\n"
"Reads junction positions from file and computes the VACF of tricellular junction motion."
),

code_cell(
"times, ids, positions, files = read_atom_sequence('simulation/' + name)\n"
"velocities = compute_velocities(positions, dt=0.1, method='forward')\n"
"\n"
"lags, vacf, counts = velocity_autocorrelation(\n"
"    velocities,\n"
"    max_lag=20,\n"
"    subtract_mean=True,\n"
"    dims=(0, 1),\n"
")\n"
"\n"
"fig, ax = plt.subplots(figsize=(4, 3))\n"
"ax.plot(lags, vacf, color='#ae017e', marker='o', ms=3)\n"
"ax.axhline(0, color='k', ls='--', lw=0.8)\n"
"ax.set_xlabel(r'Lag time, $\\tau$ [$\\Delta t$]', fontsize=12)\n"
"ax.set_ylabel('VACF of tricellular junctions', fontsize=12)\n"
"ax.set_title('Randomly fluctuating tensions' if feedback == 'none' else f'Feedback: {feedback}',\n"
"             fontsize=12)\n"
"fig.tight_layout()\n"
"plt.show()"
),

md_cell("### 3b. Tension rate autocorrelation"),

code_cell(
"times_b, bond_ids, bond_pairs, tensions, bond_files = read_bond_sequence(\n"
"    'simulation/' + name\n"
")\n"
"\n"
"tension_rates = compute_tension_rates(tensions, dt=0.1, method='forward')\n"
"\n"
"lags_t, acf_t, counts_t = tension_autocorrelation(\n"
"    tension_rates,\n"
"    max_lag=20,\n"
"    subtract_mean=True,\n"
")\n"
"\n"
"fig, ax = plt.subplots(figsize=(4, 3))\n"
"ax.plot(lags_t, acf_t, color='#ae017e', marker='o', ms=3)\n"
"ax.axhline(0, color='k', ls='--', lw=0.8)\n"
"ax.set_xlabel(r'Lag time, $\\tau$ [$\\Delta t$]', fontsize=12)\n"
"ax.set_ylabel(r'ACF of $\\dot{T}$', fontsize=12)\n"
"ax.set_title('Tension rate autocorrelation', fontsize=12)\n"
"fig.tight_layout()\n"
"plt.show()"
),

]

for i, cell in enumerate(cells):
    cell['id'] = f'cell-{i:02d}'

nb['cells'] = cells

with open('/sessions/sweet-relaxed-bohr/mnt/ATN_Claude/ATN_ForDave/runnning_atn.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('Notebook written.')
