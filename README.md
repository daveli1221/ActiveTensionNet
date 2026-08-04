# Active Tension Network (no T1 transitions)

A minimal Python implementation of an active tension network (ATN) model for epithelial tissue mechanics. The topology is fixed — edges can shrink to a minimum tension but no cell neighbour exchanges occur.

## Files

| File | Purpose |
|---|---|
| `atn_model.py` | Build tissue, run simulation, write output |
| `atn_analysis.py` | Read output files, compute velocities, autocorrelations |
| `runnning_atn.ipynb` | Example notebook: build → simulate → plot VACF |

---

## Model overview

### Tissue geometry

Cells are arranged on a hexagonal patch of a triangular lattice. Each cell is a node; two nodes sharing an interface are connected by an edge with tension τ_ij. The dual of this tension triangulation gives the physical cell geometry: tricellular junctions sit at the circumcenters of the tension triangles, and cell boundaries are the edges connecting neighbouring junctions.

### Tension embedding (what happens at each step)

Given a set of tensions {τ_ij}, the physical junction positions are found by solving:

    minimise  Σ_{(i,j)} ( |r_i - r_j| - τ_ij )²

so that each real-space edge length matches its target tension. This is a least-squares problem solved by `scipy.optimize.least_squares` (trust-region reflective method).

**Gauge fixing.** The optimisation has a continuous degeneracy (any global translation or rotation is a solution). This is removed by anchoring one node fully in (x, y) and a second node in y only, which fixes the 2 translations and 1 rotation.

**Area constraint (optional).** A soft penalty term can be added to keep the total tissue area constant:

    + κ_A · ( A_total - A_0 )²  /  A_0

Set `area_constraint=True` and choose `area_weight` (typical value: 500). Without this, the tissue can shrink or expand under tension fluctuations.

**Circumcenter clamping.** For obtuse triangles the circumcenter lies outside the triangle, which causes bonds to cross in the visualiser. These are smoothly blended toward the triangle centroid.

### Tension dynamics

Tensions evolve by the Euler-Maruyama scheme:

    τ^{n+1} = τ^n + f(τ^n) Δt + σ ΔW,    ΔW ~ N(0, Δt)

After each step, tensions are **clipped to [τ_min, τ_max]**. Edges that reach τ_min stay there until tension increases again — this is the substitute for T1 transitions: short interfaces simply saturate at the minimum length rather than flipping.

#### Feedback choices (`feedback` parameter)

| Value | Drift term f(τ) | Effect |
|---|---|---|
| `'none'` | 0 | Pure noise, no drift |
| `'negative'` | −τ / τ_relax | Tensions relax toward zero |
| `'positive'` | +τ / τ_relax | Exponential growth |
| `'contrast'` | +(τ − τ̄) / τ_relax | Deviations from mean are amplified |

`tau_relax` sets the timescale for the drift (ignored when `feedback='none'`).

---

## Key parameters

| Parameter | Default | Meaning |
|---|---|---|
| `n_layers` | 4 | Radius of hexagonal patch (rings of cells) |
| `rel_noise` | 0.08 | Initial tension disorder (0 = uniform) |
| `n_steps` | 100 | Number of simulation steps |
| `dt` | 0.01 | Time step |
| `sigma` | 0.05 | Noise amplitude on tensions |
| `tau_min` | 0.1 | Minimum allowed tension (edges floor here) |
| `tau_max` | 10.0 | Maximum allowed tension |
| `feedback` | `'none'` | Tension feedback rule (see above) |
| `tau_relax` | 1.0 | Feedback timescale |
| `area_constraint` | False | Enforce constant tissue area |
| `area_weight` | 0.0 | Strength of area constraint |
| `store_every` | 1 | Store one frame every N steps |

---

## Quick start

```python
from atn_model import *
from atn_analysis import *

# 1. Build tissue
res0 = build_minimal_atn(n_layers=6, rel_noise=0.1, seed=1)

# 2. Simulate
traj = simulate_atn(res0, n_steps=200, dt=0.05, sigma=0.1,
                    tau_min=0.1, area_constraint=True, area_weight=500.0)

# 3. Write output
write_simulation_output(traj, output_dir='simulation/run1')

# 4. Analyse
times, ids, positions, _ = read_atom_sequence('simulation/run1')
velocities = compute_velocities(positions, dt=0.1)
lags, vacf, _ = velocity_autocorrelation(velocities, max_lag=20, subtract_mean=True)
```

See `runnning_atn.ipynb` for a complete worked example including plots.

---

## Output format

Each stored frame writes two files:

- `atoms.NNNNN.data` — junction positions (LAMMPS dump format: `type id xu yu zu`)
- `bonds.NNNNN.data` — bond tensions (LAMMPS local dump format: `index atom1 atom2 tension`)

These can be read by OVITO for visualisation.
