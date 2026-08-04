# atn_analysis.py
#
# Analysis helpers for ATN trajectories:
#   - Read junction position and bond tension files
#   - Compute velocities / tension rates
#   - Compute velocity and tension autocorrelation functions (VACF)

from pathlib import Path
import numpy as np


# -----------------------------
# File readers
# -----------------------------

def read_single_atom_frame(filename):
    """
    Read one LAMMPS dump custom file written by write_atoms_lammpstrj_frame().

    Returns
    -------
    timestep : int
    ids : (N,) int array
    pos : (N, 3) float array   [xu, yu, zu]
    """
    filename = Path(filename)
    with open(filename) as f:
        lines = [line.strip() for line in f]

    i_ts = lines.index("ITEM: TIMESTEP")
    timestep = int(lines[i_ts + 1])

    i_n = lines.index("ITEM: NUMBER OF ATOMS")
    n_atoms = int(lines[i_n + 1])

    # Find ITEM: ATOMS header and parse column names
    atom_header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("ITEM: ATOMS"):
            atom_header_idx = i
            atom_cols = line.split()[2:]
            break
    if atom_header_idx is None:
        raise ValueError(f"No 'ITEM: ATOMS' header in {filename}")

    col = {name: k for k, name in enumerate(atom_cols)}
    atom_lines = lines[atom_header_idx + 1: atom_header_idx + 1 + n_atoms]

    ids = np.empty(n_atoms, dtype=int)
    pos = np.empty((n_atoms, 3), dtype=float)
    for i, line in enumerate(atom_lines):
        parts = line.split()
        ids[i] = int(parts[col["id"]])
        pos[i, 0] = float(parts[col["xu"]])
        pos[i, 1] = float(parts[col["yu"]])
        pos[i, 2] = float(parts[col["zu"]])

    order = np.argsort(ids)
    return timestep, ids[order], pos[order]


def read_atom_sequence(folder, pattern="atoms*.data"):
    """
    Read a sequence of junction-position files.

    Parameters
    ----------
    folder : str or Path
    pattern : str

    Returns
    -------
    times : (T,) int array
    ids : (N,) int array
    positions : (T, N, 3) float array
    files : list of Path
    """
    folder = Path(folder)
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {folder}")

    all_times, all_positions, ref_ids = [], [], None
    for file in files:
        timestep, ids, pos = read_single_atom_frame(file)
        if ref_ids is None:
            ref_ids = ids
        elif not np.array_equal(ids, ref_ids):
            raise ValueError(f"Atom IDs differ between {files[0]} and {file}")
        all_times.append(timestep)
        all_positions.append(pos)

    return np.array(all_times, dtype=int), ref_ids, np.stack(all_positions), files


def read_single_bond_frame(filename):
    """
    Read one bond tension file written by write_bonds_localdump_frame().

    Returns
    -------
    timestep : int
    bond_ids : (B,) int
    atom1 : (B,) int
    atom2 : (B,) int
    tension : (B,) float
    """
    filename = Path(filename)
    with open(filename) as f:
        lines = [line.strip() for line in f]

    i_ts = lines.index("ITEM: TIMESTEP")
    timestep = int(lines[i_ts + 1])

    i_n = lines.index("ITEM: NUMBER OF ENTRIES")
    n_entries = int(lines[i_n + 1])

    entry_header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("ITEM: ENTRIES"):
            entry_header_idx = i
            entry_cols = line.split()[2:]
            break
    if entry_header_idx is None:
        raise ValueError(f"No 'ITEM: ENTRIES' header in {filename}")

    col = {name: k for k, name in enumerate(entry_cols)}
    entry_lines = lines[entry_header_idx + 1: entry_header_idx + 1 + n_entries]

    bond_ids = np.empty(n_entries, dtype=int)
    atom1    = np.empty(n_entries, dtype=int)
    atom2    = np.empty(n_entries, dtype=int)
    tension  = np.empty(n_entries, dtype=float)
    for i, line in enumerate(entry_lines):
        parts = line.split()
        bond_ids[i] = int(parts[col["index"]])
        atom1[i]    = int(parts[col["atom1"]])
        atom2[i]    = int(parts[col["atom2"]])
        tension[i]  = float(parts[col["tension"]])

    order = np.argsort(bond_ids)
    return timestep, bond_ids[order], atom1[order], atom2[order], tension[order]


def read_bond_sequence(folder, pattern="bonds*.data"):
    """
    Read a sequence of bond tension files.

    Returns
    -------
    times : (T,) int array
    bond_ids : (B,) int array
    bond_pairs : (B, 2) int array
    tensions : (T, B) float array
    files : list of Path
    """
    folder = Path(folder)
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {folder}")

    all_times, all_tensions, ref_bond_ids, ref_pairs = [], [], None, None
    for file in files:
        timestep, bond_ids, a1, a2, tension = read_single_bond_frame(file)
        bond_pairs = np.column_stack([a1, a2])
        if ref_bond_ids is None:
            ref_bond_ids = bond_ids
            ref_pairs = bond_pairs
        elif not np.array_equal(bond_ids, ref_bond_ids):
            raise ValueError(f"Bond IDs differ between {files[0]} and {file}")
        all_times.append(timestep)
        all_tensions.append(tension)

    return (np.array(all_times, dtype=int), ref_bond_ids,
            ref_pairs, np.stack(all_tensions), files)


# -----------------------------
# Velocity / rate computation
# -----------------------------

def compute_velocities(positions, dt=1.0, method="forward"):
    """
    Finite-difference velocities from position time series.

    Parameters
    ----------
    positions : (T, N, D) array
    dt : float
    method : 'forward' or 'central'

    Returns
    -------
    velocities : array
        'forward' -> shape (T-1, N, D)
        'central' -> shape (T-2, N, D)
    """
    if method == "forward":
        return (positions[1:] - positions[:-1]) / dt
    elif method == "central":
        return (positions[2:] - positions[:-2]) / (2.0 * dt)
    else:
        raise ValueError("method must be 'forward' or 'central'")


def compute_tension_rates(tensions, dt=1.0, method="forward"):
    """
    Finite-difference time derivative of bond tensions.

    Parameters
    ----------
    tensions : (T, B) array
    dt : float
    method : 'forward' or 'central'

    Returns
    -------
    rates : array
        'forward' -> (T-1, B)
        'central' -> (T-2, B)
    """
    tensions = np.asarray(tensions, dtype=float)
    if method == "forward":
        return (tensions[1:] - tensions[:-1]) / dt
    elif method == "central":
        return (tensions[2:] - tensions[:-2]) / (2.0 * dt)
    else:
        raise ValueError("method must be 'forward' or 'central'")


# -----------------------------
# Autocorrelation functions
# -----------------------------

def velocity_autocorrelation(velocities, max_lag=None, subtract_mean=False, dims=(0, 1)):
    """
    Normalised velocity autocorrelation function (VACF):

        C(tau) = < v(t) . v(t+tau) > / < v(t) . v(t) >

    averaged over particles and time origins.

    Parameters
    ----------
    velocities : (T, N, D) array
    max_lag : int or None
    subtract_mean : bool
        If True, subtract the mean velocity over particles at each frame
        (removes bulk drift).
    dims : tuple of int
        Which coordinate components to include, e.g. (0, 1) for xy.

    Returns
    -------
    lags : (L,) int array
    vacf : (L,) float array   [normalized to 1 at lag 0]
    counts : (L,) int array   [number of (particle, origin) pairs averaged]
    """
    v = np.array(velocities[..., list(dims)], dtype=float)
    T, N, D = v.shape

    if subtract_mean:
        v = v - np.nanmean(v, axis=1, keepdims=True)

    if max_lag is None:
        max_lag = T - 1
    max_lag = min(max_lag, T - 1)

    vacf   = np.zeros(max_lag + 1, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=int)

    for lag in range(max_lag + 1):
        dots = np.sum(v[:T - lag] * v[lag:], axis=-1)   # (T-lag, N)
        vacf[lag]   = np.nanmean(dots)
        counts[lag] = int(np.sum(~np.isnan(dots)))

    if np.isclose(vacf[0], 0.0):
        raise ValueError("VACF at lag 0 is zero — cannot normalise.")
    vacf /= vacf[0]

    return np.arange(max_lag + 1), vacf, counts


def tension_autocorrelation(tension_rates, max_lag=None, subtract_mean=False):
    """
    Normalised autocorrelation of tension rates:

        C(lag) = < dT(t) dT(t+lag) > / < dT(t)^2 >

    averaged over bonds and time origins.

    Parameters
    ----------
    tension_rates : (T, B) array   [output of compute_tension_rates]
    max_lag : int or None
    subtract_mean : bool

    Returns
    -------
    lags : (L,) int array
    acf : (L,) float array   [normalized to 1 at lag 0]
    counts : (L,) int array
    """
    x = np.array(tension_rates, dtype=float)
    T, M = x.shape

    if subtract_mean:
        x = x - np.nanmean(x, axis=1, keepdims=True)

    if max_lag is None:
        max_lag = T - 1
    max_lag = min(max_lag, T - 1)

    acf    = np.zeros(max_lag + 1, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=int)

    for lag in range(max_lag + 1):
        vals = x[:T - lag] * x[lag:]
        acf[lag]   = np.nanmean(vals)
        counts[lag] = int(np.sum(~np.isnan(vals)))

    if np.isclose(acf[0], 0.0):
        raise ValueError("Autocorrelation at lag 0 is zero — cannot normalise.")
    acf /= acf[0]

    return np.arange(max_lag + 1), acf, counts
