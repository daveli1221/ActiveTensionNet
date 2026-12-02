# atn_analysis.py
#
# Analysis helpers for ATN trajectories:
#   - Read junction position and bond tension files
#   - Compute velocities / tension rates
#   - Compute velocity and tension autocorrelation functions (VACF)

from pathlib import Path
import numpy as np


# -----------------------------
# LAMMPS dump parsing helpers
# -----------------------------

def _read_box_bounds(lines):
    """Return xy box lengths from a LAMMPS-style BOX BOUNDS section."""
    for i, line in enumerate(lines):
        if line.startswith("ITEM: BOX BOUNDS"):
            xlo, xhi = map(float, lines[i + 1].split()[:2])
            ylo, yhi = map(float, lines[i + 2].split()[:2])
            return np.array([xhi - xlo, yhi - ylo], dtype=float)
    return None


# -----------------------------
# File readers
# -----------------------------

def read_single_atom_frame(filename, return_box=False):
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
    box = _read_box_bounds(lines)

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
    if return_box:
        return timestep, ids[order], pos[order], box
    return timestep, ids[order], pos[order]


def read_atom_sequence(folder, pattern="atoms*.data", return_box=False):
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

    all_times, all_positions, all_boxes, ref_ids = [], [], [], None
    for file in files:
        timestep, ids, pos, box = read_single_atom_frame(file, return_box=True)
        if ref_ids is None:
            ref_ids = ids
        elif not np.array_equal(ids, ref_ids):
            raise ValueError(f"Atom IDs differ between {files[0]} and {file}")
        all_times.append(timestep)
        all_positions.append(pos)
        all_boxes.append(box)

    if return_box:
        boxes = [b for b in all_boxes if b is not None]
        box = None if not boxes else boxes[0]
        if boxes and any(not np.allclose(b, box) for b in boxes):
            raise ValueError("Box bounds differ between atom frames")
        return np.array(all_times, dtype=int), ref_ids, np.stack(all_positions), files, box
    return np.array(all_times, dtype=int), ref_ids, np.stack(all_positions), files


def read_single_bond_frame(filename, return_box=False):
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
    box = _read_box_bounds(lines)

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
    if return_box:
        return timestep, bond_ids[order], atom1[order], atom2[order], tension[order], box
    return timestep, bond_ids[order], atom1[order], atom2[order], tension[order]


def read_bond_sequence(folder, pattern="bonds*.data", return_box=False):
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

    all_times, all_tensions, all_boxes, ref_bond_ids, ref_pairs = [], [], [], None, None
    for file in files:
        timestep, bond_ids, a1, a2, tension, box = read_single_bond_frame(file, return_box=True)
        bond_pairs = np.column_stack([a1, a2])
        if ref_bond_ids is None:
            ref_bond_ids = bond_ids
            ref_pairs = bond_pairs
        elif not np.array_equal(bond_ids, ref_bond_ids):
            raise ValueError(f"Bond IDs differ between {files[0]} and {file}")
        all_times.append(timestep)
        all_tensions.append(tension)
        all_boxes.append(box)

    out = (np.array(all_times, dtype=int), ref_bond_ids,
           ref_pairs, np.stack(all_tensions), files)
    if return_box:
        boxes = [b for b in all_boxes if b is not None]
        box = None if not boxes else boxes[0]
        if boxes and any(not np.allclose(b, box) for b in boxes):
            raise ValueError("Box bounds differ between bond frames")
        return (*out, box)
    return out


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


def unwrap_periodic_positions(positions, box, dims=(0, 1)):
    """
    Convert wrapped PBC coordinates into continuous trajectories.

    Parameters
    ----------
    positions : (T, N, D) array
        Wrapped coordinates.
    box : (2,) array-like
        Periodic box lengths for x and y.
    dims : tuple of int
        Position columns that are periodic.

    Returns
    -------
    unwrapped : (T, N, D) array
    """
    if box is None:
        raise ValueError("box is required for periodic unwrapping")

    p = np.array(positions, dtype=float, copy=True)
    periodic = p[..., list(dims)]
    box = np.asarray(box, dtype=float)

    steps = periodic[1:] - periodic[:-1]
    steps -= box * np.round(steps / box)
    periodic_unwrapped = np.empty_like(periodic)
    periodic_unwrapped[0] = periodic[0]
    periodic_unwrapped[1:] = periodic[0] + np.cumsum(steps, axis=0)
    p[..., list(dims)] = periodic_unwrapped
    return p


def pbc_step_vectors(positions, box, dims=(0, 1)):
    """
    Minimum-image frame-to-frame displacements for wrapped PBC positions.
    """
    p = np.asarray(positions, dtype=float)[..., list(dims)]
    box = np.asarray(box, dtype=float)
    steps = p[1:] - p[:-1]
    return steps - box * np.round(steps / box)


def summarize_pbc_diagnostics(folder, dt=1.0, tau_min=None, tau_max=None,
                              atom_pattern="atoms*.data", bond_pattern="bonds*.data"):
    """
    Compute compact health-check statistics for a saved PBC simulation.

    The returned dictionary is intentionally plain so it is easy to inspect in
    notebooks or serialize alongside figures.
    """
    atom_times, atom_ids, positions, atom_files, atom_box = read_atom_sequence(
        folder, pattern=atom_pattern, return_box=True
    )
    bond_times, bond_ids, bond_pairs, tensions, bond_files, bond_box = read_bond_sequence(
        folder, pattern=bond_pattern, return_box=True
    )
    box = atom_box if atom_box is not None else bond_box
    if box is None:
        raise ValueError("No box bounds found; PBC diagnostics need a periodic box.")

    unwrapped = unwrap_periodic_positions(positions, box)
    velocities = compute_velocities(unwrapped, dt=dt)
    speeds = np.linalg.norm(velocities[..., :2], axis=-1)
    tension_rates = compute_tension_rates(tensions, dt=dt)
    raw_steps = positions[1:, :, :2] - positions[:-1, :, :2]
    pbc_steps = pbc_step_vectors(positions, box)

    stats = {
        "folder": str(Path(folder)),
        "n_frames": int(len(atom_times)),
        "n_junctions": int(len(atom_ids)),
        "n_bonds": int(len(bond_ids)),
        "box": box,
        "tension_mean_by_frame": np.mean(tensions, axis=1),
        "tension_std_by_frame": np.std(tensions, axis=1),
        "tension_min_by_frame": np.min(tensions, axis=1),
        "tension_max_by_frame": np.max(tensions, axis=1),
        "speed_mean_by_frame": np.mean(speeds, axis=1),
        "speed_rms_by_frame": np.sqrt(np.mean(speeds ** 2, axis=1)),
        "speed_max_by_frame": np.max(speeds, axis=1),
        "drift_velocity_by_frame": np.mean(velocities[..., :2], axis=1),
        "tensions": tensions,
        "tension_rates": tension_rates,
        "velocities": velocities,
        "speeds": speeds,
        "raw_step_lengths": np.linalg.norm(raw_steps, axis=-1),
        "pbc_step_lengths": np.linalg.norm(pbc_steps, axis=-1),
        "finite_positions": bool(np.isfinite(positions).all()),
        "finite_tensions": bool(np.isfinite(tensions).all()),
    }

    if tau_min is not None:
        stats["frac_tau_at_min_by_frame"] = np.mean(np.isclose(tensions, tau_min), axis=1)
    if tau_max is not None:
        stats["frac_tau_at_max_by_frame"] = np.mean(np.isclose(tensions, tau_max), axis=1)

    return stats


def plot_pbc_diagnostics(folder, dt=1.0, tau_min=None, tau_max=None,
                         atom_pattern="atoms*.data", bond_pattern="bonds*.data",
                         bins=50, max_lag=None, figsize=(13, 10)):
    """
    Plot statistics that help spot obvious PBC simulation artifacts.

    Returns
    -------
    fig, axes, stats
    """
    import matplotlib.pyplot as plt

    stats = summarize_pbc_diagnostics(
        folder,
        dt=dt,
        tau_min=tau_min,
        tau_max=tau_max,
        atom_pattern=atom_pattern,
        bond_pattern=bond_pattern,
    )
    tensions = stats["tensions"]
    speeds = stats["speeds"]
    tension_rates = stats["tension_rates"]
    velocities = stats["velocities"]
    frames_t = np.arange(tensions.shape[0])
    frames_v = np.arange(speeds.shape[0])

    fig, axes = plt.subplots(3, 3, figsize=figsize, constrained_layout=True)
    ax = axes.ravel()

    ax[0].plot(frames_t, stats["tension_mean_by_frame"], label="mean")
    ax[0].fill_between(
        frames_t,
        stats["tension_mean_by_frame"] - stats["tension_std_by_frame"],
        stats["tension_mean_by_frame"] + stats["tension_std_by_frame"],
        alpha=0.25,
        label="mean +/- std",
    )
    ax[0].plot(frames_t, stats["tension_min_by_frame"], lw=0.8, label="min")
    ax[0].plot(frames_t, stats["tension_max_by_frame"], lw=0.8, label="max")
    ax[0].set_title("Tensions over time")
    ax[0].set_xlabel("stored frame")
    ax[0].set_ylabel("tension")
    ax[0].legend(fontsize=8)

    ax[1].hist(tensions.ravel(), bins=bins, color="tab:blue", alpha=0.8)
    if tau_min is not None:
        ax[1].axvline(tau_min, color="crimson", ls="--", lw=1, label="tau_min")
    if tau_max is not None:
        ax[1].axvline(tau_max, color="crimson", ls=":", lw=1, label="tau_max")
    ax[1].set_title("Tension distribution")
    ax[1].set_xlabel("tension")
    ax[1].set_ylabel("count")
    if tau_min is not None or tau_max is not None:
        ax[1].legend(fontsize=8)

    ax[2].hist(tension_rates.ravel(), bins=bins, color="tab:orange", alpha=0.8)
    ax[2].set_title("Tension-rate distribution")
    ax[2].set_xlabel("d tension / dt")
    ax[2].set_ylabel("count")

    ax[3].plot(frames_v, stats["speed_mean_by_frame"], label="mean")
    ax[3].plot(frames_v, stats["speed_rms_by_frame"], label="rms")
    ax[3].plot(frames_v, stats["speed_max_by_frame"], lw=0.8, label="max")
    ax[3].set_title("Junction speeds over time")
    ax[3].set_xlabel("stored frame")
    ax[3].set_ylabel("speed")
    ax[3].legend(fontsize=8)

    ax[4].hist(speeds.ravel(), bins=bins, color="tab:green", alpha=0.8)
    ax[4].set_title("Speed distribution")
    ax[4].set_xlabel("speed")
    ax[4].set_ylabel("count")

    drift = stats["drift_velocity_by_frame"]
    ax[5].plot(frames_v, drift[:, 0], label="vx drift")
    ax[5].plot(frames_v, drift[:, 1], label="vy drift")
    ax[5].set_title("Mean velocity drift")
    ax[5].set_xlabel("stored frame")
    ax[5].set_ylabel("velocity")
    ax[5].legend(fontsize=8)

    ax[6].hist(stats["raw_step_lengths"].ravel(), bins=bins, alpha=0.6, label="raw wrapped")
    ax[6].hist(stats["pbc_step_lengths"].ravel(), bins=bins, alpha=0.6, label="minimum image")
    ax[6].set_title("Frame-to-frame step lengths")
    ax[6].set_xlabel("step length")
    ax[6].set_ylabel("count")
    ax[6].legend(fontsize=8)

    try:
        lags, vacf, _ = velocity_autocorrelation(
            velocities, max_lag=max_lag, subtract_mean=True
        )
        ax[7].plot(lags, vacf)
        ax[7].axhline(0.0, color="0.5", lw=0.8)
        ax[7].set_title("Velocity autocorrelation")
        ax[7].set_xlabel("lag")
        ax[7].set_ylabel("VACF")
    except ValueError as exc:
        ax[7].text(0.5, 0.5, str(exc), ha="center", va="center", wrap=True)
        ax[7].set_axis_off()

    if tau_min is not None or tau_max is not None:
        if tau_min is not None:
            ax[8].plot(frames_t, stats["frac_tau_at_min_by_frame"], label="at tau_min")
        if tau_max is not None:
            ax[8].plot(frames_t, stats["frac_tau_at_max_by_frame"], label="at tau_max")
        ax[8].set_title("Clipped tension fraction")
        ax[8].set_xlabel("stored frame")
        ax[8].set_ylabel("fraction")
        ax[8].legend(fontsize=8)
    else:
        ax[8].axis("off")

    fig.suptitle(f"PBC diagnostics: {Path(folder).name}")
    return fig, axes, stats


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
