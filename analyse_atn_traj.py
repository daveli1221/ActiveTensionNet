# analyze_atn_traj.py

from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np


def read_single_lammpstrj_frame(filename):
    """
    Read one LAMMPS dump custom frame written as:

    ITEM: TIMESTEP
    ...
    ITEM: NUMBER OF ATOMS
    ...
    ITEM: BOX BOUNDS pp pp pp
    ...
    ITEM: ATOMS type id xu yu zu

    Returns
    -------
    timestep : int
    ids : (N,) int array
    pos : (N,3) float array
    """
    filename = Path(filename)
    with open(filename, "r") as f:
        lines = [line.strip() for line in f]

    # --- TIMESTEP ---
    try:
        i_ts = lines.index("ITEM: TIMESTEP")
        timestep = int(lines[i_ts + 1])
    except ValueError:
        raise ValueError(f"Could not find 'ITEM: TIMESTEP' in {filename}")

    # --- NUMBER OF ATOMS ---
    try:
        i_n = lines.index("ITEM: NUMBER OF ATOMS")
        n_atoms = int(lines[i_n + 1])
    except ValueError:
        raise ValueError(f"Could not find 'ITEM: NUMBER OF ATOMS' in {filename}")

    # --- ATOMS header ---
    atom_header_idx = None
    atom_cols = None
    for i, line in enumerate(lines):
        if line.startswith("ITEM: ATOMS"):
            atom_header_idx = i
            atom_cols = line.split()[2:]   # columns after "ITEM: ATOMS"
            break

    if atom_header_idx is None:
        raise ValueError(f"Could not find 'ITEM: ATOMS ...' in {filename}")

    # Required columns
    required = {"id", "xu", "yu", "zu"}
    if not required.issubset(set(atom_cols)):
        raise ValueError(
            f"{filename} is missing required atom columns. "
            f"Found {atom_cols}, need at least {sorted(required)}"
        )

    col_index = {name: k for k, name in enumerate(atom_cols)}

    # --- Read atom lines ---
    atom_lines = lines[atom_header_idx + 1: atom_header_idx + 1 + n_atoms]
    if len(atom_lines) != n_atoms:
        raise ValueError(
            f"{filename}: expected {n_atoms} atom lines, found {len(atom_lines)}"
        )

    ids = np.empty(n_atoms, dtype=int)
    pos = np.empty((n_atoms, 3), dtype=float)

    for i, line in enumerate(atom_lines):
        parts = line.split()
        ids[i] = int(parts[col_index["id"]])
        pos[i, 0] = float(parts[col_index["xu"]])
        pos[i, 1] = float(parts[col_index["yu"]])
        pos[i, 2] = float(parts[col_index["zu"]])

    # sort by atom id so ordering is consistent across frames
    order = np.argsort(ids)
    ids = ids[order]
    pos = pos[order]

    return timestep, ids, pos


def read_lammps_data_sequence(folder, pattern="atoms*.data"):
    """
    Read a sequence of LAMMPS dump custom atom files.

    Parameters
    ----------
    folder : str or Path
    pattern : str
        Example: 'atoms*.data'

    Returns
    -------
    times : (T,) int array
        Timesteps read from file headers
    ids : (N,) int array
        Atom IDs, checked to be consistent across frames
    positions : (T,N,3) float array
    files : list[Path]
    """
    folder = Path(folder)
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {folder}")

    all_times = []
    all_positions = []
    ref_ids = None

    for file in files:
        timestep, ids, pos = read_single_lammpstrj_frame(file)

        if ref_ids is None:
            ref_ids = ids
        else:
            if len(ids) != len(ref_ids) or not np.array_equal(ids, ref_ids):
                raise ValueError(
                    f"Atom IDs do not match across frames.\n"
                    f"Reference: {files[0]}\n"
                    f"Mismatch:  {file}"
                )

        all_times.append(timestep)
        all_positions.append(pos)

    times = np.asarray(all_times, dtype=int)
    positions = np.stack(all_positions, axis=0)  # (T, N, 3)

    return times, ref_ids, positions, files

# def read_single_lammps_data_frame(filename):
#     """
#     Read one LAMMPS data file written in the format:

#     Atoms # atomic

#     id type x y z

#     Returns
#     -------
#     ids : (N,) int array
#     pos : (N,3) float array
#     """
#     filename = Path(filename)
#     with open(filename, "r") as f:
#         lines = f.readlines()

#     atom_start = None
#     for i, line in enumerate(lines):
#         if line.strip().startswith("Atoms"):
#             atom_start = i
#             break

#     if atom_start is None:
#         raise ValueError(f"Could not find 'Atoms' section in {filename}")

#     # Skip blank lines after "Atoms ..."
#     i = atom_start + 1
#     while i < len(lines) and lines[i].strip() == "":
#         i += 1

#     ids = []
#     pos = []

#     # Read until blank line or next section
#     while i < len(lines):
#         line = lines[i].strip()
#         if line == "":
#             break
#         if line.startswith("Bonds") or line.startswith("Angles") or line.startswith("Velocities"):
#             break

#         parts = line.split()
#         if len(parts) < 5:
#             break

#         atom_id = int(parts[0])
#         # atom_type = int(parts[1])  # not used
#         x, y, z = map(float, parts[2:5])

#         ids.append(atom_id)
#         pos.append([x, y, z])
#         i += 1

#     ids = np.asarray(ids, dtype=int)
#     pos = np.asarray(pos, dtype=float)

#     # sort by atom id, just to be safe
#     order = np.argsort(ids)
#     return ids[order], pos[order]


# def read_lammps_data_sequence(folder, pattern="*.data"):
#     """
#     Read a sequence of LAMMPS data files from a folder.

#     Returns
#     -------
#     times : (T,) int array
#         frame indices 0,1,2,...
#     ids : (N,) int array
#     positions : (T,N,3) float array
#     files : list[Path]
#     """
#     folder = Path(folder)
#     files = sorted(folder.glob(pattern))
#     if not files:
#         raise FileNotFoundError(f"No files matching {pattern} in {folder}")

#     all_positions = []
#     ref_ids = None

#     for file in files:
#         ids, pos = read_single_lammps_data_frame(file)

#         if ref_ids is None:
#             ref_ids = ids
#         else:
#             if len(ids) != len(ref_ids) or not np.array_equal(ids, ref_ids):
#                 raise ValueError(
#                     f"Atom IDs do not match across frames.\n"
#                     f"Reference: {files[0]}\n"
#                     f"Mismatch:  {file}"
#                 )

#         all_positions.append(pos)

#     positions = np.stack(all_positions, axis=0)  # (T, N, 3)
#     times = np.arange(len(files), dtype=int)
#     return times, ref_ids, positions, files


def mask_t1_velocities(velocities, t1_events, n_atoms, method="forward"):
    """
    Zero out velocity vectors that are contaminated by T1 transition jumps.

    A T1 transition at stored frame F causes a discontinuous jump in junction
    positions.  With forward differences, the spurious velocity appears at
    velocity frame F-1 (which spans positions[F-1] → positions[F]).
    With central differences it contaminates velocity frame F-1 as well
    (spanning positions[F-2] → positions[F]).

    We set those velocity vectors to NaN so that velocity_autocorrelation
    can skip them.  The dot-product sum at every lag that touches a NaN
    frame/atom pair is excluded from the average.

    Parameters
    ----------
    velocities : (T_v, N, D) array  — will be modified in place (copy first if needed)
    t1_events  : list of dicts with keys 'frame' (stored-frame index, 1-based)
                 and 'atom_ids' (set of 1-based atom IDs whose junctions moved)
    n_atoms    : int  — total number of atoms (= number of triangles)
    method     : 'forward' or 'central'  — must match how velocities were computed

    Returns
    -------
    velocities : same array with NaN inserted at contaminated entries
    n_masked   : int  — total number of (frame, atom) pairs masked
    """
    velocities = np.array(velocities, dtype=float)   # ensure float so NaN works
    n_masked = 0

    for event in t1_events:
        f = event["frame"]          # stored-frame index (0-based in results[])
        atom_ids = event["atom_ids"]  # 1-based

        # Convert 1-based atom IDs to 0-based particle indices
        particle_idx = [aid - 1 for aid in atom_ids if 0 < aid <= n_atoms]

        # Velocity frame indices contaminated by this jump:
        # forward:  v[f-1] = (pos[f] - pos[f-1]) / dt  — one frame contaminated
        # central:  v[f-2] = (pos[f] - pos[f-2]) / 2dt — one frame contaminated
        if method == "forward":
            bad_v_frames = [f - 1]
        elif method == "central":
            bad_v_frames = [f - 2]
        else:
            bad_v_frames = [f - 1]

        for vf in bad_v_frames:
            if 0 <= vf < velocities.shape[0]:
                velocities[vf, particle_idx, :] = np.nan
                n_masked += len(particle_idx)

    return velocities, n_masked


def compute_velocities(positions, dt=1.0, method="forward"):
    """
    Compute velocities from positions.

    Parameters
    ----------
    positions : (T,N,3) array
    dt : float
    method : str
        'forward'  -> v_t = (x_{t+1} - x_t)/dt, shape (T-1,N,3)
        'central'  -> v_t = (x_{t+1} - x_{t-1})/(2dt), shape (T-2,N,3)

    Returns
    -------
    velocities : array
    """
    if method == "forward":
        return (positions[1:] - positions[:-1]) / dt
    elif method == "central":
        return (positions[2:] - positions[:-2]) / (2.0 * dt)
    else:
        raise ValueError("method must be 'forward' or 'central'")


def velocity_autocorrelation(velocities, max_lag=None, subtract_mean=False, dims=(0, 1)):
    """
    Compute the velocity autocorrelation function (VACF):

        C(tau) = < v(t) . v(t+tau) > / < v(t) . v(t) >

    averaged over particles and time origins.

    Parameters
    ----------
    velocities : (T,N,D) array
    max_lag : int or None
    subtract_mean : bool
        If True, subtract the mean velocity over particles at each frame.
        Useful if there is residual bulk drift.
    dims : tuple
        Which coordinate components to include, e.g. (0,1) for xy only.

    Returns
    -------
    lags : (L,) int array
    vacf : (L,) float array
    counts : (L,) int array
    """
    v = np.array(velocities[..., dims], dtype=float)  # copy so we don't mutate
    T, N, D = v.shape

    if subtract_mean:
        # Use nanmean so that NaN-masked atoms (T1 jumps) don't poison the
        # mean for the whole frame — only the masked atoms are NaN, the rest
        # should still be mean-subtracted correctly.
        v = v - np.nanmean(v, axis=1, keepdims=True)

    if max_lag is None:
        max_lag = T - 1
    max_lag = min(max_lag, T - 1)

    vacf = np.zeros(max_lag + 1, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=int)

    for lag in range(max_lag + 1):
        v1 = v[:T - lag]        # (T-lag,N,D)
        v2 = v[lag:]            # (T-lag,N,D)
        dots = np.sum(v1 * v2, axis=-1)   # (T-lag,N) — may contain NaN
        vacf[lag] = np.nanmean(dots)
        counts[lag] = int(np.sum(~np.isnan(dots)))

    if np.isclose(vacf[0], 0.0):
        raise ValueError("VACF at lag 0 is zero; cannot normalize.")

    vacf /= vacf[0]
    return np.arange(max_lag + 1), vacf, counts


def per_particle_vacf(velocities, max_lag=None, subtract_mean=False, dims=(0, 1)):
    """
    Compute VACF for each particle separately, then return mean and std.

    Returns
    -------
    lags : (L,) int
    vacf_mean : (L,) float
    vacf_std : (L,) float
    """
    v = velocities[..., dims]
    T, N, D = v.shape

    if subtract_mean:
        v = v - v.mean(axis=1, keepdims=True)

    if max_lag is None:
        max_lag = T - 1
    max_lag = min(max_lag, T - 1)

    all_vacf = np.zeros((N, max_lag + 1), dtype=float)

    for n in range(N):
        for lag in range(max_lag + 1):
            v1 = v[:T - lag, n, :]
            v2 = v[lag:, n, :]
            dots = np.sum(v1 * v2, axis=-1)
            all_vacf[n, lag] = np.mean(dots)

        if not np.isclose(all_vacf[n, 0], 0.0):
            all_vacf[n] /= all_vacf[n, 0]

    return np.arange(max_lag + 1), np.mean(all_vacf, axis=0), np.std(all_vacf, axis=0)


def read_single_bond_localdump_frame(filename):
    """
    Read one bond-local dump file written as:

    ITEM: TIMESTEP
    ...
    ITEM: NUMBER OF ENTRIES
    ...
    ITEM: BOX BOUNDS ...
    ...
    ITEM: ENTRIES index atom1 atom2 tension

    Returns
    -------
    timestep : int
    bond_ids : (B,) int array
    atom1 : (B,) int array
    atom2 : (B,) int array
    tension : (B,) float array
    """
    filename = Path(filename)
    with open(filename, "r") as f:
        lines = [line.strip() for line in f]

    try:
        i_ts = lines.index("ITEM: TIMESTEP")
        timestep = int(lines[i_ts + 1])
    except ValueError:
        raise ValueError(f"Could not find 'ITEM: TIMESTEP' in {filename}")

    try:
        i_n = lines.index("ITEM: NUMBER OF ENTRIES")
        n_entries = int(lines[i_n + 1])
    except ValueError:
        raise ValueError(f"Could not find 'ITEM: NUMBER OF ENTRIES' in {filename}")

    entry_header_idx = None
    entry_cols = None
    for i, line in enumerate(lines):
        if line.startswith("ITEM: ENTRIES"):
            entry_header_idx = i
            entry_cols = line.split()[2:]   # after ITEM: ENTRIES
            break

    if entry_header_idx is None:
        raise ValueError(f"Could not find 'ITEM: ENTRIES ...' in {filename}")

    required = {"index", "atom1", "atom2", "tension"}
    if not required.issubset(set(entry_cols)):
        raise ValueError(
            f"{filename} is missing required entry columns. "
            f"Found {entry_cols}, need at least {sorted(required)}"
        )

    col_index = {name: k for k, name in enumerate(entry_cols)}
    entry_lines = lines[entry_header_idx + 1 : entry_header_idx + 1 + n_entries]

    if len(entry_lines) != n_entries:
        raise ValueError(
            f"{filename}: expected {n_entries} entries, found {len(entry_lines)}"
        )

    bond_ids = np.empty(n_entries, dtype=int)
    atom1 = np.empty(n_entries, dtype=int)
    atom2 = np.empty(n_entries, dtype=int)
    tension = np.empty(n_entries, dtype=float)

    for i, line in enumerate(entry_lines):
        parts = line.split()
        bond_ids[i] = int(parts[col_index["index"]])
        atom1[i] = int(parts[col_index["atom1"]])
        atom2[i] = int(parts[col_index["atom2"]])
        tension[i] = float(parts[col_index["tension"]])

    order = np.argsort(bond_ids)
    return timestep, bond_ids[order], atom1[order], atom2[order], tension[order]

def read_bond_sequence(folder, pattern="*.local", allow_topology_changes=False):
    """
    Read a sequence of bond-local dump files.

    Parameters
    ----------
    folder : str or Path
    pattern : str
        Example: '*.local'
    allow_topology_changes : bool
        If True, skip the check that bond atom-pairs are identical across
        frames.  Set this when T1 transitions are enabled: the bond *index*
        is stable but the node pair at that index may change after a flip.
        bond_pairs returned is from the first frame.

    Returns
    -------
    times : (T,) int array
    bond_ids : (B,) int array
    bond_pairs : (B,2) int array  — from the first frame
    tensions : (T,B) float array
    files : list[Path]
    """
    folder = Path(folder)
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {folder}")

    all_times = []
    all_tensions = []
    ref_bond_ids = None
    ref_pairs = None

    for file in files:
        timestep, bond_ids, atom1, atom2, tension = read_single_bond_localdump_frame(file)
        bond_pairs = np.column_stack([atom1, atom2])

        if ref_bond_ids is None:
            ref_bond_ids = bond_ids
            ref_pairs = bond_pairs
        else:
            if len(bond_ids) != len(ref_bond_ids) or not np.array_equal(bond_ids, ref_bond_ids):
                raise ValueError(
                    f"Bond IDs do not match across frames.\n"
                    f"Reference: {files[0]}\n"
                    f"Mismatch:  {file}"
                )
            if not allow_topology_changes and not np.array_equal(bond_pairs, ref_pairs):
                raise ValueError(
                    f"Bond atom pairs do not match across frames.\n"
                    f"Reference: {files[0]}\n"
                    f"Mismatch:  {file}\n"
                    f"(If T1 transitions are enabled, pass allow_topology_changes=True)"
                )

        all_times.append(timestep)
        all_tensions.append(tension)

    times = np.asarray(all_times, dtype=int)
    tensions = np.stack(all_tensions, axis=0)  # (T,B)

    return times, ref_bond_ids, ref_pairs, tensions, files

def compute_scalar_rates(values, dt=1.0, method="forward"):
    """
    Finite-difference time derivative of scalar time series.

    Parameters
    ----------
    values : (T,M) array
        T timesteps, M bonds (or any scalar DOF)
    dt : float
    method : str
        'forward' or 'central'

    Returns
    -------
    rates : array
        'forward' -> (T-1,M)
        'central' -> (T-2,M)
    """
    values = np.asarray(values, dtype=float)

    if method == "forward":
        return (values[1:] - values[:-1]) / dt
    elif method == "central":
        return (values[2:] - values[:-2]) / (2.0 * dt)
    else:
        raise ValueError("method must be 'forward' or 'central'")
        
def scalar_autocorrelation(values, max_lag=None, subtract_mean=False):
    """
    Compute normalized autocorrelation for scalar DOFs:

        C(lag) = < x(t) x(t+lag) > / < x(t)^2 >

    averaged over DOFs and time origins.

    Parameters
    ----------
    values : (T,M) array
        T timesteps, M scalar DOFs
    max_lag : int or None
    subtract_mean : bool
        If True, subtract mean across DOFs at each frame.

    Returns
    -------
    lags : (L,) int array
    acf : (L,) float array
    counts : (L,) int array
    """
    x = np.array(values, dtype=float)  # copy so NaN insertion doesn't mutate caller

    if subtract_mean:
        # nanmean so NaN-masked bonds don't poison the whole-frame mean
        x = x - np.nanmean(x, axis=1, keepdims=True)

    T, M = x.shape
    if max_lag is None:
        max_lag = T - 1
    max_lag = min(max_lag, T - 1)

    acf = np.zeros(max_lag + 1, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=int)

    for lag in range(max_lag + 1):
        x1 = x[:T - lag]   # (T-lag, M)
        x2 = x[lag:]       # (T-lag, M)
        vals = x1 * x2
        acf[lag] = np.nanmean(vals)
        counts[lag] = int(np.sum(~np.isnan(vals)))

    if np.isclose(acf[0], 0.0):
        raise ValueError("Autocorrelation at lag 0 is zero; cannot normalize.")

    acf /= acf[0]
    return np.arange(max_lag + 1), acf, counts


def mask_t1_tensions(tensions_seq, t1_events, traj, method="forward"):
    """
    NaN-out tension values at frames where a T1 occurred, for the bonds
    whose atom-pair changed (i.e. the flipped edge and its neighbours).

    Because bond *indices* are stable across T1s (the edge array keeps the
    same slot, just changes which node pair it connects), we can identify
    the affected bond index by comparing edge arrays between adjacent frames.

    Parameters
    ----------
    tensions_seq : (T, B) float array  — will be copied and NaNs inserted
    t1_events    : list of dicts with 'frame' and 'atom_ids' from simulate_atn_tension_noise
    traj         : list of ATNResult — same length as the stored frames
    method       : 'forward' — which frames to NaN (same logic as velocities)

    Returns
    -------
    tensions_masked : (T, B) array with NaN at T1-affected entries
    n_masked : int
    """
    tens = np.array(tensions_seq, dtype=float)
    n_masked = 0

    for event in t1_events:
        f = event["frame"]   # stored frame index

        # Find bond indices that changed between frame f-1 and frame f by
        # comparing the tension values: a newly-created bond has a tension
        # that differs substantially from the previous frame's value at the
        # same index (or the edge_to_triangles mapping changed).
        # Simplest proxy: NaN out the bond index whose tension changed most
        # at this frame (the flipped edge gets a new tension = p-q distance).
        # Also NaN any bond whose both endpoints are in the affected atom set.
        atom_ids = event["atom_ids"]  # 1-based triangle IDs (= junction IDs)

        if f < len(traj) and f - 1 >= 0:
            res_before = traj[f - 1]
            res_after  = traj[f]
            # Bond index whose edge changed: compare edge arrays
            edges_before = res_before.edges
            edges_after  = res_after.edges
            if edges_before.shape == edges_after.shape:
                changed_bond_idx = np.where(
                    np.any(edges_before != edges_after, axis=1)
                )[0]
            else:
                changed_bond_idx = np.array([], dtype=int)

            # Also include bonds connecting any two affected junctions
            # (bonds between tid0/tid1 and their neighbours).
            e2t = res_after.edge_to_triangles
            extra = []
            for bond_idx, (u, v) in enumerate(res_after.edges):
                tids = e2t.get(tuple(sorted((int(u), int(v)))), [])
                if any((tid + 1) in atom_ids for tid in tids):
                    extra.append(bond_idx)

            all_bad = set(changed_bond_idx.tolist()) | set(extra)

            # With forward differences: a T1 at frame f contaminates frame f-1
            bad_t_frame = f - 1 if method == "forward" else f - 2
            if 0 <= bad_t_frame < tens.shape[0]:
                for bi in all_bad:
                    if bi < tens.shape[1]:
                        tens[bad_t_frame, bi] = np.nan
                        n_masked += 1

    return tens, n_masked

def main():
    # ---- EDIT THESE ----
    folder = "simulation/atn_frames"
    pattern = "*.data"
    dt = 1.0
    velocity_method = "forward"
    max_lag = 50
    subtract_mean = False
    # --------------------

    times, ids, positions, files = read_lammps_data_sequence(folder, pattern=pattern)
    print(f"Read {len(files)} frames, {len(ids)} particles")

    velocities = compute_velocities(positions, dt=dt, method=velocity_method)
    print("positions shape:", positions.shape)
    print("velocities shape:", velocities.shape)

    lags, vacf, counts = velocity_autocorrelation(
        velocities,
        max_lag=max_lag,
        subtract_mean=subtract_mean,
        dims=(0, 1),
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    plot_vacf(lags, vacf, dt=dt, ax=ax, label="mean VACF")
    ax.set_title("Velocity autocorrelation")
    plt.tight_layout()
    plt.show()

    # Optional: per-particle average and spread
    lags2, vacf_mean, vacf_std = per_particle_vacf(
        velocities,
        max_lag=max_lag,
        subtract_mean=subtract_mean,
        dims=(0, 1),
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lags2 * dt, vacf_mean, label="particle-mean VACF")
    ax.fill_between(
        lags2 * dt,
        vacf_mean - vacf_std,
        vacf_mean + vacf_std,
        alpha=0.25
    )
    ax.axhline(0.0, lw=1)
    ax.set_xlabel("lag time")
    ax.set_ylabel("VACF")
    ax.set_title("Per-particle VACF mean ± std")
    ax.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()