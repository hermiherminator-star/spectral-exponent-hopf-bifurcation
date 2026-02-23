"""
Phase Portrait Analysis for the Time-Symmetric Resonance Model v2.

Creates publication-quality phase portraits with vector fields,
nullclines, fixpoints, trajectories, and separatrices.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Optional, Tuple, List, Dict

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints, Fixpoint


# =============================================================================
# VECTOR FIELD COMPUTATION
# =============================================================================

def compute_2d_vectorfield(model: ResonanceModelV2,
                           dim0: int = 0, dim1: int = 1,
                           range0: Tuple[float, float] = (-2, 2),
                           range1: Tuple[float, float] = (-2, 2),
                           n_grid: int = 25,
                           base_C: Optional[np.ndarray] = None) -> Dict:
    """
    Compute the 2D vector field by varying two dimensions of C.

    Other dimensions are held at base_C values (default: C_0).

    Returns:
        Dict with 'grid0', 'grid1', 'U', 'V', 'speed'
    """
    grid0 = np.linspace(*range0, n_grid)
    grid1 = np.linspace(*range1, n_grid)

    if base_C is None:
        base_C = model.C_0.copy()

    U = np.zeros((n_grid, n_grid))
    V = np.zeros((n_grid, n_grid))

    for i, c0 in enumerate(grid0):
        for j, c1 in enumerate(grid1):
            C = base_C.copy()
            C[dim0] = c0
            C[dim1] = c1
            dC = model.compute_dC_dt(C, deterministic=True)
            U[i, j] = dC[dim0]
            V[i, j] = dC[dim1]

    speed = np.sqrt(U ** 2 + V ** 2)
    return {
        'grid0': grid0,
        'grid1': grid1,
        'U': U,
        'V': V,
        'speed': speed,
    }


# =============================================================================
# NULLCLINE COMPUTATION
# =============================================================================

def compute_nullclines(model: ResonanceModelV2,
                       dim0: int = 0, dim1: int = 1,
                       range0: Tuple[float, float] = (-2, 2),
                       range1: Tuple[float, float] = (-2, 2),
                       n_grid: int = 100,
                       base_C: Optional[np.ndarray] = None) -> Dict:
    """
    Compute nullclines: curves where dC_dim0/dt = 0 or dC_dim1/dt = 0.
    Uses contour finding on a fine grid.
    """
    grid0 = np.linspace(*range0, n_grid)
    grid1 = np.linspace(*range1, n_grid)

    if base_C is None:
        base_C = model.C_0.copy()

    F0 = np.zeros((n_grid, n_grid))  # dC_dim0/dt
    F1 = np.zeros((n_grid, n_grid))  # dC_dim1/dt

    for i, c0 in enumerate(grid0):
        for j, c1 in enumerate(grid1):
            C = base_C.copy()
            C[dim0] = c0
            C[dim1] = c1
            dC = model.compute_dC_dt(C, deterministic=True)
            F0[i, j] = dC[dim0]
            F1[i, j] = dC[dim1]

    return {
        'grid0': grid0,
        'grid1': grid1,
        'F0': F0,  # dC_0/dt values
        'F1': F1,  # dC_1/dt values
    }


# =============================================================================
# TRAJECTORY INTEGRATION
# =============================================================================

def integrate_trajectory(model: ResonanceModelV2,
                         C_init: np.ndarray,
                         n_steps: int = 500) -> np.ndarray:
    """
    Integrate a trajectory from initial condition using RK4.
    Returns trajectory array of shape (n_steps+1, n_neurons).
    """
    trajectory = [C_init.copy()]
    C = C_init.copy()
    dt = model.params.dt

    for _ in range(n_steps):
        k1 = model.compute_dC_dt(C, deterministic=True)
        k2 = model.compute_dC_dt(C + 0.5 * dt * k1, deterministic=True)
        k3 = model.compute_dC_dt(C + 0.5 * dt * k2, deterministic=True)
        k4 = model.compute_dC_dt(C + dt * k3, deterministic=True)
        C = C + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        trajectory.append(C.copy())

    return np.array(trajectory)


# =============================================================================
# PHASE PORTRAIT PLOTTING
# =============================================================================

def plot_phase_portrait(model: ResonanceModelV2,
                        dim0: int = 0, dim1: int = 1,
                        range0: Tuple[float, float] = (-2, 2),
                        range1: Tuple[float, float] = (-2, 2),
                        n_trajectories: int = 12,
                        n_steps: int = 500,
                        show_nullclines: bool = True,
                        show_fixpoints: bool = True,
                        title: Optional[str] = None,
                        save_path: Optional[str] = None):
    """
    Complete phase portrait with vector field, nullclines, fixpoints,
    and trajectories.
    """
    fig, ax = plt.subplots(figsize=(10, 9))

    # Vector field
    vf = compute_2d_vectorfield(
        model, dim0, dim1, range0, range1, n_grid=20
    )
    speed_norm = vf['speed'] / (np.max(vf['speed']) + 1e-10)

    ax.streamplot(
        vf['grid0'], vf['grid1'],
        vf['U'].T, vf['V'].T,
        color=speed_norm.T, cmap='Blues',
        density=1.5, linewidth=0.8, arrowsize=1.2
    )

    # Nullclines
    if show_nullclines:
        nc = compute_nullclines(model, dim0, dim1, range0, range1, n_grid=80)
        ax.contour(nc['grid0'], nc['grid1'], nc['F0'].T,
                   levels=[0], colors='red', linewidths=2,
                   linestyles='--')
        ax.contour(nc['grid0'], nc['grid1'], nc['F1'].T,
                   levels=[0], colors='green', linewidths=2,
                   linestyles='--')

        # Legend entries for nullclines
        ax.plot([], [], 'r--', linewidth=2, label=f'dC_{dim0}/dt = 0')
        ax.plot([], [], 'g--', linewidth=2, label=f'dC_{dim1}/dt = 0')

    # Fixpoints
    if show_fixpoints:
        fps = find_fixpoints(model, n_initial_guesses=50)
        for fp in fps:
            c0 = fp.C_star[dim0]
            c1 = fp.C_star[dim1]
            if range0[0] <= c0 <= range0[1] and range1[0] <= c1 <= range1[1]:
                is_stable = np.all(np.real(fp.eigenvalues) < 0)
                marker = 'o' if is_stable else 'x'
                color = 'black' if is_stable else 'red'
                size = 150 if is_stable else 120
                ax.scatter(c0, c1, s=size, c=color, marker=marker,
                           zorder=10, linewidths=2)

    # Trajectories from random initial conditions
    for _ in range(n_trajectories):
        C_init = model.C_0.copy()
        C_init[dim0] = np.random.uniform(*range0)
        C_init[dim1] = np.random.uniform(*range1)

        traj = integrate_trajectory(model, C_init, n_steps)
        ax.plot(traj[:, dim0], traj[:, dim1],
                'k-', alpha=0.3, linewidth=0.7)
        ax.scatter(traj[0, dim0], traj[0, dim1],
                   s=20, c='green', zorder=5, alpha=0.5)
        ax.scatter(traj[-1, dim0], traj[-1, dim1],
                   s=20, c='red', zorder=5, alpha=0.5)

    ax.set_xlabel(f'C_{dim0}', fontsize=13)
    ax.set_ylabel(f'C_{dim1}', fontsize=13)
    ax.set_xlim(range0)
    ax.set_ylim(range1)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.2)

    if title:
        ax.set_title(title, fontsize=14)
    else:
        p = model.params
        ax.set_title(
            f'Phase Portrait: lambda_1={p.lambda_1}, lambda_2={p.lambda_2}, '
            f'lambda_c={p.lambda_coupling}',
            fontsize=13
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# PHASE PORTRAIT GALLERY (3x3 over parameter space)
# =============================================================================

def plot_phase_portrait_gallery(base_params: ModelParameters,
                                lambda1_values: List[float],
                                lambda2_values: List[float],
                                dim0: int = 0, dim1: int = 1,
                                value_range: Tuple[float, float] = (-2, 2),
                                save_path: Optional[str] = None):
    """
    Create a grid of phase portraits across parameter values.
    """
    n_rows = len(lambda2_values)
    n_cols = len(lambda1_values)

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(5 * n_cols, 5 * n_rows))

    for i, l2 in enumerate(reversed(lambda2_values)):  # Reverse for natural y-axis
        for j, l1 in enumerate(lambda1_values):
            ax = axes[i, j] if n_rows > 1 else axes[j]

            params = ModelParameters(
                n_neurons=base_params.n_neurons,
                memory_window=base_params.memory_window,
                future_window=base_params.future_window,
                dt=base_params.dt,
                lambda_1=l1, lambda_2=l2,
                lambda_3=base_params.lambda_3,
                lambda_coupling=base_params.lambda_coupling,
                noise_strength=0.0,
                sigma_g=base_params.sigma_g,
                sigma_f=base_params.sigma_f,
                seed=base_params.seed,
            )
            model = ResonanceModelV2(params)

            # Vector field
            vf = compute_2d_vectorfield(
                model, dim0, dim1, value_range, value_range, n_grid=15
            )
            speed_norm = vf['speed'] / (np.max(vf['speed']) + 1e-10)
            ax.streamplot(
                vf['grid0'], vf['grid1'],
                vf['U'].T, vf['V'].T,
                color=speed_norm.T, cmap='Blues',
                density=1.2, linewidth=0.6, arrowsize=0.8
            )

            # Fixpoints
            fps = find_fixpoints(model, n_initial_guesses=30)
            for fp in fps:
                c0, c1 = fp.C_star[dim0], fp.C_star[dim1]
                if value_range[0] <= c0 <= value_range[1] and \
                   value_range[0] <= c1 <= value_range[1]:
                    is_stable = np.all(np.real(fp.eigenvalues) < 0)
                    ax.scatter(c0, c1,
                               s=80, c='black' if is_stable else 'red',
                               marker='o' if is_stable else 'x',
                               zorder=10, linewidths=2)

            # 3 trajectories
            for _ in range(3):
                C_init = model.C_0.copy()
                C_init[dim0] = np.random.uniform(*value_range)
                C_init[dim1] = np.random.uniform(*value_range)
                traj = integrate_trajectory(model, C_init, 300)
                ax.plot(traj[:, dim0], traj[:, dim1],
                        'k-', alpha=0.3, linewidth=0.5)

            ax.set_xlim(value_range)
            ax.set_ylim(value_range)
            ax.set_title(f'l1={l1:.1f}, l2={l2:.1f}', fontsize=10)
            ax.grid(True, alpha=0.2)

            if i == n_rows - 1:
                ax.set_xlabel(f'C_{dim0}', fontsize=10)
            if j == 0:
                ax.set_ylabel(f'C_{dim1}', fontsize=10)

    plt.suptitle('Phase Portrait Gallery: Varying (lambda_1, lambda_2)',
                 fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# ATTRACTOR DIMENSION (Grassberger-Procaccia)
# =============================================================================

def correlation_dimension(trajectory: np.ndarray,
                          r_range: Optional[np.ndarray] = None,
                          max_points: int = 2000,
                          theiler_window: int = 10,
                          n_bootstrap: int = 0) -> Dict:
    """
    Estimate the correlation dimension of an attractor using the
    Grassberger-Procaccia algorithm with Theiler window.

    Improvements over basic version:
    1. Theiler window: excludes temporally close pairs (avoids autocorrelation bias)
    2. More data points (default 2000)
    3. Automatic scaling region detection via derivative analysis
    4. Optional bootstrap confidence interval

    Args:
        trajectory: Shape (n_steps, n_dims)
        r_range: Distance values to test
        max_points: Max number of points to use (subsampling)
        theiler_window: Minimum temporal separation between pairs
        n_bootstrap: Number of bootstrap resamples (0 = no CI)
    Returns:
        Dict with 'dimension', 'log_r', 'log_C_r', 'fit_slope',
              'dimension_ci' (if bootstrap)
    """
    # Subsample if needed
    if len(trajectory) > max_points:
        indices = np.linspace(0, len(trajectory) - 1, max_points, dtype=int)
        traj = trajectory[indices]
    else:
        traj = trajectory

    N = len(traj)

    # Compute pairwise distances with Theiler window
    dists = []
    for i in range(N):
        for j in range(i + theiler_window, N):
            dists.append(np.linalg.norm(traj[i] - traj[j]))
    dists = np.array(dists)

    if len(dists) == 0:
        return {'dimension': 0, 'log_r': [], 'log_C_r': [], 'fit_slope': 0}

    N_pairs = len(dists)

    # Default r range (use wider percentile range)
    if r_range is None:
        r_min = np.percentile(dists, 2)
        r_max = np.percentile(dists, 98)
        if r_min < 1e-10:
            r_min = 1e-10
        r_range = np.logspace(np.log10(r_min), np.log10(r_max), 40)

    # Correlation integral
    C_r = np.array([np.sum(dists < r) / N_pairs for r in r_range])

    # Filter out zeros for log
    valid = C_r > 0
    if np.sum(valid) < 5:
        return {'dimension': 0, 'log_r': [], 'log_C_r': [], 'fit_slope': 0}

    log_r = np.log(r_range[valid])
    log_C_r = np.log(C_r[valid])

    # Automatic scaling region: find where local slope is most constant
    # Compute local slopes via central differences
    if len(log_r) >= 5:
        local_slopes = np.gradient(log_C_r, log_r)
        # Find the region with minimum slope variance (most linear)
        window = max(5, len(log_r) // 4)
        best_start = 0
        best_var = np.inf
        for start in range(len(local_slopes) - window):
            var = np.var(local_slopes[start:start + window])
            if var < best_var:
                best_var = var
                best_start = start
        scaling_slice = slice(best_start, best_start + window)
        coeffs = np.polyfit(log_r[scaling_slice], log_C_r[scaling_slice], 1)
    else:
        coeffs = np.polyfit(log_r, log_C_r, 1)
        scaling_slice = slice(None)

    dimension = coeffs[0]

    result = {
        'dimension': dimension,
        'log_r': log_r,
        'log_C_r': log_C_r,
        'fit_slope': coeffs[0],
        'fit_intercept': coeffs[1],
        'n_pairs': N_pairs,
        'theiler_window': theiler_window,
    }

    # Bootstrap confidence interval
    if n_bootstrap > 0:
        boot_dims = []
        for _ in range(n_bootstrap):
            boot_idx = np.random.choice(len(dists), size=len(dists), replace=True)
            boot_dists = dists[boot_idx]
            boot_Cr = np.array([np.sum(boot_dists < r) / len(boot_dists) for r in r_range])
            boot_valid = boot_Cr > 0
            if np.sum(boot_valid) >= 5:
                bl_r = np.log(r_range[boot_valid])
                bl_Cr = np.log(boot_Cr[boot_valid])
                bc = np.polyfit(bl_r, bl_Cr, 1)
                boot_dims.append(bc[0])
        if boot_dims:
            result['dimension_ci'] = (np.percentile(boot_dims, 2.5),
                                      np.percentile(boot_dims, 97.5))
            result['dimension_std'] = np.std(boot_dims)

    return result


# =============================================================================
# POWER SPECTRUM ANALYSIS
# =============================================================================

def power_spectrum(signal: np.ndarray, dt: float = 0.01) -> Dict:
    """
    Compute the power spectral density of a 1D signal using FFT.

    Args:
        signal: 1D time series
        dt: Sampling interval
    Returns:
        Dict with 'frequencies', 'psd', 'dominant_freq', 'dominant_period'
    """
    N = len(signal)
    # Remove mean
    signal_centered = signal - np.mean(signal)

    # FFT
    fft_vals = np.fft.rfft(signal_centered)
    psd = (np.abs(fft_vals) ** 2) / N
    freqs = np.fft.rfftfreq(N, d=dt)

    # Dominant frequency (excluding DC)
    if len(psd) > 1:
        dominant_idx = np.argmax(psd[1:]) + 1
        dominant_freq = freqs[dominant_idx]
        dominant_period = 1.0 / dominant_freq if dominant_freq > 0 else np.inf
    else:
        dominant_freq = 0.0
        dominant_period = np.inf

    return {
        'frequencies': freqs,
        'psd': psd,
        'dominant_freq': dominant_freq,
        'dominant_period': dominant_period,
    }


def power_spectrum_multivariate(C_trajectory: np.ndarray,
                                 dt: float = 0.01) -> Dict:
    """
    Compute power spectra for all neuron channels and their mean.

    Args:
        C_trajectory: Shape (n_steps, n_neurons)
        dt: Sampling interval
    Returns:
        Dict with 'frequencies', 'psd_per_neuron', 'psd_mean',
              'dominant_freq', 'dominant_period'
    """
    n_neurons = C_trajectory.shape[1]
    spectra = []
    for k in range(n_neurons):
        sp = power_spectrum(C_trajectory[:, k], dt)
        spectra.append(sp['psd'])

    psd_all = np.array(spectra)
    psd_mean = np.mean(psd_all, axis=0)
    freqs = power_spectrum(C_trajectory[:, 0], dt)['frequencies']

    dominant_idx = np.argmax(psd_mean[1:]) + 1
    dominant_freq = freqs[dominant_idx]
    dominant_period = 1.0 / dominant_freq if dominant_freq > 0 else np.inf

    return {
        'frequencies': freqs,
        'psd_per_neuron': psd_all,
        'psd_mean': psd_mean,
        'dominant_freq': dominant_freq,
        'dominant_period': dominant_period,
    }


# =============================================================================
# POINCARE SECTION
# =============================================================================

def poincare_section(trajectory: np.ndarray,
                     section_dim: int = 0,
                     section_value: float = 0.0,
                     direction: str = 'positive') -> Dict:
    """
    Compute Poincare section crossings.

    Finds points where the trajectory crosses the hyperplane
    C[section_dim] = section_value in the specified direction.

    Args:
        trajectory: Shape (n_steps, n_dims)
        section_dim: Dimension defining the hyperplane
        section_value: Value of the hyperplane
        direction: 'positive' (increasing) or 'negative' (decreasing) or 'both'
    Returns:
        Dict with 'crossings' (array of crossing points),
              'times' (indices of crossings)
    """
    values = trajectory[:, section_dim]
    shifted = values - section_value

    crossings = []
    crossing_times = []

    for i in range(len(shifted) - 1):
        crosses = False
        if direction == 'positive':
            crosses = shifted[i] < 0 and shifted[i + 1] >= 0
        elif direction == 'negative':
            crosses = shifted[i] >= 0 and shifted[i + 1] < 0
        elif direction == 'both':
            crosses = shifted[i] * shifted[i + 1] < 0

        if crosses:
            # Linear interpolation for precise crossing point
            t_frac = abs(shifted[i]) / (abs(shifted[i]) + abs(shifted[i + 1]))
            crossing_point = trajectory[i] + t_frac * (trajectory[i + 1] - trajectory[i])
            crossings.append(crossing_point)
            crossing_times.append(i + t_frac)

    return {
        'crossings': np.array(crossings) if crossings else np.empty((0, trajectory.shape[1])),
        'times': np.array(crossing_times),
        'n_crossings': len(crossings),
        'section_dim': section_dim,
        'section_value': section_value,
    }


# =============================================================================
# RECURRENCE PLOT
# =============================================================================

def compute_recurrence_matrix(trajectory: np.ndarray,
                              threshold: Optional[float] = None) -> np.ndarray:
    """
    Compute recurrence matrix: R[i,j] = 1 if ||x(i) - x(j)|| < threshold.
    """
    N = len(trajectory)
    dists = np.zeros((N, N))
    for i in range(N):
        dists[i] = np.linalg.norm(trajectory - trajectory[i], axis=1)

    if threshold is None:
        threshold = np.percentile(dists[dists > 0], 10)

    return (dists < threshold).astype(float)


def plot_recurrence(trajectory: np.ndarray,
                    threshold: Optional[float] = None,
                    title: str = 'Recurrence Plot',
                    save_path: Optional[str] = None):
    """Plot a recurrence plot."""
    R = compute_recurrence_matrix(trajectory, threshold)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(R, cmap='binary', origin='lower', aspect='equal')
    ax.set_xlabel('Time step i')
    ax.set_ylabel('Time step j')
    ax.set_title(title)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import os
    output_dir = os.path.dirname(os.path.abspath(__file__))

    print("Phase Portrait Analysis for Resonance Model v2")
    print("=" * 50)

    base_params = ModelParameters(n_neurons=5, seed=42)

    # Single phase portrait (default params)
    print("\n[1] Single phase portrait...")
    model = ResonanceModelV2(base_params)
    plot_phase_portrait(
        model, dim0=0, dim1=1,
        range0=(-2, 2), range1=(-2, 2),
        n_trajectories=15, n_steps=500,
        save_path=os.path.join(output_dir, 'V2_phase_portrait.png')
    )

    # Phase portrait gallery
    print("\n[2] Phase portrait gallery (3x3)...")
    plot_phase_portrait_gallery(
        base_params,
        lambda1_values=[0.2, 0.5, 1.0],
        lambda2_values=[0.2, 0.5, 1.0],
        dim0=0, dim1=1,
        value_range=(-2, 2),
        save_path=os.path.join(output_dir, 'V2_phase_gallery.png')
    )

    # Attractor dimension
    print("\n[3] Attractor dimension estimation...")
    model = ResonanceModelV2(base_params)
    model.run_simulation(2000, method='rk4')
    h = model.get_history_arrays()
    traj = h['C'][500:]  # Discard transient

    dim_result = correlation_dimension(traj)
    print(f"  Correlation dimension: {dim_result['dimension']:.3f}")
    print(f"  (0 = fixpoint, 1 = limit cycle, >2 = strange attractor)")

    # Recurrence plot
    print("\n[4] Recurrence plot...")
    plot_recurrence(
        traj[:500],
        title='Recurrence Plot (n=5 neurons)',
        save_path=os.path.join(output_dir, 'V2_recurrence.png')
    )

    print("\nDone.")
