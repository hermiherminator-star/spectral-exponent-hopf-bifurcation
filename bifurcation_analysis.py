"""
Bifurcation Analysis for the Time-Symmetric Resonance Model v2.

Creates publication-quality bifurcation diagrams showing how the
qualitative behavior of the system changes with parameters.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints, Fixpoint
from stability_analysis import (
    track_eigenvalues, detect_hopf_bifurcations,
    detect_saddle_node_bifurcations, EigenvalueRecord
)


# =============================================================================
# 1D BIFURCATION DIAGRAM
# =============================================================================

def compute_1d_bifurcation(base_params: ModelParameters,
                           param_name: str,
                           param_range: np.ndarray,
                           observable: str = 'norm_C',
                           n_guesses: int = 50) -> Dict:
    """
    Compute a 1D bifurcation diagram: fixpoint values vs. parameter.

    Args:
        base_params: Base parameters
        param_name: Parameter to sweep
        param_range: Values to sweep
        observable: What to plot ('norm_C', 'coherence', 'M_mag', 'I_mag')
        n_guesses: Number of initial guesses per parameter value
    Returns:
        Dict with bifurcation data
    """
    branches = {
        'param': [],
        'observable': [],
        'stable': [],
        'classification': [],
        'eigenvalues': [],
    }

    for val in param_range:
        params_dict = {
            'n_neurons': base_params.n_neurons,
            'memory_window': base_params.memory_window,
            'future_window': base_params.future_window,
            'dt': base_params.dt,
            'lambda_1': base_params.lambda_1,
            'lambda_2': base_params.lambda_2,
            'lambda_3': base_params.lambda_3,
            'lambda_coupling': base_params.lambda_coupling,
            'noise_strength': 0.0,
            'sigma_g': base_params.sigma_g,
            'sigma_f': base_params.sigma_f,
            'seed': base_params.seed,
        }
        params_dict[param_name] = val
        params = ModelParameters(**params_dict)
        model = ResonanceModelV2(params)

        fps = find_fixpoints(model, n_initial_guesses=n_guesses)

        for fp in fps:
            if observable == 'norm_C':
                obs_val = np.linalg.norm(fp.C_star)
            elif observable == 'coherence':
                obs_val = fp.A
            elif observable == 'M_mag':
                obs_val = abs(fp.M)
            elif observable == 'I_mag':
                obs_val = abs(fp.I)
            else:
                obs_val = np.linalg.norm(fp.C_star)

            is_stable = np.all(np.real(fp.eigenvalues) < 0)

            branches['param'].append(val)
            branches['observable'].append(obs_val)
            branches['stable'].append(is_stable)
            branches['classification'].append(fp.classification)
            branches['eigenvalues'].append(fp.eigenvalues)

    return branches


def plot_1d_bifurcation(branches: Dict, param_name: str, observable_name: str,
                        hopf_points: Optional[List] = None,
                        save_path: Optional[str] = None):
    """
    Plot a 1D bifurcation diagram with stable/unstable branches.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), height_ratios=[3, 1])

    params = np.array(branches['param'])
    obs = np.array(branches['observable'])
    stable = np.array(branches['stable'])
    classifications = branches['classification']

    # Top panel: Bifurcation diagram
    ax = axes[0]

    # Plot stable branches (solid)
    mask_stable = stable
    ax.scatter(params[mask_stable], obs[mask_stable],
               c='blue', s=15, label='Stable', zorder=3)

    # Plot unstable branches (hollow)
    mask_unstable = ~stable
    ax.scatter(params[mask_unstable], obs[mask_unstable],
               c='red', s=15, marker='x', label='Unstable', zorder=3, alpha=0.7)

    # Mark Hopf bifurcation points
    if hopf_points:
        for hp in hopf_points:
            ax.axvline(hp.param_value, color='green', linestyle='--',
                       alpha=0.7, label=f'Hopf @ {hp.param_value:.3f}')

    ax.set_xlabel(param_name, fontsize=13)
    ax.set_ylabel(observable_name, fontsize=13)
    ax.set_title('Bifurcation Diagram', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Bottom panel: Max real eigenvalue
    ax2 = axes[1]
    for i, eigs in enumerate(branches['eigenvalues']):
        max_re = np.max(np.real(eigs))
        color = 'blue' if max_re < 0 else 'red'
        ax2.scatter(params[i], max_re, c=color, s=10)

    ax2.axhline(0, color='black', linewidth=1, linestyle='-')
    ax2.set_xlabel(param_name, fontsize=13)
    ax2.set_ylabel('Max Re(eigenvalue)', fontsize=13)
    ax2.set_title('Stability Indicator', fontsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# 2D BIFURCATION MAP
# =============================================================================

def compute_2d_bifurcation_map(base_params: ModelParameters,
                               lambda1_range: np.ndarray,
                               lambda2_range: np.ndarray,
                               n_guesses: int = 30) -> Dict:
    """
    Compute 2D map of bifurcation structure over (lambda_1, lambda_2).
    """
    n1 = len(lambda1_range)
    n2 = len(lambda2_range)

    n_fixpoints = np.zeros((n1, n2), dtype=int)
    max_real_eig = np.full((n1, n2), np.nan)
    coherence = np.full((n1, n2), np.nan)
    has_oscillation = np.zeros((n1, n2), dtype=bool)
    classification_map = np.full((n1, n2), '', dtype=object)

    for i, l1 in enumerate(lambda1_range):
        for j, l2 in enumerate(lambda2_range):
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
            fps = find_fixpoints(model, n_initial_guesses=n_guesses)

            n_fixpoints[i, j] = len(fps)
            if fps:
                best = min(fps, key=lambda f: np.max(np.real(f.eigenvalues)))
                max_real_eig[i, j] = np.max(np.real(best.eigenvalues))
                coherence[i, j] = best.A
                has_oscillation[i, j] = np.any(
                    np.abs(np.imag(best.eigenvalues)) > 1e-6
                )
                classification_map[i, j] = best.classification

    return {
        'lambda1_range': lambda1_range,
        'lambda2_range': lambda2_range,
        'n_fixpoints': n_fixpoints,
        'max_real_eig': max_real_eig,
        'coherence': coherence,
        'has_oscillation': has_oscillation,
        'classification': classification_map,
    }


def plot_2d_bifurcation_map(data: Dict, save_path: Optional[str] = None):
    """
    Plot 2D bifurcation map: 4-panel figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    l1 = data['lambda1_range']
    l2 = data['lambda2_range']

    # Panel 1: Number of fixpoints
    ax = axes[0, 0]
    im = ax.pcolormesh(l1, l2, data['n_fixpoints'].T, cmap='YlOrRd')
    plt.colorbar(im, ax=ax, label='Number of fixpoints')
    ax.set_xlabel('lambda_1 (memory)')
    ax.set_ylabel('lambda_2 (future)')
    ax.set_title('Fixpoint Count')

    # Panel 2: Max real eigenvalue (stability)
    ax = axes[0, 1]
    vmax = np.nanmax(np.abs(data['max_real_eig']))
    im = ax.pcolormesh(l1, l2, data['max_real_eig'].T,
                        cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label='Max Re(eigenvalue)')
    ax.set_xlabel('lambda_1 (memory)')
    ax.set_ylabel('lambda_2 (future)')
    ax.set_title('Stability (blue=stable, red=unstable)')

    # Panel 3: Coherence at fixpoint
    ax = axes[1, 0]
    im = ax.pcolormesh(l1, l2, data['coherence'].T, cmap='viridis')
    plt.colorbar(im, ax=ax, label='Coherence A(C*)')
    ax.set_xlabel('lambda_1 (memory)')
    ax.set_ylabel('lambda_2 (future)')
    ax.set_title('Coherence at Equilibrium')

    # Panel 4: Oscillation presence
    ax = axes[1, 1]
    im = ax.pcolormesh(l1, l2, data['has_oscillation'].T.astype(float),
                        cmap='coolwarm')
    plt.colorbar(im, ax=ax, label='Has oscillation')
    ax.set_xlabel('lambda_1 (memory)')
    ax.set_ylabel('lambda_2 (future)')
    ax.set_title('Oscillatory Dynamics')

    plt.suptitle('Bifurcation Analysis: Parameter Space (lambda_1, lambda_2)',
                 fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# EIGENVALUE TRAJECTORY PLOT
# =============================================================================

def plot_eigenvalue_trajectories(records: List[EigenvalueRecord],
                                 param_name: str,
                                 save_path: Optional[str] = None):
    """
    Plot eigenvalue trajectories in the complex plane as parameter varies.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Eigenvalues in complex plane, colored by parameter
    ax = axes[0]
    all_real = []
    all_imag = []
    all_params = []

    for r in records:
        for eig in r.eigenvalues:
            all_real.append(np.real(eig))
            all_imag.append(np.imag(eig))
            all_params.append(r.param_value)

    scatter = ax.scatter(all_real, all_imag, c=all_params, cmap='viridis',
                         s=10, alpha=0.7)
    plt.colorbar(scatter, ax=ax, label=param_name)
    ax.axvline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
    ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('Re(eigenvalue)')
    ax.set_ylabel('Im(eigenvalue)')
    ax.set_title('Eigenvalue Spectrum in Complex Plane')
    ax.grid(True, alpha=0.3)

    # Right: Max real part vs parameter
    ax = axes[1]
    param_vals = sorted(set(r.param_value for r in records))
    for pval in param_vals:
        recs = [r for r in records if r.param_value == pval]
        for r in recs:
            max_re = np.max(np.real(r.eigenvalues))
            color = 'blue' if max_re < 0 else 'red'
            ax.scatter(pval, max_re, c=color, s=20)

    ax.axhline(0, color='black', linewidth=1)
    ax.set_xlabel(param_name)
    ax.set_ylabel('Max Re(eigenvalue)')
    ax.set_title('Stability Transition')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =============================================================================
# HOPF NORMAL FORM ANALYSIS
# =============================================================================

def hopf_normal_form(model: ResonanceModelV2,
                     C_star: np.ndarray,
                     eigenvalues: np.ndarray,
                     delta: float = 1e-5) -> Dict:
    """
    Compute the first Lyapunov coefficient l1 at a Hopf bifurcation point.

    l1 < 0: supercritical Hopf (stable limit cycle, smooth transition)
    l1 > 0: subcritical Hopf (unstable limit cycle, hysteresis)

    Uses numerical computation of second and third derivatives of
    the vector field at the fixpoint via finite differences.

    Algorithm:
        1. Find the critical eigenvalue pair (closest to imaginary axis)
        2. Compute left/right eigenvectors
        3. Numerically evaluate multilinear forms B(q,q), B(q,q_bar), C(q,q,q_bar)
        4. Compute l1 from the normal form formula

    Args:
        model: ResonanceModel instance
        C_star: Fixpoint location
        eigenvalues: Eigenvalues at the fixpoint
        delta: Finite difference step
    Returns:
        Dict with 'l1' (first Lyapunov coefficient), 'type', 'omega', etc.
    """
    from fixpoint_analysis import compute_jacobian

    n = len(C_star)

    # Find the critical eigenvalue pair (complex with smallest |Re|)
    complex_mask = np.abs(np.imag(eigenvalues)) > 1e-8
    if not np.any(complex_mask):
        return {'l1': 0.0, 'type': 'no_oscillation', 'omega': 0.0}

    complex_eigs = eigenvalues[complex_mask]
    abs_real = np.abs(np.real(complex_eigs))
    critical_idx = np.argmin(abs_real)
    lambda_c = complex_eigs[critical_idx]
    omega = float(np.abs(np.imag(lambda_c)))

    # Jacobian at fixpoint
    J = compute_jacobian(model, C_star)

    # Right eigenvector q: J @ q = lambda_c * q
    from numpy.linalg import eig
    eigvals, eigvecs = eig(J)
    # Find eigenvector corresponding to lambda_c
    diffs = np.abs(eigvals - lambda_c)
    q_idx = np.argmin(diffs)
    q = eigvecs[:, q_idx]
    q = q / np.linalg.norm(q)  # Normalize

    # Left eigenvector p: p @ J = lambda_c * p (i.e., J^T @ p = conj(lambda_c) * p)
    eigvals_T, eigvecs_T = eig(J.T)
    diffs_T = np.abs(eigvals_T - np.conj(lambda_c))
    p_idx = np.argmin(diffs_T)
    p = eigvecs_T[:, p_idx]
    # Normalize so that <p, q> = 1
    pq = np.dot(np.conj(p), q)
    p = p / np.conj(pq)

    # Define vector field
    def F(C):
        return model.compute_dC_dt(C, deterministic=True)

    # Compute bilinear form B(x, y) = D^2F(C*)[x, y] via finite differences
    def B(x, y):
        """Second derivative: B(x,y) = (F(C*+d*x+d*y) - F(C*+d*x) - F(C*+d*y) + F(C*)) / d^2"""
        f00 = F(C_star)
        f10 = F(C_star + delta * np.real(x))
        f01 = F(C_star + delta * np.real(y))
        f11 = F(C_star + delta * np.real(x) + delta * np.real(y))
        return (f11 - f10 - f01 + f00) / delta ** 2

    # Compute trilinear form C(x, y, z) = D^3F(C*)[x, y, z]
    def C_form(x, y, z):
        """Third derivative via finite differences."""
        d = delta
        vals = np.real(x), np.real(y), np.real(z)

        # Use the formula: D^3F[x,y,z] = sum of +/- F(C* + d*subset) / d^3
        f000 = F(C_star)
        f100 = F(C_star + d * vals[0])
        f010 = F(C_star + d * vals[1])
        f001 = F(C_star + d * vals[2])
        f110 = F(C_star + d * vals[0] + d * vals[1])
        f101 = F(C_star + d * vals[0] + d * vals[2])
        f011 = F(C_star + d * vals[1] + d * vals[2])
        f111 = F(C_star + d * vals[0] + d * vals[1] + d * vals[2])

        return (f111 - f110 - f101 - f011 + f100 + f010 + f001 - f000) / d ** 3

    # Key quantities for the normal form
    q_bar = np.conj(q)

    B_qq = B(q, q)
    B_qq_bar = B(q, q_bar)

    # Solve (2i*omega*I - J) @ w11 = B(q,q) for w11
    try:
        w11 = np.linalg.solve(2j * omega * np.eye(n) - J, B_qq)
    except np.linalg.LinAlgError:
        w11 = np.zeros(n, dtype=complex)

    # Solve -J @ w20 = B(q, q_bar) for w20
    try:
        w20 = np.linalg.solve(-J, B_qq_bar)
    except np.linalg.LinAlgError:
        w20 = np.zeros(n, dtype=complex)

    # Trilinear form
    C_qqq_bar = C_form(q, q, q_bar)

    # First Lyapunov coefficient
    # l1 = (1 / (2*omega)) * Re(<p, C(q,q,q_bar) + 2*B(q, w20) + B(q_bar, w11)>)
    term1 = C_qqq_bar
    term2 = 2 * B(q, w20)
    term3 = B(q_bar, w11)

    inner = np.dot(np.conj(p), term1 + term2 + term3)
    l1 = float(np.real(inner) / (2 * omega))

    # Classification
    if l1 < 0:
        bif_type = 'supercritical'
    elif l1 > 0:
        bif_type = 'subcritical'
    else:
        bif_type = 'degenerate'

    return {
        'l1': l1,
        'type': bif_type,
        'omega': omega,
        'critical_eigenvalue': lambda_c,
        'description': (
            f"{'Supercritical' if l1 < 0 else 'Subcritical'} Hopf bifurcation: "
            f"l1 = {l1:.6e}, omega = {omega:.4f}. "
            f"{'Stable limit cycle emerges smoothly.' if l1 < 0 else 'Unstable limit cycle, potential hysteresis.'}"
        ),
    }


# =============================================================================
# LIMIT CYCLE DETECTION
# =============================================================================

def detect_limit_cycles(model: ResonanceModelV2,
                        n_steps: int = 2000,
                        discard: int = 500) -> Dict:
    """
    Detect limit cycles by running a long simulation and checking
    for periodic behavior.
    """
    model.reset(seed=model.params.seed)
    model.run_simulation(n_steps, method='rk4')
    h = model.get_history_arrays()

    # Discard transient
    C_steady = h['C'][discard:]
    coh_steady = h['coherence'][discard:]

    # Check for periodicity via autocorrelation
    coh_centered = coh_steady - np.mean(coh_steady)
    autocorr = np.correlate(coh_centered, coh_centered, mode='full')
    autocorr = autocorr[len(autocorr) // 2:]
    autocorr /= autocorr[0] if autocorr[0] > 0 else 1

    # Find first peak after initial decay
    peaks = []
    for i in range(2, len(autocorr) - 1):
        if autocorr[i] > autocorr[i - 1] and autocorr[i] > autocorr[i + 1]:
            if autocorr[i] > 0.3:  # Significant peak
                peaks.append(i)

    has_limit_cycle = len(peaks) > 0
    period = peaks[0] * model.params.dt if peaks else 0.0
    amplitude = np.std(coh_steady)

    return {
        'has_limit_cycle': has_limit_cycle,
        'period': period,
        'amplitude': amplitude,
        'autocorrelation': autocorr[:200],
        'coherence_steady': coh_steady,
    }


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import os

    output_dir = os.path.dirname(os.path.abspath(__file__))
    base_params = ModelParameters(n_neurons=5, seed=42)

    print("Bifurcation Analysis for Resonance Model v2")
    print("=" * 50)

    # 1D Bifurcation diagram
    print("\n[1] Computing 1D bifurcation diagram (lambda_1 sweep)...")
    lambda1_range = np.linspace(0.01, 2.0, 30)
    branches = compute_1d_bifurcation(base_params, 'lambda_1', lambda1_range,
                                       observable='norm_C', n_guesses=30)
    print(f"  Found {len(branches['param'])} branch points")

    # Detect bifurcations
    records = track_eigenvalues(base_params, 'lambda_1', lambda1_range, n_guesses=30)
    hopf = detect_hopf_bifurcations(records, lambda1_range)
    print(f"  Hopf bifurcations: {len(hopf)}")

    plot_1d_bifurcation(
        branches, 'lambda_1', '||C*||',
        hopf_points=hopf,
        save_path=os.path.join(output_dir, 'V2_bifurcation_1d.png')
    )

    # Eigenvalue trajectories
    print("\n[2] Plotting eigenvalue trajectories...")
    plot_eigenvalue_trajectories(
        records, 'lambda_1',
        save_path=os.path.join(output_dir, 'V2_eigenvalue_trajectories.png')
    )

    # 2D Bifurcation map
    print("\n[3] Computing 2D bifurcation map...")
    l1_range_2d = np.linspace(0.1, 1.5, 15)
    l2_range_2d = np.linspace(0.1, 1.5, 15)
    bif_map = compute_2d_bifurcation_map(base_params, l1_range_2d, l2_range_2d,
                                          n_guesses=20)
    plot_2d_bifurcation_map(
        bif_map,
        save_path=os.path.join(output_dir, 'V2_bifurcation_2d.png')
    )

    # Limit cycle detection
    print("\n[4] Checking for limit cycles...")
    for l1_val in [0.1, 0.5, 1.0, 1.5]:
        params = ModelParameters(n_neurons=5, lambda_1=l1_val, seed=42)
        model = ResonanceModelV2(params)
        lc = detect_limit_cycles(model)
        status = "YES" if lc['has_limit_cycle'] else "no"
        print(f"  lambda_1={l1_val:.1f}: limit cycle={status}, "
              f"period={lc['period']:.3f}, amplitude={lc['amplitude']:.4f}")

    print("\nDone.")
