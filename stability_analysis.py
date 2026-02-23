"""
Stability Analysis for the Time-Symmetric Resonance Model v2.

Tracks Jacobian eigenvalues across parameter space, detects
Hopf bifurcations and other stability transitions.

Author: Hermann Bauer
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints, compute_jacobian, classify_fixpoint, Fixpoint


# =============================================================================
# EIGENVALUE TRACKING
# =============================================================================

@dataclass
class EigenvalueRecord:
    """Eigenvalues at a specific parameter value and fixpoint."""
    param_value: float
    C_star: np.ndarray
    eigenvalues: np.ndarray
    classification: str
    coherence: float


def track_eigenvalues(base_params: ModelParameters,
                      param_name: str,
                      param_range: np.ndarray,
                      n_guesses: int = 50) -> List[EigenvalueRecord]:
    """
    Track eigenvalue evolution as a parameter varies.

    Args:
        base_params: Base model parameters
        param_name: Which parameter to sweep (e.g., 'lambda_1')
        param_range: Array of parameter values
        n_guesses: Initial guesses for fixpoint search
    Returns:
        List of EigenvalueRecord
    """
    records = []

    for val in param_range:
        # Create model with modified parameter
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

        fixpoints = find_fixpoints(model, n_initial_guesses=n_guesses)

        for fp in fixpoints:
            records.append(EigenvalueRecord(
                param_value=val,
                C_star=fp.C_star,
                eigenvalues=fp.eigenvalues,
                classification=fp.classification,
                coherence=fp.A,
            ))

    return records


# =============================================================================
# HOPF BIFURCATION DETECTION
# =============================================================================

@dataclass
class BifurcationPoint:
    """A detected bifurcation point."""
    param_value: float
    type: str               # 'hopf', 'saddle_node', 'transcritical'
    C_star: np.ndarray
    eigenvalues_before: np.ndarray
    eigenvalues_after: np.ndarray
    frequency: float        # Oscillation frequency at Hopf point


def detect_hopf_bifurcations(records: List[EigenvalueRecord],
                             param_range: np.ndarray) -> List[BifurcationPoint]:
    """
    Detect Hopf bifurcations: where a complex eigenvalue pair
    crosses the imaginary axis (Re(lambda) changes sign).

    Args:
        records: Eigenvalue tracking data
        param_range: Parameter values used in tracking
    Returns:
        List of detected Hopf bifurcation points
    """
    hopf_points = []

    # Group records by parameter value
    param_records = {}
    for r in records:
        if r.param_value not in param_records:
            param_records[r.param_value] = []
        param_records[r.param_value].append(r)

    sorted_params = sorted(param_records.keys())

    for i in range(len(sorted_params) - 1):
        p1 = sorted_params[i]
        p2 = sorted_params[i + 1]

        for r1 in param_records[p1]:
            for r2 in param_records[p2]:
                # Check if same branch (fixpoints close)
                if np.linalg.norm(r1.C_star - r2.C_star) > 0.5:
                    continue

                max_re_1 = np.max(np.real(r1.eigenvalues))
                max_re_2 = np.max(np.real(r2.eigenvalues))

                # Sign change in max real part
                if max_re_1 * max_re_2 < 0:
                    # Check for imaginary component (Hopf requires oscillation)
                    eigs = r2.eigenvalues if max_re_2 > 0 else r1.eigenvalues
                    has_imag = np.any(np.abs(np.imag(eigs)) > 1e-6)

                    if has_imag:
                        # Find the crossing eigenvalue
                        imag_parts = np.abs(np.imag(eigs))
                        crossing_idx = np.argmax(imag_parts)
                        freq = imag_parts[crossing_idx] / (2 * np.pi)

                        # Linear interpolation for bifurcation parameter
                        p_bif = p1 + (p2 - p1) * abs(max_re_1) / (abs(max_re_1) + abs(max_re_2))

                        hopf_points.append(BifurcationPoint(
                            param_value=p_bif,
                            type='hopf',
                            C_star=(r1.C_star + r2.C_star) / 2,
                            eigenvalues_before=r1.eigenvalues,
                            eigenvalues_after=r2.eigenvalues,
                            frequency=freq,
                        ))

    return hopf_points


def detect_saddle_node_bifurcations(records: List[EigenvalueRecord],
                                     param_range: np.ndarray) -> List[BifurcationPoint]:
    """
    Detect saddle-node bifurcations: where the number of fixpoints changes.
    """
    bifurcations = []

    param_records = {}
    for r in records:
        if r.param_value not in param_records:
            param_records[r.param_value] = []
        param_records[r.param_value].append(r)

    sorted_params = sorted(param_records.keys())

    for i in range(len(sorted_params) - 1):
        p1 = sorted_params[i]
        p2 = sorted_params[i + 1]
        n1 = len(param_records[p1])
        n2 = len(param_records[p2])

        if n1 != n2:
            bifurcations.append(BifurcationPoint(
                param_value=(p1 + p2) / 2,
                type='saddle_node',
                C_star=param_records[p1][0].C_star if n1 > 0 else np.array([]),
                eigenvalues_before=param_records[p1][0].eigenvalues if n1 > 0 else np.array([]),
                eigenvalues_after=param_records[p2][0].eigenvalues if n2 > 0 else np.array([]),
                frequency=0.0,
            ))

    return bifurcations


# =============================================================================
# STABILITY LANDSCAPE
# =============================================================================

def compute_stability_landscape(base_params: ModelParameters,
                                lambda1_range: np.ndarray,
                                lambda2_range: np.ndarray,
                                n_guesses: int = 30) -> Dict:
    """
    Compute stability properties across (lambda_1, lambda_2) parameter space.

    Returns:
        Dict with 'n_fixpoints', 'max_real_eig', 'coherence',
        'classification' matrices
    """
    n1 = len(lambda1_range)
    n2 = len(lambda2_range)

    n_fixpoints = np.zeros((n1, n2), dtype=int)
    max_real_eig = np.full((n1, n2), np.nan)
    coherence_at_fp = np.full((n1, n2), np.nan)
    has_oscillation = np.zeros((n1, n2), dtype=bool)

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
                # Use the most stable fixpoint
                best_fp = min(fps, key=lambda f: np.max(np.real(f.eigenvalues)))
                max_real_eig[i, j] = np.max(np.real(best_fp.eigenvalues))
                coherence_at_fp[i, j] = best_fp.A
                has_oscillation[i, j] = np.any(
                    np.abs(np.imag(best_fp.eigenvalues)) > 1e-6
                )

    return {
        'lambda1_range': lambda1_range,
        'lambda2_range': lambda2_range,
        'n_fixpoints': n_fixpoints,
        'max_real_eig': max_real_eig,
        'coherence_at_fp': coherence_at_fp,
        'has_oscillation': has_oscillation,
    }


# =============================================================================
# LYAPUNOV EXPONENT (via simulation, for comparison with eigenvalues)
# =============================================================================

def estimate_lyapunov_exponent(model: ResonanceModelV2,
                               n_steps: int = 500,
                               perturbation: float = 1e-6) -> float:
    """
    Estimate the maximal Lyapunov exponent by tracking divergence of
    two nearby trajectories.

    Args:
        model: Resonance model (will be modified)
        n_steps: Number of simulation steps
        perturbation: Initial perturbation magnitude
    Returns:
        Estimated Lyapunov exponent
    """
    p = model.params

    # Trajectory 1
    model.reset(seed=42)
    C1_init = model.C.copy()

    # Trajectory 2 (perturbed)
    C2_init = C1_init + perturbation * np.random.randn(p.n_neurons)

    C1 = C1_init.copy()
    C2 = C2_init.copy()

    log_ratios = []
    d0 = np.linalg.norm(C2 - C1)

    for step in range(n_steps):
        dC1 = model.compute_dC_dt(C1, deterministic=True)
        dC2 = model.compute_dC_dt(C2, deterministic=True)

        C1 = C1 + dC1 * p.dt
        C2 = C2 + dC2 * p.dt

        d = np.linalg.norm(C2 - C1)
        if d > 1e-15 and d0 > 1e-15:
            log_ratios.append(np.log(d / d0))

    if not log_ratios:
        return 0.0

    # Lyapunov exponent = slope of log(d(t)/d(0)) vs t
    times = np.arange(1, len(log_ratios) + 1) * p.dt
    # Linear fit
    coeffs = np.polyfit(times, log_ratios, 1)
    return coeffs[0]


# =============================================================================
# BENETTIN LYAPUNOV EXPONENT (publication-quality)
# =============================================================================

def lyapunov_benettin(model: ResonanceModelV2,
                      n_steps: int = 10000,
                      rescale_interval: int = 50,
                      perturbation: float = 1e-10,
                      transient_fraction: float = 0.2,
                      n_blocks: int = 10,
                      settle_steps: int = 2000,
                      seed: int = 42) -> Dict:
    """
    Compute maximal Lyapunov exponent using the Benettin algorithm
    with periodic rescaling, transient discard, and block-averaging.

    Algorithm:
        1. Evolve reference trajectory C1(t) and perturbed trajectory C2(t)
        2. Every `rescale_interval` steps, record log(||C2 - C1|| / d0)
           and rescale perturbation back to d0
        3. Discard first `transient_fraction` of data
        4. Compute exponent as time-averaged log-stretching rate
        5. Block-averaging for confidence interval

    Args:
        model: ResonanceModelV2 instance
        n_steps: Total number of integration steps (default 10000)
        rescale_interval: Steps between rescaling (default 10)
        perturbation: Initial perturbation magnitude (default 1e-10)
        transient_fraction: Fraction of initial data to discard (default 0.2)
        n_blocks: Number of blocks for CI estimation (default 10)
        settle_steps: Steps to run before measuring (let trajectory reach attractor)
        seed: Random seed for initial perturbation direction
    Returns:
        Dict with:
            'lyapunov': float - maximal Lyapunov exponent
            'ci_low': float - lower 95% confidence bound
            'ci_high': float - upper 95% confidence bound
            'log_stretching': np.ndarray - raw log-stretching data
            'cumulative': np.ndarray - cumulative exponent over time
            'converged': bool - whether estimate appears converged
    """
    p = model.params
    dt = p.dt
    rng = np.random.RandomState(seed)

    # Initialize reference trajectory
    model.reset(seed=seed)
    C1 = model.C.copy()

    # Settle on attractor before measuring
    if settle_steps > 0:
        for _ in range(settle_steps):
            k1 = model.compute_dC_dt(C1, deterministic=True)
            k2 = model.compute_dC_dt(C1 + 0.5 * dt * k1, deterministic=True)
            k3 = model.compute_dC_dt(C1 + 0.5 * dt * k2, deterministic=True)
            k4 = model.compute_dC_dt(C1 + dt * k3, deterministic=True)
            C1 = C1 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Initialize perturbation in random direction
    delta = rng.randn(p.n_neurons)
    delta = delta / np.linalg.norm(delta) * perturbation
    C2 = C1 + delta

    # Collect log-stretching rates at each rescaling
    log_stretching = []
    rescale_time = rescale_interval * dt

    for step in range(n_steps):
        # RK4 integration for both trajectories
        k1_1 = model.compute_dC_dt(C1, deterministic=True)
        k2_1 = model.compute_dC_dt(C1 + 0.5 * dt * k1_1, deterministic=True)
        k3_1 = model.compute_dC_dt(C1 + 0.5 * dt * k2_1, deterministic=True)
        k4_1 = model.compute_dC_dt(C1 + dt * k3_1, deterministic=True)
        C1 = C1 + (dt / 6.0) * (k1_1 + 2 * k2_1 + 2 * k3_1 + k4_1)

        k1_2 = model.compute_dC_dt(C2, deterministic=True)
        k2_2 = model.compute_dC_dt(C2 + 0.5 * dt * k1_2, deterministic=True)
        k3_2 = model.compute_dC_dt(C2 + 0.5 * dt * k2_2, deterministic=True)
        k4_2 = model.compute_dC_dt(C2 + dt * k3_2, deterministic=True)
        C2 = C2 + (dt / 6.0) * (k1_2 + 2 * k2_2 + 2 * k3_2 + k4_2)

        # Rescaling at interval
        if (step + 1) % rescale_interval == 0:
            delta = C2 - C1
            d = np.linalg.norm(delta)
            if d > 1e-30:
                log_stretching.append(np.log(d / perturbation) / rescale_time)
                # Rescale perturbation back to original size
                C2 = C1 + delta * (perturbation / d)
            else:
                # Perturbation collapsed - re-perturb
                delta_new = rng.randn(p.n_neurons)
                delta_new = delta_new / np.linalg.norm(delta_new) * perturbation
                C2 = C1 + delta_new

    log_stretching = np.array(log_stretching)

    if len(log_stretching) == 0:
        return {
            'lyapunov': 0.0,
            'ci_low': 0.0,
            'ci_high': 0.0,
            'log_stretching': np.array([]),
            'cumulative': np.array([]),
            'converged': False,
        }

    # Discard transient
    n_transient = int(transient_fraction * len(log_stretching))
    steady = log_stretching[n_transient:]

    if len(steady) < 2 * n_blocks:
        # Not enough data after transient discard
        lyap = float(np.mean(steady)) if len(steady) > 0 else 0.0
        return {
            'lyapunov': lyap,
            'ci_low': lyap,
            'ci_high': lyap,
            'log_stretching': log_stretching,
            'cumulative': np.cumsum(log_stretching) / np.arange(1, len(log_stretching) + 1),
            'converged': False,
        }

    # Overall estimate
    lyap = float(np.mean(steady))

    # Block-averaging for confidence interval
    block_size = len(steady) // n_blocks
    block_means = []
    for b in range(n_blocks):
        start = b * block_size
        end = start + block_size
        block_means.append(np.mean(steady[start:end]))
    block_means = np.array(block_means)

    block_std = np.std(block_means, ddof=1)
    ci_half = 1.96 * block_std / np.sqrt(n_blocks)

    # Convergence check: last 20% should be close to overall mean
    last_20 = steady[int(0.8 * len(steady)):]
    convergence_diff = abs(np.mean(last_20) - lyap)
    converged = convergence_diff < 0.1 * abs(lyap) if abs(lyap) > 1e-6 else convergence_diff < 0.01

    # Cumulative Lyapunov exponent (for convergence plot)
    cumulative = np.cumsum(log_stretching) / np.arange(1, len(log_stretching) + 1)

    return {
        'lyapunov': lyap,
        'ci_low': lyap - ci_half,
        'ci_high': lyap + ci_half,
        'log_stretching': log_stretching,
        'cumulative': cumulative,
        'converged': converged,
        'n_samples': len(steady),
        'block_std': float(block_std),
    }


# =============================================================================
# REPORTING
# =============================================================================

def print_stability_report(records: List[EigenvalueRecord],
                           hopf_points: List[BifurcationPoint],
                           sn_points: List[BifurcationPoint]):
    """Print a comprehensive stability report."""
    print("\n" + "=" * 70)
    print("STABILITY ANALYSIS REPORT")
    print("=" * 70)

    print(f"\nTotal eigenvalue records: {len(records)}")

    # Classification statistics
    classifications = {}
    for r in records:
        classifications[r.classification] = classifications.get(r.classification, 0) + 1
    print(f"\nFixpoint classifications across parameter space:")
    for cls, count in sorted(classifications.items()):
        print(f"  {cls}: {count}")

    # Hopf bifurcations
    print(f"\nHopf bifurcations detected: {len(hopf_points)}")
    for hp in hopf_points:
        print(f"  At parameter = {hp.param_value:.4f}, "
              f"frequency = {hp.frequency:.4f}")

    # Saddle-node bifurcations
    print(f"\nSaddle-node bifurcations detected: {len(sn_points)}")
    for sn in sn_points:
        print(f"  At parameter = {sn.param_value:.4f}")

    print("=" * 70)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("Stability Analysis for Resonance Model v2")
    print("=" * 50)

    base_params = ModelParameters(n_neurons=5, seed=42)

    # Track eigenvalues as lambda_1 varies
    print("\nTracking eigenvalues over lambda_1 in [0.01, 2.0]...")
    lambda1_range = np.linspace(0.01, 2.0, 40)
    records = track_eigenvalues(base_params, 'lambda_1', lambda1_range, n_guesses=30)
    print(f"  Found {len(records)} records")

    # Detect bifurcations
    hopf = detect_hopf_bifurcations(records, lambda1_range)
    sn = detect_saddle_node_bifurcations(records, lambda1_range)
    print_stability_report(records, hopf, sn)

    # Lyapunov exponent comparison
    print("\nLyapunov exponent estimation...")
    model = ResonanceModelV2(base_params)
    lyap = estimate_lyapunov_exponent(model, n_steps=500)
    print(f"  Estimated Lyapunov exponent: {lyap:.6f}")

    # Compare with eigenvalue at fixpoint
    from fixpoint_analysis import find_fixpoints
    fps = find_fixpoints(model, n_initial_guesses=50)
    if fps:
        max_re = max(np.max(np.real(fp.eigenvalues)) for fp in fps)
        print(f"  Max Re(eigenvalue) at fixpoint: {max_re:.6f}")
        print(f"  Consistency: {'GOOD' if abs(lyap - max_re) < 0.5 else 'CHECK'}")
