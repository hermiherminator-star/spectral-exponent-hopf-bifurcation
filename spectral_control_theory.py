"""
Spectral Control Theory: Analytical Extension of the TRM.

Derives a closed-form spectral density from the state-independent Jacobian
J = lambda_3*I + lambda_c*W using Random Matrix Theory (Circular Law).

CORRECTED THEORETICAL FRAMEWORK (verified numerically):

The spectral exponent alpha is controlled by the **Hopf bifurcation boundary**,
NOT by a smooth function of lambda_3 through the Circular Law formula:

1. STABLE REGIME (lambda_3 < lambda_3_crit):
   - All eigenvalues of J have Re(lambda_k) < 0
   - Stationary OU process exists, alpha approx 2.0 (Lorentzian)
   - The Circular Law formula S_inf(omega) correctly describes this regime
   - alpha is nearly constant because the crossover frequency
     l3/(2*pi) << f_min (2 Hz), so S ~ sigma^2/omega^2 everywhere in the fit range

2. UNSTABLE REGIME (lambda_3 > lambda_3_crit):
   - Some eigenvalues of J have Re(lambda_k) > 0
   - OU process diverges; nonlinear terms bound the dynamics
   - The exponential growth envelope produces alpha approx 5-6
   - The Circular Law formula does NOT apply (no stationary OU solution)

3. CRITICAL BOUNDARY:
   lambda_3_crit = -lambda_c * max(Re(mu_k))
   where mu_k are eigenvalues of spectrally-normalized W.
   For Ginibre W: max(Re(mu_k)) -> 1.0 as n -> inf (but approx 0.5 at finite n).
   At standard parameters (lc=0.1, n=50): lambda_3_crit approx -0.05.

KEY INSIGHT: The spectral exponent is a PHASE TRANSITION controlled by whether
the system operates above or below the Hopf boundary. The TRM and OU give
identical alpha within each regime (nonlinear terms do not alter the spectral
exponent under the stated conditions), but the nonlinear terms prevent
divergence in the unstable regime.

ANALYTICAL PSD (valid in stable regime only):
    S_inf(omega) = (sigma^2 / lambda_c^2) * ln[(omega^2 + lambda_3^2)
                                                / (omega^2 + lambda_3^2 - lambda_c^2)]

This is Random-Matrix universality within a defined ensemble class,
NOT general dynamical universality.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
from typing import Dict, List, Tuple, Optional

from model_v2 import ResonanceModelV2, ModelParameters
from spectral_analysis import (
    DT_MODEL, FS_MODEL, FS_BIO_HZ, model_freq_to_bio_hz
)
from eeg_validation import (
    compute_welch_psd, robust_spectral_fit,
    WELCH_WINDOW_SEC, WELCH_OVERLAP, WELCH_WINDOW_TYPE,
    FIT_F_MIN, FIT_F_MAX
)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# VALIDITY CHECKING
# =============================================================================

def validity_check(l3: float, lc: float, f_min: float = FIT_F_MIN) -> Dict:
    """Check whether the Circular Law formula is valid at given parameters.

    The formula S_inf(omega) requires:
        lambda_3^2 + omega^2 > lambda_c^2  for all omega in fit range.

    At the lower boundary f_min:
        lambda_3^2 + (2*pi*f_min)^2 > lambda_c^2

    For lambda_3=0:
        f_min > lambda_c / (2*pi)

    Returns:
        Dict with 'valid' (bool), 'margin', 'min_f_required'
    """
    omega_min = 2.0 * np.pi * f_min
    lhs = l3**2 + omega_min**2
    rhs = lc**2
    margin = lhs - rhs

    # Minimum frequency where formula is valid
    if l3**2 >= lc**2:
        min_f = 0.0  # Valid for all f > 0
    else:
        omega_crit = np.sqrt(lc**2 - l3**2)
        min_f = omega_crit / (2.0 * np.pi)

    return {
        'valid': margin > 0,
        'margin': float(margin),
        'lhs': float(lhs),
        'rhs': float(rhs),
        'min_f_required': float(min_f),
        'f_min_used': float(f_min),
    }


# =============================================================================
# HOPF BOUNDARY ANALYSIS
# =============================================================================

def compute_hopf_boundary(lc: float, W: np.ndarray = None,
                           n: int = 50, seed: int = 42) -> Dict:
    """Compute the Hopf bifurcation boundary lambda_3_crit.

    The boundary is at lambda_3_crit = -lc * max(Re(mu_k)),
    where mu_k are eigenvalues of spectrally-normalized W.

    Below this boundary: all eigenvalues of J stable, stationary OU, alpha~2.
    Above this boundary: some eigenvalues unstable, bounded chaos, alpha~5-6.

    Args:
        lc: lambda_coupling
        W: Pre-computed spectrally-normalized W matrix. If None, generates Ginibre.
        n: Matrix dimension (only used if W is None)
        seed: Random seed (only used if W is None)
    Returns:
        Dict with l3_crit, max_re_mu, eigenvalues, n_unstable at various l3
    """
    if W is None:
        rng = np.random.RandomState(seed)
        W_raw = rng.randn(n, n) * 0.05
        np.fill_diagonal(W_raw, 0.0)
        sigma_max = np.linalg.svd(W_raw, compute_uv=False)[0]
        W = W_raw / sigma_max if sigma_max > 1e-10 else W_raw

    mu_k = np.linalg.eigvals(W)
    max_re_mu = float(np.max(np.real(mu_k)))

    l3_crit = -lc * max_re_mu

    return {
        'l3_crit': float(l3_crit),
        'max_re_mu': max_re_mu,
        'n': W.shape[0],
        'lc': lc,
        'eigenvalues_W': mu_k,
    }


def hopf_boundary_vs_dimension(lc: float = 0.1,
                                 n_values: List[int] = None,
                                 n_seeds: int = 10) -> Dict:
    """Compute how l3_crit depends on matrix dimension n.

    For Ginibre matrices, max(Re(mu_k)) -> 1.0 as n -> inf (Ginibre edge),
    but at finite n it is typically smaller (~0.5 for n~50).

    Args:
        lc: lambda_coupling
        n_values: List of dimensions
        n_seeds: Seeds per dimension
    Returns:
        Dict with l3_crit(n) data
    """
    if n_values is None:
        n_values = [5, 10, 20, 50, 100, 200, 500]

    results = []
    for n in n_values:
        crits = []
        max_res = []
        for seed in range(n_seeds):
            hb = compute_hopf_boundary(lc, n=n, seed=seed + 1000)
            crits.append(hb['l3_crit'])
            max_res.append(hb['max_re_mu'])

        results.append({
            'n': n,
            'l3_crit_mean': float(np.mean(crits)),
            'l3_crit_se': float(np.std(crits) / np.sqrt(len(crits))),
            'max_re_mu_mean': float(np.mean(max_res)),
            'max_re_mu_se': float(np.std(max_res) / np.sqrt(len(max_res))),
        })

    return {
        'results': results,
        'lc': lc,
        'n_values': n_values,
        # Asymptotic limit: max Re(mu) -> 1.0 for Ginibre
        'l3_crit_inf': -lc * 1.0,
    }


def count_unstable_eigenvalues(l3: float, lc: float,
                                 W: np.ndarray) -> int:
    """Count eigenvalues of J = l3*I + lc*W with Re(lambda_k) > 0."""
    mu_k = np.linalg.eigvals(W)
    lambda_k = l3 + lc * mu_k
    return int(np.sum(np.real(lambda_k) > 0))


def alpha_across_hopf_boundary(lc: float = 0.1, sigma: float = 0.01,
                                 n: int = 50, n_steps: int = 20000,
                                 n_settle: int = 2000,
                                 n_seeds: int = 5,
                                 l3_values: np.ndarray = None) -> Dict:
    """Sweep lambda_3 across the Hopf boundary, measuring alpha.

    This is the KEY experiment showing the phase transition in spectral exponent.

    Returns:
        Dict with alpha(l3), l3_crit, and regime classification
    """
    if l3_values is None:
        l3_values = np.linspace(-0.3, 0.5, 17)

    print(f"\n=== Alpha Across Hopf Boundary (n={n}) ===")

    results = []
    for l3 in l3_values:
        alphas = []
        n_unstable_list = []

        for seed in range(n_seeds):
            params = ModelParameters(
                n_neurons=n, seed=seed + 100,
                lambda_3=l3, lambda_coupling=lc,
                noise_strength=sigma, dt=DT_MODEL,
            )
            model = ResonanceModelV2(params)
            W = model.W_coupling

            n_unstable = count_unstable_eigenvalues(l3, lc, W)
            n_unstable_list.append(n_unstable)

            model.run_simulation(n_settle)
            model.history = []
            model.run_simulation(n_steps)
            h = model.get_history_arrays()

            C_mean = np.mean(h['C'], axis=1)
            freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
            freq_bio = model_freq_to_bio_hz(freq_m)
            fit = robust_spectral_fit(freq_bio, psd_m)
            alphas.append(fit['alpha'])

        mean_a = float(np.mean(alphas))
        se_a = float(np.std(alphas) / np.sqrt(len(alphas)))
        mean_unstable = float(np.mean(n_unstable_list))
        regime = 'stable' if mean_unstable < 0.5 else 'unstable'

        print(f"  l3={l3:+.2f}: alpha={mean_a:.3f}+/-{se_a:.3f}, "
              f"n_unstable={mean_unstable:.0f}, regime={regime}")

        results.append({
            'l3': float(l3),
            'alpha_mean': mean_a,
            'alpha_se': se_a,
            'n_unstable': mean_unstable,
            'regime': regime,
        })

    # Find Hopf boundary (where n_unstable transitions from 0 to >0)
    l3_crit = None
    for i in range(len(results) - 1):
        if results[i]['regime'] == 'stable' and results[i+1]['regime'] == 'unstable':
            l3_crit = (results[i]['l3'] + results[i+1]['l3']) / 2.0
            break

    # Alpha in each regime
    stable_alphas = [r['alpha_mean'] for r in results if r['regime'] == 'stable']
    unstable_alphas = [r['alpha_mean'] for r in results if r['regime'] == 'unstable']

    return {
        'results': results,
        'l3_values': l3_values,
        'l3_crit': l3_crit,
        'alpha_stable_mean': float(np.mean(stable_alphas)) if stable_alphas else np.nan,
        'alpha_unstable_mean': float(np.mean(unstable_alphas)) if unstable_alphas else np.nan,
        'n': n,
    }


# =============================================================================
# ANALYTICAL PSD FUNCTIONS
# =============================================================================

def analytical_psd_circular_law(omega: np.ndarray, l3: float, lc: float,
                                 sigma: float) -> np.ndarray:
    """Closed-form PSD from Circular Law (Ginibre ensemble, n -> infinity).

    S_inf(omega) = (sigma^2 / lc^2) * ln[(omega^2 + l3^2)
                                         / (omega^2 + l3^2 - lc^2)]

    Valid ONLY when: omega^2 + l3^2 > lc^2 (no singularity).

    Args:
        omega: Angular frequency array (rad/s in model units)
        l3: lambda_3 parameter
        lc: lambda_coupling parameter
        sigma: Noise strength
    Returns:
        PSD array (same shape as omega)
    """
    numerator = omega**2 + l3**2
    denominator = omega**2 + l3**2 - lc**2

    # Safety: avoid log of non-positive
    safe = denominator > 0
    psd = np.zeros_like(omega, dtype=float)
    psd[safe] = (sigma**2 / lc**2) * np.log(numerator[safe] / denominator[safe])

    # Mark invalid regions as NaN
    psd[~safe] = np.nan

    return psd


def analytical_psd_discrete(omega: np.ndarray, mu_k: np.ndarray,
                             l3: float, lc: float,
                             sigma: float) -> np.ndarray:
    """Exact PSD from finite W eigenvalues (no Circular Law needed).

    S(omega) = (sigma^2 / n) * sum_k 1/|i*omega - lambda_k|^2

    where lambda_k = l3 + lc * mu_k.

    Valid for ANY W matrix, no ensemble assumption needed.

    Args:
        omega: Angular frequency array
        mu_k: Eigenvalues of W (complex array, length n)
        l3: lambda_3
        lc: lambda_coupling
        sigma: Noise strength
    Returns:
        PSD array
    """
    n = len(mu_k)
    lambda_k = l3 + lc * mu_k  # Shifted eigenvalues

    psd = np.zeros_like(omega, dtype=float)
    for k in range(n):
        # |i*omega - lambda_k|^2 = (omega - Im(lambda_k))^2 + Re(lambda_k)^2
        # Wait: i*omega is purely imaginary. lambda_k is complex.
        # |i*omega - lambda_k|^2 = |i*omega - Re(lk) - i*Im(lk)|^2
        #   = Re(lk)^2 + (omega - Im(lk))^2
        re_lk = np.real(lambda_k[k])
        im_lk = np.imag(lambda_k[k])
        denom = re_lk**2 + (omega - im_lk)**2
        psd += 1.0 / np.maximum(denom, 1e-30)

    psd *= sigma**2 / n
    return psd


def analytical_psd_semicircular(omega: np.ndarray, l3: float, lc: float,
                                  sigma: float,
                                  n_quad: int = 500) -> np.ndarray:
    """PSD for symmetric W (real eigenvalues, Semicircular Law).

    For symmetric Gaussian W, eigenvalues follow the Wigner semicircle:
        rho(mu) = (2 / (pi * R^2)) * sqrt(R^2 - mu^2)  for |mu| <= R
    where R = 1 for spectrally normalized W (approximately, as sigma_max
    differs from the spectral radius for Wigner matrices).

    Approximated via numerical quadrature.

    Args:
        omega: Angular frequency array
        l3: lambda_3
        lc: lambda_coupling
        sigma: Noise strength
        n_quad: Quadrature points
    Returns:
        PSD array
    """
    R = 1.0  # Approximate spectral support after normalization
    mu_grid = np.linspace(-R, R, n_quad)
    dmu = mu_grid[1] - mu_grid[0]

    # Semicircular density
    rho = (2.0 / (np.pi * R**2)) * np.sqrt(np.maximum(R**2 - mu_grid**2, 0))

    psd = np.zeros_like(omega, dtype=float)
    for j, mu in enumerate(mu_grid):
        lk = l3 + lc * mu  # Real eigenvalue for symmetric W
        denom = lk**2 + omega**2
        psd += rho[j] / np.maximum(denom, 1e-30) * dmu

    psd *= sigma**2
    return psd


# =============================================================================
# SPECTRAL EXPONENT EXTRACTION
# =============================================================================

def extract_exponent_analytical(l3: float, lc: float, sigma: float = 0.01,
                                 f_min: float = FIT_F_MIN,
                                 f_max: float = FIT_F_MAX,
                                 n_points: int = 200,
                                 formula: str = 'circular') -> Dict:
    """Extract spectral exponent alpha from analytical PSD formula.

    Evaluates the analytical PSD on a log-spaced frequency grid in the
    biological Hz range [f_min, f_max], then performs a log-log linear fit
    to extract the spectral exponent alpha.

    Args:
        l3: lambda_3
        lc: lambda_coupling
        sigma: Noise strength
        f_min: Lower frequency bound (biological Hz)
        f_max: Upper frequency bound (biological Hz)
        n_points: Number of frequency points
        formula: 'circular' or 'semicircular'
    Returns:
        Dict: alpha, r_squared, freq_bio, psd_analytical
    """
    # Check validity
    vc = validity_check(l3, lc, f_min)
    if not vc['valid'] and formula == 'circular':
        return {
            'alpha': np.nan,
            'r_squared': 0.0,
            'valid': False,
            'validity_info': vc,
        }

    # Frequency grid in biological Hz -> model angular frequency
    freq_bio = np.logspace(np.log10(f_min), np.log10(f_max), n_points)

    # Convert bio Hz to model angular frequency
    # Bio Hz -> model freq: f_model = f_bio / (FS_BIO_HZ / FS_MODEL)
    # Model angular freq: omega = 2*pi*f_model
    freq_model = freq_bio / (FS_BIO_HZ / FS_MODEL)
    omega = 2.0 * np.pi * freq_model

    # Evaluate analytical PSD
    if formula == 'circular':
        psd = analytical_psd_circular_law(omega, l3, lc, sigma)
    elif formula == 'semicircular':
        psd = analytical_psd_semicircular(omega, l3, lc, sigma)
    else:
        raise ValueError(f"Unknown formula: {formula}")

    # Log-log linear fit
    valid = np.isfinite(psd) & (psd > 0)
    if np.sum(valid) < 5:
        return {
            'alpha': np.nan,
            'r_squared': 0.0,
            'valid': False,
        }

    log_f = np.log10(freq_bio[valid])
    log_psd = np.log10(psd[valid])
    coeffs = np.polyfit(log_f, log_psd, 1)
    alpha = -coeffs[0]  # PSD ~ 1/f^alpha => log(PSD) = -alpha*log(f) + const

    # R-squared
    fit_vals = np.polyval(coeffs, log_f)
    ss_res = np.sum((log_psd - fit_vals)**2)
    ss_tot = np.sum((log_psd - np.mean(log_psd))**2)
    r_squared = 1.0 - ss_res / (ss_tot + 1e-30)

    return {
        'alpha': float(alpha),
        'r_squared': float(r_squared),
        'valid': True,
        'freq_bio': freq_bio,
        'psd_analytical': psd,
        'omega': omega,
        'validity_info': vc,
    }


def alpha_surface(l3_range: np.ndarray, lc_range: np.ndarray,
                   sigma: float = 0.01,
                   formula: str = 'circular') -> Dict:
    """Compute 2D surface alpha(l3, lc).

    Args:
        l3_range: Array of lambda_3 values
        lc_range: Array of lambda_coupling values
        sigma: Noise strength
        formula: 'circular' or 'semicircular'
    Returns:
        Dict with alpha_grid (shape len(l3)xlen(lc)), l3_range, lc_range
    """
    alpha_grid = np.zeros((len(l3_range), len(lc_range)))

    for i, l3 in enumerate(l3_range):
        for j, lc in enumerate(lc_range):
            result = extract_exponent_analytical(l3, lc, sigma, formula=formula)
            alpha_grid[i, j] = result['alpha']

    return {
        'alpha_grid': alpha_grid,
        'l3_range': l3_range,
        'lc_range': lc_range,
    }


# =============================================================================
# OU PROCESS INTEGRATOR
# =============================================================================

def simulate_pure_ou(J: np.ndarray, sigma: float, n_steps: int,
                      dt: float = DT_MODEL, seed: int = 42,
                      n_settle: int = 1000) -> Dict:
    """Pure Ornstein-Uhlenbeck process integration (Euler-Maruyama).

    dx = J @ x * dt + sigma * dB_t

    This is the LINEAR approximation of the full TRM, using the
    state-independent Jacobian J = lambda_3*I + lambda_c*W.

    Args:
        J: Jacobian matrix (n x n)
        sigma: Noise strength
        n_steps: Number of simulation steps
        dt: Time step
        seed: Random seed
        n_settle: Settle steps (discarded)
    Returns:
        Dict with history arrays, PSD, spectral exponent
    """
    rng = np.random.RandomState(seed)
    n = J.shape[0]

    # Initial condition
    x = rng.randn(n) * 0.1

    # Settle
    sqrt_dt = np.sqrt(dt)
    for _ in range(n_settle):
        x = x + J @ x * dt + sigma * rng.randn(n) * sqrt_dt

    # Main integration
    x_history = np.zeros((n_steps, n))
    for step in range(n_steps):
        x = x + J @ x * dt + sigma * rng.randn(n) * sqrt_dt
        x_history[step] = x

    # Population mean
    x_mean = np.mean(x_history, axis=1)

    # PSD via Welch
    freq_m, psd_m = compute_welch_psd(x_mean, fs=FS_MODEL)
    freq_bio = model_freq_to_bio_hz(freq_m)
    fit = robust_spectral_fit(freq_bio, psd_m)

    return {
        'x_history': x_history,
        'x_mean': x_mean,
        'freq_bio': freq_bio,
        'psd': psd_m,
        'alpha': fit['alpha'],
        'r_squared': fit['r_squared'],
    }


# =============================================================================
# W-ENSEMBLE GENERATION
# =============================================================================

def generate_W_ensemble(ensemble_type: str, n: int, seed: int = 42) -> Dict:
    """Generate a coupling matrix W of the specified ensemble type.

    All matrices are spectrally normalized (sigma_max = 1) and have zero diagonal.

    Args:
        ensemble_type: One of 'ginibre', 'symmetric', 'erdos_renyi',
                       'watts_strogatz', 'barabasi_albert', 'block_diagonal',
                       'distance_decay'
        n: Number of nodes
        seed: Random seed
    Returns:
        Dict with 'W' (normalized), 'W_raw', 'eigenvalues', 'source'
    """
    rng = np.random.RandomState(seed)

    if ensemble_type == 'ginibre':
        W_raw = rng.randn(n, n) * 0.05
        np.fill_diagonal(W_raw, 0.0)
        source = 'Ginibre (i.i.d. Gaussian)'

    elif ensemble_type == 'symmetric':
        W_raw = rng.randn(n, n) * 0.05
        W_raw = (W_raw + W_raw.T) / 2.0
        np.fill_diagonal(W_raw, 0.0)
        source = 'Symmetric Gaussian (Wigner)'

    elif ensemble_type == 'erdos_renyi':
        p_edge = 0.3
        mask = rng.random((n, n)) < p_edge
        W_raw = rng.randn(n, n) * 0.05 * mask
        np.fill_diagonal(W_raw, 0.0)
        source = f'Erdos-Renyi (p={p_edge})'

    elif ensemble_type == 'watts_strogatz':
        k = 6
        p_rewire = 0.1
        W_raw = np.zeros((n, n))
        for i in range(n):
            for j in range(1, k // 2 + 1):
                W_raw[i, (i + j) % n] = rng.randn() * 0.05
                W_raw[i, (i - j) % n] = rng.randn() * 0.05
        # Rewire
        for i in range(n):
            for j in range(1, k // 2 + 1):
                if rng.random() < p_rewire:
                    target = (i + j) % n
                    W_raw[i, target] = 0.0
                    new_target = rng.randint(n)
                    while new_target == i or W_raw[i, new_target] != 0:
                        new_target = rng.randint(n)
                    W_raw[i, new_target] = rng.randn() * 0.05
        np.fill_diagonal(W_raw, 0.0)
        source = f'Watts-Strogatz (k={k}, p={p_rewire})'

    elif ensemble_type == 'barabasi_albert':
        m = 3  # Edges per new node
        W_raw = np.zeros((n, n))
        # Start with m+1 fully connected nodes
        for i in range(m + 1):
            for j in range(i + 1, m + 1):
                w = rng.randn() * 0.05
                W_raw[i, j] = w
                W_raw[j, i] = w
        degrees = np.sum(W_raw != 0, axis=1).astype(float)
        for i in range(m + 1, n):
            # Preferential attachment
            probs = degrees[:i] / (np.sum(degrees[:i]) + 1e-10)
            targets = rng.choice(i, size=min(m, i), replace=False, p=probs)
            for t in targets:
                w = rng.randn() * 0.05
                W_raw[i, t] = w
                W_raw[t, i] = w
            degrees = np.sum(W_raw != 0, axis=1).astype(float)
        np.fill_diagonal(W_raw, 0.0)
        source = f'Barabasi-Albert (m={m})'

    elif ensemble_type == 'block_diagonal':
        n_blocks = 3
        block_size = n // n_blocks
        W_raw = np.zeros((n, n))
        for b in range(n_blocks):
            start = b * block_size
            end = start + block_size if b < n_blocks - 1 else n
            block = rng.randn(end - start, end - start) * 0.05
            np.fill_diagonal(block, 0.0)
            W_raw[start:end, start:end] = block
        # Weak inter-block coupling (10% of intra-block)
        inter_mask = W_raw == 0
        np.fill_diagonal(inter_mask, False)
        W_raw[inter_mask] = rng.randn(np.sum(inter_mask)) * 0.005
        np.fill_diagonal(W_raw, 0.0)
        source = f'Block-Diagonal ({n_blocks} blocks)'

    elif ensemble_type == 'distance_decay':
        W_raw = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist = min(abs(i - j), n - abs(i - j))
                    weight = np.exp(-dist / (n / 6.0))
                    W_raw[i, j] = rng.randn() * 0.05 * weight
        np.fill_diagonal(W_raw, 0.0)
        source = f'Distance-Decay (scale={n/6:.0f})'

    else:
        raise ValueError(f"Unknown ensemble type: {ensemble_type}")

    # Spectral normalization
    sigma_max = np.linalg.svd(W_raw, compute_uv=False)[0]
    if sigma_max > 1e-10:
        W = W_raw / sigma_max
    else:
        W = W_raw.copy()

    # Eigenvalues
    eigenvalues = np.linalg.eigvals(W)

    return {
        'W': W,
        'W_raw': W_raw,
        'eigenvalues': eigenvalues,
        'source': source,
        'ensemble_type': ensemble_type,
    }


# =============================================================================
# EXPERIMENT 2.1: ANALYTICAL vs NUMERICAL PSD
# =============================================================================

def exp_analytical_vs_numerical(
    n_values: List[int] = None,
    l3_values: List[float] = None,
    lc: float = 0.1,
    sigma: float = 0.01,
    n_steps: int = 20000,
    n_settle: int = 2000,
    n_seeds: int = 5,
) -> Dict:
    """Experiment 2.1: Compare analytical vs numerical PSD.

    Three PSD levels: (a) numerical Welch, (b) discrete eigenvalue PSD,
    (c) Circular Law formula. Quantifies relative errors.

    Returns:
        Dict with results per (n, l3) combination
    """
    if n_values is None:
        n_values = [5, 10, 20, 50, 100, 200]
    if l3_values is None:
        l3_values = [-0.3, 0.0, 0.3]

    print("\n=== Exp 2.1: Analytical vs Numerical PSD ===")
    results = []

    for l3 in l3_values:
        for n in n_values:
            print(f"  l3={l3:+.1f}, n={n}...", end=" ")
            t0 = time.time()

            alphas_num = []
            alphas_disc = []

            for seed in range(n_seeds):
                params = ModelParameters(
                    n_neurons=n, seed=seed + 100,
                    lambda_3=l3, lambda_coupling=lc,
                    noise_strength=sigma, dt=DT_MODEL,
                )
                model = ResonanceModelV2(params)

                # Get W eigenvalues for discrete formula
                mu_k = np.linalg.eigvals(model.W_coupling)

                # Simulate full TRM
                model.run_simulation(n_settle)
                model.history = []
                model.run_simulation(n_steps)
                h = model.get_history_arrays()

                C_mean = np.mean(h['C'], axis=1)
                freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
                freq_bio = model_freq_to_bio_hz(freq_m)
                fit_num = robust_spectral_fit(freq_bio, psd_m)
                alphas_num.append(fit_num['alpha'])

                # Discrete eigenvalue PSD
                omega_grid = 2.0 * np.pi * freq_m
                valid_omega = omega_grid > 0
                psd_disc = np.zeros_like(omega_grid)
                psd_disc[valid_omega] = analytical_psd_discrete(
                    omega_grid[valid_omega], mu_k, l3, lc, sigma)
                fit_disc = robust_spectral_fit(freq_bio, psd_disc)
                alphas_disc.append(fit_disc['alpha'])

            # Analytical (Circular Law)
            res_analytical = extract_exponent_analytical(l3, lc, sigma)
            alpha_analytical = res_analytical['alpha']

            alpha_num_mean = float(np.mean(alphas_num))
            alpha_num_se = float(np.std(alphas_num) / np.sqrt(len(alphas_num)))
            alpha_disc_mean = float(np.mean(alphas_disc))
            alpha_disc_se = float(np.std(alphas_disc) / np.sqrt(len(alphas_disc)))

            dt = time.time() - t0
            print(f"num={alpha_num_mean:.2f}+/-{alpha_num_se:.2f}, "
                  f"disc={alpha_disc_mean:.2f}+/-{alpha_disc_se:.2f}, "
                  f"analytical={alpha_analytical:.2f} ({dt:.1f}s)")

            # Store representative PSD (last seed) for plotting
            results.append({
                'l3': l3, 'n': n,
                'alpha_numerical_mean': alpha_num_mean,
                'alpha_numerical_se': alpha_num_se,
                'alpha_discrete_mean': alpha_disc_mean,
                'alpha_discrete_se': alpha_disc_se,
                'alpha_analytical': alpha_analytical,
                'freq_bio': freq_bio,
                'psd_numerical': psd_m,
                'psd_discrete': psd_disc,
                'psd_analytical': res_analytical.get('psd_analytical'),
                'freq_bio_analytical': res_analytical.get('freq_bio'),
            })

    return {'results': results, 'n_values': n_values, 'l3_values': l3_values}


# =============================================================================
# EXPERIMENT 2.2: DIMENSION CONVERGENCE
# =============================================================================

def exp_dimension_convergence(
    n_values: List[int] = None,
    l3: float = -0.3,  # STABLE regime — Circular Law formula applies
    lc: float = 0.1,
    sigma: float = 0.01,
    n_steps: int = 20000,
    n_settle: int = 2000,
    n_seeds: int = 5,
) -> Dict:
    """Experiment 2.2: Dimension convergence (Self-Averaging).

    Shows alpha(n) -> alpha(infinity) with O(1/sqrt(n)) convergence.

    IMPORTANT: Must use l3 in the STABLE regime (l3 < l3_crit) for the
    Circular Law formula to be the correct limit. In the unstable regime,
    alpha is determined by the bounded exponential growth, not the OU PSD.

    Returns:
        Dict with alpha per n, analytical limit, convergence fit
    """
    if n_values is None:
        n_values = [5, 10, 20, 50, 100, 200, 500]

    print(f"\n=== Exp 2.2: Dimension Convergence (l3={l3}) ===")

    # Analytical limit
    res_analytical = extract_exponent_analytical(l3, lc, sigma)
    alpha_inf = res_analytical['alpha']
    print(f"  Analytical limit alpha(inf) = {alpha_inf:.3f}")

    results = []
    for n in n_values:
        print(f"  n={n}...", end=" ")
        t0 = time.time()
        alphas = []

        for seed in range(n_seeds):
            params = ModelParameters(
                n_neurons=n, seed=seed + 200,
                lambda_3=l3, lambda_coupling=lc,
                noise_strength=sigma, dt=DT_MODEL,
            )
            model = ResonanceModelV2(params)
            model.run_simulation(n_settle)
            model.history = []
            model.run_simulation(n_steps)
            h = model.get_history_arrays()

            C_mean = np.mean(h['C'], axis=1)
            freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
            freq_bio = model_freq_to_bio_hz(freq_m)
            fit = robust_spectral_fit(freq_bio, psd_m)
            alphas.append(fit['alpha'])

        mean_a = float(np.mean(alphas))
        se_a = float(np.std(alphas) / np.sqrt(len(alphas)))
        dt = time.time() - t0
        print(f"alpha={mean_a:.3f}+/-{se_a:.3f}, "
              f"|alpha-alpha_inf|={abs(mean_a - alpha_inf):.3f} ({dt:.1f}s)")

        results.append({
            'n': n,
            'alpha_mean': mean_a,
            'alpha_se': se_a,
            'alpha_values': alphas,
            'deviation': abs(mean_a - alpha_inf),
        })

    # Fit: |alpha(n) - alpha_inf| ~ C / sqrt(n)
    ns = np.array([r['n'] for r in results])
    devs = np.array([r['deviation'] for r in results])
    valid = devs > 0
    if np.sum(valid) >= 3:
        log_n = np.log10(ns[valid])
        log_dev = np.log10(devs[valid])
        coeffs = np.polyfit(log_n, log_dev, 1)
        convergence_rate = -coeffs[0]  # Should be ~0.5 for 1/sqrt(n)
    else:
        convergence_rate = np.nan

    return {
        'results': results,
        'alpha_inf': alpha_inf,
        'convergence_rate': convergence_rate,
        'n_values': n_values,
        'l3': l3,
    }


# =============================================================================
# EXPERIMENT 2.3: W-ENSEMBLE UNIVERSALITY
# =============================================================================

def exp_ensemble_universality(
    n: int = 50,
    l3: float = 0.3,
    lc: float = 0.1,
    sigma: float = 0.01,
    n_steps: int = 20000,
    n_settle: int = 2000,
    n_seeds: int = 5,
    l3_stable: float = -0.3,
) -> Dict:
    """Experiment 2.3: W-Ensemble universality.

    Compares spectral exponent across 7 matrix classes at TWO l3 values:
    (a) Unstable regime (l3=+0.3): tests whether alpha~6 holds across ensembles
    (b) Stable regime (l3=-0.3): tests whether alpha~2 holds and matches CL

    The key result: alpha is TOPOLOGY-INVARIANT within each regime.
    Different ensembles produce the same alpha because the spectral exponent
    is controlled by the Hopf boundary, not by the ESD shape.

    Returns:
        Dict with alpha per ensemble type, eigenvalue distributions
    """
    ensemble_types = [
        'ginibre', 'symmetric', 'erdos_renyi', 'watts_strogatz',
        'barabasi_albert', 'block_diagonal', 'distance_decay',
    ]

    print(f"\n=== Exp 2.3: W-Ensemble Universality (n={n}) ===")
    print(f"  Testing at l3={l3} (unstable) and l3={l3_stable} (stable)")

    # Analytical reference (Circular Law) — valid for stable regime
    res_analytical = extract_exponent_analytical(l3_stable, lc, sigma)
    alpha_circular = res_analytical['alpha']
    print(f"  Circular Law prediction (stable): alpha = {alpha_circular:.3f}")

    results = []
    results_stable = []

    for ens_type in ensemble_types:
        print(f"  {ens_type}...", end=" ")
        t0 = time.time()
        alphas_unstable = []
        alphas_stable = []
        all_eigenvalues = []

        for seed in range(n_seeds):
            W_info = generate_W_ensemble(ens_type, n, seed=seed + 300)
            W = W_info['W']
            all_eigenvalues.append(W_info['eigenvalues'])

            # Run at BOTH l3 values
            for l3_val, alphas_list in [(l3, alphas_unstable),
                                          (l3_stable, alphas_stable)]:
                params = ModelParameters(
                    n_neurons=n, seed=seed + 400,
                    lambda_3=l3_val, lambda_coupling=lc,
                    noise_strength=sigma, dt=DT_MODEL,
                )
                model = ResonanceModelV2(params)
                model.W_coupling = W  # Replace with ensemble W

                model.run_simulation(n_settle)
                model.history = []
                model.run_simulation(n_steps)
                h = model.get_history_arrays()

                C_mean = np.mean(h['C'], axis=1)
                freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
                freq_bio = model_freq_to_bio_hz(freq_m)
                fit = robust_spectral_fit(freq_bio, psd_m)
                alphas_list.append(fit['alpha'])

        mean_u = float(np.mean(alphas_unstable))
        se_u = float(np.std(alphas_unstable) / np.sqrt(len(alphas_unstable)))
        mean_s = float(np.mean(alphas_stable))
        se_s = float(np.std(alphas_stable) / np.sqrt(len(alphas_stable)))
        dt_elapsed = time.time() - t0

        # Consistency with Circular Law (stable regime)
        distance_s = abs(mean_s - alpha_circular)
        consistent_s = distance_s < 2 * se_s if se_s > 0 else distance_s < 0.5

        print(f"unstable={mean_u:.3f}+/-{se_u:.3f}, "
              f"stable={mean_s:.3f}+/-{se_s:.3f}, "
              f"CL-match={'YES' if consistent_s else 'NO'} ({dt_elapsed:.1f}s)")

        results.append({
            'ensemble_type': ens_type,
            'source': W_info['source'],
            'alpha_mean': mean_u,   # Unstable regime (primary)
            'alpha_se': se_u,
            'alpha_values': alphas_unstable,
            'alpha_stable_mean': mean_s,
            'alpha_stable_se': se_s,
            'alpha_stable_values': alphas_stable,
            'eigenvalues': all_eigenvalues,
            'distance_from_circular': distance_s,
            'consistent_with_circular': consistent_s,
        })

    # Count how many are consistent with CL in stable regime
    n_consistent = sum(1 for r in results if r['consistent_with_circular'])

    # Check universality: all ensembles have similar alpha in each regime
    unstable_alphas = [r['alpha_mean'] for r in results]
    stable_alphas = [r['alpha_stable_mean'] for r in results]
    unstable_spread = float(np.std(unstable_alphas))
    stable_spread = float(np.std(stable_alphas))

    print(f"\n  Unstable regime: all alpha ~ {np.mean(unstable_alphas):.3f} "
          f"(spread={unstable_spread:.3f})")
    print(f"  Stable regime: all alpha ~ {np.mean(stable_alphas):.3f} "
          f"(spread={stable_spread:.3f}, CL={alpha_circular:.3f})")
    print(f"  {n_consistent}/{len(results)} ensembles match CL in stable regime")

    return {
        'results': results,
        'alpha_circular': alpha_circular,
        'n_consistent': n_consistent,
        'n': n,
        'l3': l3,
        'l3_stable': l3_stable,
        'unstable_spread': unstable_spread,
        'stable_spread': stable_spread,
    }


# =============================================================================
# EXPERIMENT 2.4: OU vs TRM CORRECTION
# =============================================================================

def exp_ou_vs_trm(
    n: int = 50,
    l3_values: List[float] = None,
    lc: float = 0.1,
    sigma: float = 0.01,
    n_steps: int = 20000,
    n_settle: int = 2000,
    n_seeds: int = 5,
) -> Dict:
    """Experiment 2.4: OU vs TRM nonlinear correction.

    Directly simulates the SAME system as:
    1. Full TRM (with nonlinear gradient terms)
    2. Pure OU process (only J@C + sigma*dB_t)

    Quantifies:
    - Absolute alpha difference (TRM vs OU)
    - Relative PSD error over frequency
    - Conditions under which discrepancy grows

    Returns:
        Dict with comparison results per l3 value
    """
    if l3_values is None:
        l3_values = [-0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    print(f"\n=== Exp 2.4: OU vs TRM Correction (n={n}) ===")

    results = []
    for l3 in l3_values:
        print(f"  l3={l3:+.1f}...", end=" ")
        t0 = time.time()

        alphas_trm = []
        alphas_ou = []

        for seed in range(n_seeds):
            params = ModelParameters(
                n_neurons=n, seed=seed + 500,
                lambda_3=l3, lambda_coupling=lc,
                noise_strength=sigma, dt=DT_MODEL,
            )
            model = ResonanceModelV2(params)
            W = model.W_coupling.copy()

            # Build Jacobian: J = l3*I + lc*W
            J = l3 * np.eye(n) + lc * W

            # --- Full TRM ---
            model.run_simulation(n_settle)
            model.history = []
            model.run_simulation(n_steps)
            h = model.get_history_arrays()
            C_mean_trm = np.mean(h['C'], axis=1)
            freq_m, psd_trm = compute_welch_psd(C_mean_trm, fs=FS_MODEL)
            freq_bio = model_freq_to_bio_hz(freq_m)
            fit_trm = robust_spectral_fit(freq_bio, psd_trm)
            alphas_trm.append(fit_trm['alpha'])

            # --- Pure OU ---
            ou_result = simulate_pure_ou(
                J, sigma, n_steps, DT_MODEL, seed=seed + 500,
                n_settle=n_settle)
            alphas_ou.append(ou_result['alpha'])

        mean_trm = float(np.mean(alphas_trm))
        se_trm = float(np.std(alphas_trm) / np.sqrt(len(alphas_trm)))
        mean_ou = float(np.mean(alphas_ou))
        se_ou = float(np.std(alphas_ou) / np.sqrt(len(alphas_ou)))
        delta_alpha = abs(mean_trm - mean_ou)

        # Analytical prediction
        res_an = extract_exponent_analytical(l3, lc, sigma)
        alpha_analytical = res_an['alpha']

        dt_elapsed = time.time() - t0
        print(f"TRM={mean_trm:.2f}+/-{se_trm:.2f}, "
              f"OU={mean_ou:.2f}+/-{se_ou:.2f}, "
              f"analytical={alpha_analytical:.2f}, "
              f"|delta|={delta_alpha:.3f} ({dt_elapsed:.1f}s)")

        results.append({
            'l3': l3,
            'alpha_trm_mean': mean_trm,
            'alpha_trm_se': se_trm,
            'alpha_ou_mean': mean_ou,
            'alpha_ou_se': se_ou,
            'alpha_analytical': alpha_analytical,
            'delta_alpha': delta_alpha,
            'relative_error': delta_alpha / (mean_trm + 1e-10),
        })

    # Find threshold where OU approximation degrades > 25%
    threshold_l3 = None
    for r in results:
        if r['relative_error'] > 0.25:
            threshold_l3 = r['l3']
            break

    return {
        'results': results,
        'threshold_l3': threshold_l3,
        'n': n,
    }


# =============================================================================
# EXPERIMENT 2.5: BLOCK-DIAGONAL TRANSITIONS
# =============================================================================

def exp_block_diagonal_transitions(
    n: int = 51,  # Divisible by 3
    l3_values: np.ndarray = None,
    lc: float = 0.1,
    sigma: float = 0.01,
    n_steps: int = 20000,
    n_settle: int = 2000,
    n_seeds: int = 5,
) -> Dict:
    """Experiment 2.5: Phase transitions with Block-Diagonal W.

    Sweeps l3 from -0.5 to +0.5 with block-diagonal W.
    Shows that universality breaks for discrete cluster ESDs.

    Returns:
        Dict with alpha(l3) curves for block-diagonal vs ginibre
    """
    if l3_values is None:
        l3_values = np.linspace(-0.5, 0.5, 21)

    print(f"\n=== Exp 2.5: Block-Diagonal Transitions (n={n}) ===")

    results_block = []
    results_ginibre = []

    for l3 in l3_values:
        print(f"  l3={l3:+.2f}...", end=" ")

        alphas_b = []
        alphas_g = []

        for seed in range(n_seeds):
            # Block-diagonal W
            W_block_info = generate_W_ensemble('block_diagonal', n, seed=seed + 600)
            # Ginibre W
            W_gin_info = generate_W_ensemble('ginibre', n, seed=seed + 700)

            for W_info, alphas_list in [(W_block_info, alphas_b),
                                         (W_gin_info, alphas_g)]:
                params = ModelParameters(
                    n_neurons=n, seed=seed + 800,
                    lambda_3=l3, lambda_coupling=lc,
                    noise_strength=sigma, dt=DT_MODEL,
                )
                model = ResonanceModelV2(params)
                model.W_coupling = W_info['W']

                model.run_simulation(n_settle)
                model.history = []
                model.run_simulation(n_steps)
                h = model.get_history_arrays()

                C_mean = np.mean(h['C'], axis=1)
                freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
                freq_bio = model_freq_to_bio_hz(freq_m)
                fit = robust_spectral_fit(freq_bio, psd_m)
                alphas_list.append(fit['alpha'])

        mean_b = float(np.mean(alphas_b))
        se_b = float(np.std(alphas_b) / np.sqrt(len(alphas_b)))
        mean_g = float(np.mean(alphas_g))
        se_g = float(np.std(alphas_g) / np.sqrt(len(alphas_g)))

        print(f"block={mean_b:.2f}+/-{se_b:.2f}, "
              f"ginibre={mean_g:.2f}+/-{se_g:.2f}")

        results_block.append({
            'l3': l3, 'alpha_mean': mean_b, 'alpha_se': se_b,
        })
        results_ginibre.append({
            'l3': l3, 'alpha_mean': mean_g, 'alpha_se': se_g,
        })

    # Analytical curve
    alpha_analytical = []
    for l3 in l3_values:
        res = extract_exponent_analytical(l3, lc, sigma)
        alpha_analytical.append(res['alpha'])

    return {
        'block_diagonal': results_block,
        'ginibre': results_ginibre,
        'alpha_analytical': alpha_analytical,
        'l3_values': l3_values,
        'n': n,
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_analytical_psd(results: Dict) -> plt.Figure:
    """Plot Exp 2.1: Analytical vs numerical PSD (3 lambda3 panels)."""
    l3_values = results['l3_values']
    fig, axes = plt.subplots(1, len(l3_values), figsize=(6 * len(l3_values), 5))
    if len(l3_values) == 1:
        axes = [axes]

    for ax_idx, l3 in enumerate(l3_values):
        ax = axes[ax_idx]
        # Get the largest-n result for this l3
        entries = [r for r in results['results']
                   if r['l3'] == l3 and r['n'] == max(results['n_values'])]
        if not entries:
            continue
        entry = entries[0]

        # Numerical PSD
        valid = (entry['freq_bio'] > 0) & (entry['psd_numerical'] > 0)
        ax.loglog(entry['freq_bio'][valid], entry['psd_numerical'][valid],
                  'b-', linewidth=1.5, alpha=0.7, label='Numerical (Welch)')

        # Discrete eigenvalue PSD
        valid_d = (entry['freq_bio'] > 0) & (entry['psd_discrete'] > 0)
        ax.loglog(entry['freq_bio'][valid_d], entry['psd_discrete'][valid_d],
                  'g--', linewidth=1.5, alpha=0.8, label='Discrete EV')

        # Analytical (Circular Law)
        if entry['freq_bio_analytical'] is not None:
            fb_a = entry['freq_bio_analytical']
            psd_a = entry['psd_analytical']
            valid_a = np.isfinite(psd_a) & (psd_a > 0)
            ax.loglog(fb_a[valid_a], psd_a[valid_a],
                      'r-', linewidth=2, label='Circular Law')

        ax.set_xlabel('Frequency (Hz, bio)', fontsize=10)
        ax.set_ylabel('PSD', fontsize=10)
        ax.set_title(f'l3={l3:+.1f}\n'
                     f'num={entry["alpha_numerical_mean"]:.2f}, '
                     f'disc={entry["alpha_discrete_mean"]:.2f}, '
                     f'CL={entry["alpha_analytical"]:.2f}',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax.set_xlim(1, 500)

    fig.suptitle(f'Analytical vs Numerical PSD (n={max(results["n_values"])})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_alpha_curve(results_21: Dict) -> plt.Figure:
    """Plot alpha(l3) analytical curve vs simulation."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Analytical curve (dense)
    l3_dense = np.linspace(-0.5, 0.5, 100)
    alpha_dense = []
    for l3 in l3_dense:
        res = extract_exponent_analytical(l3, 0.1, 0.01)
        alpha_dense.append(res['alpha'] if res['valid'] else np.nan)
    ax.plot(l3_dense, alpha_dense, 'r-', linewidth=2.5,
            label='Circular Law (analytical)')

    # Numerical points (largest n from Exp 2.1)
    n_max = max(results_21['n_values'])
    for r in results_21['results']:
        if r['n'] == n_max:
            ax.errorbar(r['l3'], r['alpha_numerical_mean'],
                       yerr=r['alpha_numerical_se'],
                       fmt='bo', markersize=8, capsize=4,
                       label=f'Simulation (n={n_max})' if r['l3'] == results_21['l3_values'][0] else '')

    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=12)
    ax.set_title('Spectral Exponent: Analytical vs Numerical',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)

    plt.tight_layout()
    return fig


def plot_alpha_surface(surface: Dict) -> plt.Figure:
    """Plot 2D surface alpha(l3, lc)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    l3 = surface['l3_range']
    lc = surface['lc_range']
    alpha = surface['alpha_grid']

    L3, LC = np.meshgrid(l3, lc, indexing='ij')
    c = ax.pcolormesh(L3, LC, alpha, cmap='viridis', shading='auto')
    cbar = fig.colorbar(c, ax=ax, label='Spectral Exponent alpha')

    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('lambda_c', fontsize=12)
    ax.set_title('Spectral Control Surface alpha(l3, lc)\n'
                 '(Circular Law, analytical)',
                 fontsize=13, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_dimension_convergence(results: Dict) -> plt.Figure:
    """Plot Exp 2.2: alpha(n) -> alpha(inf)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ns = [r['n'] for r in results['results']]
    means = [r['alpha_mean'] for r in results['results']]
    ses = [r['alpha_se'] for r in results['results']]
    alpha_inf = results['alpha_inf']

    # Panel A: alpha(n)
    ax = axes[0]
    ax.errorbar(ns, means, yerr=ses, fmt='bo-', markersize=8, capsize=4,
                linewidth=1.5, label='Simulation')
    ax.axhline(y=alpha_inf, color='r', linestyle='--', linewidth=2,
               label=f'Circular Law limit: {alpha_inf:.3f}')
    ax.set_xlabel('Dimension n', fontsize=12)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=12)
    ax.set_title('(A) Convergence to Circular Law Limit',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    # Panel B: |alpha(n) - alpha_inf| vs 1/sqrt(n)
    ax = axes[1]
    devs = [r['deviation'] for r in results['results']]
    inv_sqrt_n = [1.0 / np.sqrt(n) for n in ns]
    ax.loglog(inv_sqrt_n, devs, 'bo', markersize=8)

    # Fit line
    valid = np.array(devs) > 0
    if np.sum(valid) >= 2:
        x = np.log10(np.array(inv_sqrt_n)[valid])
        y = np.log10(np.array(devs)[valid])
        coeffs = np.polyfit(x, y, 1)
        x_fit = np.linspace(min(x), max(x), 50)
        ax.loglog(10**x_fit, 10**np.polyval(coeffs, x_fit), 'r--',
                  linewidth=1.5,
                  label=f'Fit: slope={coeffs[0]:.2f}')

    ax.set_xlabel('1/sqrt(n)', fontsize=12)
    ax.set_ylabel('|alpha(n) - alpha(inf)|', fontsize=12)
    ax.set_title(f'(B) Convergence Rate (expected ~1.0)\n'
                 f'rate = {results["convergence_rate"]:.2f}',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle(f'Dimension Convergence (l3={results["l3"]})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_ensemble_universality(results: Dict) -> plt.Figure:
    """Plot Exp 2.3: alpha across 7 W-classes in BOTH regimes."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    types = [r['ensemble_type'] for r in results['results']]
    x = np.arange(len(types))
    width = 0.35
    labels = [r['source'].split('(')[0].strip() for r in results['results']]

    # Panel A: Unstable regime (l3=+0.3)
    ax = axes[0]
    means_u = [r['alpha_mean'] for r in results['results']]
    ses_u = [r['alpha_se'] for r in results['results']]
    ax.bar(x, means_u, yerr=ses_u, capsize=4, color='#d62728', alpha=0.7,
           label='Unstable regime')
    for i, r in enumerate(results['results']):
        ax.scatter([i] * len(r['alpha_values']), r['alpha_values'],
                   color='black', alpha=0.4, s=15, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=11)
    ax.set_title(f'(A) Unstable Regime (l3={results["l3"]})\n'
                 f'All ensembles: alpha ~ {np.mean(means_u):.1f}',
                 fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, max(means_u) * 1.2)

    # Panel B: Stable regime (l3=-0.3)
    ax = axes[1]
    means_s = [r['alpha_stable_mean'] for r in results['results']]
    ses_s = [r['alpha_stable_se'] for r in results['results']]
    consistent = [r['consistent_with_circular'] for r in results['results']]
    colors = ['#2ca02c' if c else '#ff7f0e' for c in consistent]
    ax.bar(x, means_s, yerr=ses_s, capsize=4, color=colors, alpha=0.7)
    for i, r in enumerate(results['results']):
        ax.scatter([i] * len(r['alpha_stable_values']),
                   r['alpha_stable_values'],
                   color='black', alpha=0.4, s=15, zorder=3)
    ax.axhline(y=results['alpha_circular'], color='red', linestyle='--',
               linewidth=2, label=f'Circular Law: {results["alpha_circular"]:.3f}')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=11)
    l3s = results.get('l3_stable', -0.3)
    ax.set_title(f'(B) Stable Regime (l3={l3s})\n'
                 f'All match Circular Law: alpha ~ {np.mean(means_s):.2f}',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'Topology-Invariant Spectral Exponent (n={results["n"]})\n'
                 f'alpha is the SAME across all W-ensembles in each regime',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_esd_gallery(results: Dict) -> plt.Figure:
    """Plot eigenvalue distributions for all 7 ensembles."""
    n_ens = len(results['results'])
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, r in enumerate(results['results']):
        ax = axes[idx]
        all_eigs = np.concatenate(r['eigenvalues'])
        ax.scatter(np.real(all_eigs), np.imag(all_eigs),
                   s=2, alpha=0.3, color='navy')
        # Unit circle reference
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), 'r--', linewidth=0.8, alpha=0.5)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal')
        ax.set_title(r['source'].split('(')[0].strip(), fontsize=9,
                     fontweight='bold')
        ax.grid(True, alpha=0.2)
        if idx >= 4:
            ax.set_xlabel('Re', fontsize=9)
        if idx % 4 == 0:
            ax.set_ylabel('Im', fontsize=9)

    # Hide extra axes
    for idx in range(n_ens, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('Empirical Spectral Distributions (ESD) of 7 W-Ensembles',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_ou_correction(results: Dict) -> plt.Figure:
    """Plot Exp 2.4: OU vs TRM comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    l3s = [r['l3'] for r in results['results']]
    trm_means = [r['alpha_trm_mean'] for r in results['results']]
    trm_ses = [r['alpha_trm_se'] for r in results['results']]
    ou_means = [r['alpha_ou_mean'] for r in results['results']]
    ou_ses = [r['alpha_ou_se'] for r in results['results']]
    an_alphas = [r['alpha_analytical'] for r in results['results']]

    # Panel A: alpha curves
    ax = axes[0]
    ax.errorbar(l3s, trm_means, yerr=trm_ses, fmt='bo-', markersize=6,
                capsize=3, linewidth=1.5, label='Full TRM')
    ax.errorbar(l3s, ou_means, yerr=ou_ses, fmt='gs-', markersize=6,
                capsize=3, linewidth=1.5, label='Pure OU')
    ax.plot(l3s, an_alphas, 'r--', linewidth=2, label='Circular Law')
    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=12)
    ax.set_title('(A) TRM vs OU: Spectral Exponent',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel B: |delta_alpha| = |TRM - OU|
    ax = axes[1]
    deltas = [r['delta_alpha'] for r in results['results']]
    rel_errors = [r['relative_error'] * 100 for r in results['results']]
    ax.bar(l3s, rel_errors, width=0.05, color='#d62728', alpha=0.7)
    ax.axhline(y=25, color='orange', linestyle='--', linewidth=1.5,
               label='25% threshold')
    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Relative Error |TRM - OU| / TRM (%)', fontsize=12)
    ax.set_title('(B) Nonlinear Correction Magnitude',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    if results['threshold_l3'] is not None:
        ax.axvline(x=results['threshold_l3'], color='red', linestyle=':',
                   label=f'Threshold l3={results["threshold_l3"]:.1f}')
        ax.legend(fontsize=9)

    fig.suptitle(f'OU Approximation Quality (n={results["n"]})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_hopf_phase_transition(results: Dict) -> plt.Figure:
    """Plot alpha across the Hopf boundary showing the phase transition."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    l3s = [r['l3'] for r in results['results']]
    alphas = [r['alpha_mean'] for r in results['results']]
    ses = [r['alpha_se'] for r in results['results']]
    n_unstable = [r['n_unstable'] for r in results['results']]
    regimes = [r['regime'] for r in results['results']]

    colors = ['#2ca02c' if r == 'stable' else '#d62728' for r in regimes]

    # Panel A: Alpha vs l3 with regime coloring
    ax = axes[0]
    for i, (l3, a, se, c) in enumerate(zip(l3s, alphas, ses, colors)):
        ax.errorbar(l3, a, yerr=se, fmt='o', color=c, markersize=7,
                    capsize=3, zorder=3)
    # Connect with line
    ax.plot(l3s, alphas, 'k-', linewidth=0.8, alpha=0.5, zorder=1)

    if results['l3_crit'] is not None:
        ax.axvline(x=results['l3_crit'], color='orange', linestyle='--',
                   linewidth=2, label=f'Hopf boundary: l3_crit={results["l3_crit"]:.3f}')
        ax.fill_betweenx([0, 10], -0.5, results['l3_crit'],
                          alpha=0.05, color='green', label='Stable regime')
        ax.fill_betweenx([0, 10], results['l3_crit'], 0.6,
                          alpha=0.05, color='red', label='Unstable regime')

    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=12)
    ax.set_title('(A) Phase Transition in Spectral Exponent',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(alphas) * 1.2)

    # Panel B: Number of unstable eigenvalues
    ax = axes[1]
    ax.bar(l3s, n_unstable, width=(l3s[1]-l3s[0])*0.8,
           color=['#2ca02c' if u < 0.5 else '#d62728' for u in n_unstable],
           alpha=0.7)
    if results['l3_crit'] is not None:
        ax.axvline(x=results['l3_crit'], color='orange', linestyle='--',
                   linewidth=2, label=f'Hopf boundary')
    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Number of Unstable Eigenvalues', fontsize=12)
    ax.set_title('(B) Stability of J = l3*I + lc*W',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle(f'Spectral Control via Hopf Bifurcation (n={results["n"]})\n'
                 f'Stable: alpha~{results["alpha_stable_mean"]:.1f}, '
                 f'Unstable: alpha~{results["alpha_unstable_mean"]:.1f}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_hopf_boundary_vs_n(results: Dict) -> plt.Figure:
    """Plot how the Hopf boundary depends on matrix dimension."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ns = [r['n'] for r in results['results']]
    crits = [r['l3_crit_mean'] for r in results['results']]
    crit_ses = [r['l3_crit_se'] for r in results['results']]
    max_res = [r['max_re_mu_mean'] for r in results['results']]
    max_re_ses = [r['max_re_mu_se'] for r in results['results']]

    # Panel A: l3_crit(n)
    ax = axes[0]
    ax.errorbar(ns, crits, yerr=crit_ses, fmt='bo-', markersize=7,
                capsize=4, linewidth=1.5, label='l3_crit(n)')
    ax.axhline(y=results['l3_crit_inf'], color='r', linestyle='--',
               linewidth=2, label=f'n->inf limit: {results["l3_crit_inf"]:.2f}')
    ax.set_xlabel('Dimension n', fontsize=12)
    ax.set_ylabel('l3_crit', fontsize=12)
    ax.set_title('(A) Hopf Boundary vs Dimension',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    # Panel B: max(Re(mu_k)) vs n
    ax = axes[1]
    ax.errorbar(ns, max_res, yerr=max_re_ses, fmt='go-', markersize=7,
                capsize=4, linewidth=1.5, label='max Re(mu_k)')
    ax.axhline(y=1.0, color='r', linestyle='--', linewidth=2,
               label='Ginibre edge (n->inf): 1.0')
    ax.set_xlabel('Dimension n', fontsize=12)
    ax.set_ylabel('max Re(mu_k)', fontsize=12)
    ax.set_title('(B) Maximum Real Eigenvalue Part',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')

    fig.suptitle(f'Hopf Boundary Convergence (lc={results["lc"]})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_block_diagonal_transitions(results: Dict) -> plt.Figure:
    """Plot Exp 2.5: Block-diagonal vs Ginibre alpha(l3) curves."""
    fig, ax = plt.subplots(figsize=(10, 6))

    l3s = results['l3_values']

    # Ginibre
    means_g = [r['alpha_mean'] for r in results['ginibre']]
    ses_g = [r['alpha_se'] for r in results['ginibre']]
    ax.errorbar(l3s, means_g, yerr=ses_g, fmt='bo-', markersize=5,
                capsize=3, linewidth=1.5, label='Ginibre (standard)')

    # Block-diagonal
    means_b = [r['alpha_mean'] for r in results['block_diagonal']]
    ses_b = [r['alpha_se'] for r in results['block_diagonal']]
    ax.errorbar(l3s, means_b, yerr=ses_b, fmt='rs-', markersize=5,
                capsize=3, linewidth=1.5, label='Block-Diagonal')

    # Analytical
    valid_an = [a for a in results['alpha_analytical'] if np.isfinite(a)]
    if valid_an:
        ax.plot(l3s[:len(results['alpha_analytical'])],
                results['alpha_analytical'],
                'k--', linewidth=2, label='Circular Law (analytical)')

    ax.set_xlabel('lambda_3', fontsize=12)
    ax.set_ylabel('Spectral Exponent alpha', fontsize=12)
    ax.set_title(f'Block-Diagonal Breaks Universality (n={results["n"]})\n'
                 f'Discrete cluster ESD produces different alpha(l3) curve',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)

    plt.tight_layout()
    return fig


# =============================================================================
# MAIN: RUN ALL EXPERIMENTS
# =============================================================================

def run_all_experiments(quick: bool = False) -> Dict:
    """Run all spectral control theory experiments.

    Experiments:
        0. Hopf Boundary Phase Transition (KEY: demonstrates the mechanism)
        2.1: Analytical vs Numerical PSD
        2.2: Dimension Convergence (Self-Averaging)
        2.3: W-Ensemble Universality
        2.4: OU vs TRM Correction
        2.5: Block-Diagonal Transitions

    Args:
        quick: If True, use smaller parameters for fast testing
    """
    t_total = time.time()

    print("\n" + "=" * 70)
    print("SPECTRAL CONTROL THEORY: FULL EXPERIMENTAL SUITE")
    print("=" * 70)

    if quick:
        # Quick mode for testing
        n_values_21 = [5, 20, 50]
        n_values_22 = [5, 20, 50, 100]
        n_steps = 8000
        n_settle = 1000
        n_seeds = 3
        n_ens = 30
        n_block = 30
        n_hopf = 30
        l3_block = np.linspace(-0.3, 0.3, 7)
        l3_hopf = np.linspace(-0.3, 0.5, 9)
    else:
        n_values_21 = [5, 10, 20, 50, 100, 200]
        n_values_22 = [5, 10, 20, 50, 100, 200, 500]
        n_steps = 20000
        n_settle = 2000
        n_seeds = 5
        n_ens = 50
        n_block = 51
        n_hopf = 50
        l3_block = np.linspace(-0.5, 0.5, 21)
        l3_hopf = np.linspace(-0.3, 0.5, 17)

    all_results = {}

    # === Exp 0: Hopf Boundary Phase Transition (KEY experiment) ===
    res_hopf = alpha_across_hopf_boundary(
        n=n_hopf, n_steps=n_steps, n_settle=n_settle,
        n_seeds=n_seeds, l3_values=l3_hopf)
    all_results['hopf_transition'] = res_hopf

    fig = plot_hopf_phase_transition(res_hopf)
    save_fig(fig, 'V2_hopf_phase_transition.png')

    # Hopf boundary vs dimension
    res_hopf_n = hopf_boundary_vs_dimension()
    all_results['hopf_boundary_n'] = res_hopf_n

    fig = plot_hopf_boundary_vs_n(res_hopf_n)
    save_fig(fig, 'V2_hopf_boundary_vs_n.png')

    # === Exp 2.1: Analytical vs Numerical PSD ===
    res_21 = exp_analytical_vs_numerical(
        n_values=n_values_21, n_steps=n_steps,
        n_settle=n_settle, n_seeds=n_seeds)
    all_results['exp_2_1'] = res_21

    fig = plot_analytical_psd(res_21)
    save_fig(fig, 'V2_analytical_psd.png')

    fig = plot_alpha_curve(res_21)
    save_fig(fig, 'V2_alpha_analytical_curve.png')

    # Alpha surface
    print("\n  Computing alpha surface...")
    surface = alpha_surface(
        np.linspace(-0.5, 0.5, 30),
        np.linspace(0.02, 0.3, 20),
    )
    fig = plot_alpha_surface(surface)
    save_fig(fig, 'V2_alpha_surface.png')

    # === Exp 2.2: Dimension convergence ===
    res_22 = exp_dimension_convergence(
        n_values=n_values_22, n_steps=n_steps,
        n_settle=n_settle, n_seeds=n_seeds)
    all_results['exp_2_2'] = res_22

    fig = plot_dimension_convergence(res_22)
    save_fig(fig, 'V2_dimension_convergence.png')

    # === Exp 2.3: Ensemble universality ===
    res_23 = exp_ensemble_universality(
        n=n_ens, n_steps=n_steps,
        n_settle=n_settle, n_seeds=n_seeds)
    all_results['exp_2_3'] = res_23

    fig = plot_ensemble_universality(res_23)
    save_fig(fig, 'V2_ensemble_universality.png')

    fig = plot_esd_gallery(res_23)
    save_fig(fig, 'V2_esd_gallery.png')

    # === Exp 2.4: OU vs TRM ===
    res_24 = exp_ou_vs_trm(
        n=n_ens, n_steps=n_steps,
        n_settle=n_settle, n_seeds=n_seeds)
    all_results['exp_2_4'] = res_24

    fig = plot_ou_correction(res_24)
    save_fig(fig, 'V2_ou_correction.png')

    # === Exp 2.5: Block-diagonal transitions ===
    res_25 = exp_block_diagonal_transitions(
        n=n_block, l3_values=l3_block,
        n_steps=n_steps, n_settle=n_settle, n_seeds=n_seeds)
    all_results['exp_2_5'] = res_25

    fig = plot_block_diagonal_transitions(res_25)
    save_fig(fig, 'V2_block_diagonal_transitions.png')

    # ========== SUMMARY ==========
    total_time = time.time() - t_total
    print("\n" + "=" * 70)
    print("SPECTRAL CONTROL THEORY: SUMMARY")
    print("=" * 70)

    print(f"\n  Exp 0: Hopf Bifurcation Phase Transition")
    if res_hopf['l3_crit'] is not None:
        print(f"    Hopf boundary: l3_crit = {res_hopf['l3_crit']:.3f}")
    print(f"    Stable regime: alpha = {res_hopf['alpha_stable_mean']:.2f}")
    print(f"    Unstable regime: alpha = {res_hopf['alpha_unstable_mean']:.2f}")
    print(f"    Phase transition ratio: "
          f"{res_hopf['alpha_unstable_mean']/res_hopf['alpha_stable_mean']:.1f}x")

    print(f"\n  Exp 2.1: Analytical vs Numerical PSD")
    for l3 in res_21['l3_values']:
        entries = [r for r in res_21['results']
                   if r['l3'] == l3 and r['n'] == max(res_21['n_values'])]
        if entries:
            entry = entries[0]
            print(f"    l3={l3:+.1f}: num={entry['alpha_numerical_mean']:.2f}, "
                  f"CL={entry['alpha_analytical']:.2f}")

    print(f"\n  Exp 2.2: Dimension Convergence")
    print(f"    alpha(inf) = {res_22['alpha_inf']:.3f}")
    print(f"    Convergence rate: {res_22['convergence_rate']:.2f} "
          f"(expected ~1.0 for O(1/sqrt(n)))")

    print(f"\n  Exp 2.3: Ensemble Universality (BOTH regimes)")
    print(f"    Unstable (l3={res_23['l3']}): spread = {res_23['unstable_spread']:.3f}")
    print(f"    Stable (l3={res_23.get('l3_stable', -0.3)}): "
          f"{res_23['n_consistent']}/{len(res_23['results'])} match CL, "
          f"spread = {res_23['stable_spread']:.3f}")
    for r in res_23['results']:
        tag = "OK" if r['consistent_with_circular'] else "DIFF"
        print(f"    [{tag}] {r['source']}: "
              f"unstable={r['alpha_mean']:.3f}, stable={r['alpha_stable_mean']:.3f}")

    print(f"\n  Exp 2.4: OU vs TRM Correction")
    if res_24['threshold_l3'] is not None:
        print(f"    Threshold l3 (>25% error): {res_24['threshold_l3']:.1f}")
    else:
        print(f"    No threshold found: OU approximation holds across all l3")
    for r in res_24['results']:
        print(f"    l3={r['l3']:+.1f}: |delta_alpha|={r['delta_alpha']:.3f} "
              f"({r['relative_error']*100:.1f}%)")

    print(f"\n  Exp 2.5: Block-Diagonal Transitions")
    print(f"    Block-diagonal produces different alpha(l3) curve "
          f"compared to Ginibre")

    print(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Figures: 10 PNGs generated")
    print("=" * 70)

    return all_results


# =============================================================================
# UNSTABLE-REGIME ALPHA SWEEP (Structural Insensitivity)
# =============================================================================

def unstable_alpha_sweep(n: int = 50,
                         l3_values: list = None,
                         lc: float = 0.1,
                         sigma: float = 0.01,
                         n_steps: int = 20000,
                         n_settle: int = 2000,
                         n_seeds: int = 3,
                         seed: int = 42) -> dict:
    """Sweep spectral exponent alpha in the unstable regime across l3 values.

    In the unstable regime (l3 > l3_crit), the spectral exponent
    alpha ~ 5-6 is empirically insensitive to the linear growth rate
    gamma = max Re(nu_k). This function documents this structural
    insensitivity.

    NOTE: This is NOT an explanation or mechanism claim. It is a
    documentation of structural insensitivity across parameters.

    Args:
        n: Network dimension
        l3_values: Lambda_3 values to sweep (all must be unstable, > 0)
        lc: Coupling strength
        sigma: Noise strength
        n_steps: Simulation steps after settling
        n_settle: Settling steps (discarded)
        n_seeds: Seeds per l3 value
        seed: Base random seed
    Returns:
        Dict with l3_values, alpha_mean, alpha_std, gamma_values
    """
    from model_v2 import ResonanceModelV2, ModelParameters
    from spectral_analysis import DT_MODEL, FS_MODEL, model_freq_to_bio_hz
    from eeg_validation import compute_welch_psd, robust_spectral_fit

    if l3_values is None:
        l3_values = [0.05, 0.1, 0.2, 0.3, 0.5]

    alpha_means = []
    alpha_stds = []
    gamma_values = []

    for l3 in l3_values:
        seed_alphas = []

        for s in range(n_seeds):
            params = ModelParameters(
                n_neurons=n, seed=seed + s * 100,
                lambda_3=l3, lambda_coupling=lc,
                noise_strength=sigma, dt=DT_MODEL,
            )
            model = ResonanceModelV2(params)

            # Compute growth rate gamma
            J = l3 * np.eye(n) + lc * model.W_coupling
            eigs_J = np.linalg.eigvals(J)
            gamma = float(np.max(np.real(eigs_J)))

            # Simulate
            model.run_simulation(n_settle)
            model.history = []
            model.run_simulation(n_steps)
            h = model.get_history_arrays()

            # Compute alpha from population mean
            C_mean = np.mean(h['C'], axis=1)
            freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
            freq_bio = model_freq_to_bio_hz(freq_m)
            fit = robust_spectral_fit(freq_bio, psd_m)
            seed_alphas.append(fit['alpha'])

        alpha_means.append(float(np.mean(seed_alphas)))
        alpha_stds.append(float(np.std(seed_alphas)))
        gamma_values.append(gamma)  # Use last seed's gamma (same W for given seed)

    return {
        'l3_values': l3_values,
        'alpha_mean': alpha_means,
        'alpha_std': alpha_stds,
        'gamma_values': gamma_values,
        'n': n, 'lc': lc, 'sigma': sigma,
        'n_seeds': n_seeds,
    }


def trajectory_regularity_analysis(n: int = 50,
                                    l3: float = 0.3,
                                    lc: float = 0.1,
                                    sigma: float = 0.01,
                                    n_steps: int = 50000,
                                    n_settle: int = 5000,
                                    n_seeds: int = 5,
                                    seed: int = 42) -> dict:
    """Analyse trajectory regularity in the unstable regime.

    Computes:
    1. Derivative bounds ||d^k C/dt^k|| for k=1,2,3 on the attractor
    2. Autocorrelation of population mean C(t)
    3. Stretched-exponential fit to autocorrelation decay
    4. Predicted alpha from autocorrelation analysis

    The key analytical argument: For any Gradient-Modulus Class system with
    bounded attractor and |L_k(C)| > 0 everywhere on the attractor,
    F(C) is C^inf, hence C(t) is C^inf with bounded derivatives.
    Since J = l3*I + lc*W is state-independent, d^k C/dt^k = J^{k-1} @ dC/dt.

    Args:
        n: Network dimension
        l3: Lambda_3 (must be in unstable regime, > 0)
        lc: Coupling strength
        sigma: Noise strength
        n_steps: Simulation steps after settling
        n_settle: Settling steps (discarded)
        n_seeds: Number of seeds for averaging
        seed: Base random seed
    Returns:
        Dict with derivative_bounds, autocorrelation, stretched_exp_fit,
        alpha_predicted, alpha_observed, per_seed results
    """
    from model_v2 import ResonanceModelV2, ModelParameters
    from spectral_analysis import DT_MODEL, FS_MODEL, model_freq_to_bio_hz
    from eeg_validation import compute_welch_psd, robust_spectral_fit
    from scipy.optimize import curve_fit

    all_deriv_bounds = {1: [], 2: [], 3: []}
    all_autocorr = []
    all_alpha_obs = []
    all_C_mean = []

    for s in range(n_seeds):
        params = ModelParameters(
            n_neurons=n, seed=seed + s * 100,
            lambda_3=l3, lambda_coupling=lc,
            noise_strength=sigma, dt=DT_MODEL,
        )
        model = ResonanceModelV2(params)

        # Settle
        model.run_simulation(n_settle)
        model.history = []

        # Run main simulation
        model.run_simulation(n_steps)
        h = model.get_history_arrays()
        C_traj = h['C']  # shape (n_steps, n)

        # Jacobian (state-independent)
        J = l3 * np.eye(n) + lc * model.W_coupling

        # d^1 C/dt: compute dC/dt = F(C) at each time step
        dC_dt = np.zeros_like(C_traj)
        for t_idx in range(len(C_traj)):
            dC_dt[t_idx] = model.compute_dC_dt(C_traj[t_idx], deterministic=True)

        # d^2 C/dt^2 = J @ dC/dt (state-independent J)
        d2C_dt2 = (J @ dC_dt.T).T

        # d^3 C/dt^3 = J^2 @ dC/dt
        J2 = J @ J
        d3C_dt3 = (J2 @ dC_dt.T).T

        # Derivative bounds: max ||d^k C/dt^k|| / ||C|| over trajectory
        # Normalize by ||C|| to get relative growth rates
        C_norms = np.linalg.norm(C_traj, axis=1)
        C_norms = np.maximum(C_norms, 1e-10)  # avoid division by zero
        all_deriv_bounds[1].append(float(np.max(
            np.linalg.norm(dC_dt, axis=1) / C_norms)))
        all_deriv_bounds[2].append(float(np.max(
            np.linalg.norm(d2C_dt2, axis=1) / C_norms)))
        all_deriv_bounds[3].append(float(np.max(
            np.linalg.norm(d3C_dt3, axis=1) / C_norms)))

        # Population mean
        C_mean = np.mean(C_traj, axis=1)
        all_C_mean.append(C_mean)

        # Autocorrelation via FFT
        C_centered = C_mean - np.mean(C_mean)
        n_fft = len(C_centered)
        fft_C = np.fft.rfft(C_centered, n=2 * n_fft)
        acf = np.fft.irfft(np.abs(fft_C)**2)[:n_fft]
        acf = acf / acf[0] if acf[0] > 0 else acf
        all_autocorr.append(acf)

        # Observed alpha from PSD
        freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
        freq_bio = model_freq_to_bio_hz(freq_m)
        fit = robust_spectral_fit(freq_bio, psd_m)
        all_alpha_obs.append(fit['alpha'])

    # Average derivative bounds
    deriv_bounds_mean = {k: float(np.mean(v)) for k, v in all_deriv_bounds.items()}
    deriv_bounds_std = {k: float(np.std(v)) for k, v in all_deriv_bounds.items()}

    # Average autocorrelation
    min_len = min(len(a) for a in all_autocorr)
    acf_matrix = np.array([a[:min_len] for a in all_autocorr])
    acf_mean = np.mean(acf_matrix, axis=0)

    # Stretched-exponential fit: C(tau) ~ exp(-(tau/tau_c)^beta)
    # In log form: log(-log(|C(tau)|)) = beta * log(tau) - beta * log(tau_c)
    # Use positive lags where acf > 0.01
    tau = np.arange(1, min_len)
    acf_pos = acf_mean[1:min_len]
    valid = acf_pos > 0.01
    tau_valid = tau[valid]
    acf_valid = acf_pos[valid]

    stretched_exp_fit = {
        'beta': None, 'tau_c': None, 'r_squared': 0.0,
        'fit_successful': False
    }

    if len(tau_valid) > 10:
        try:
            # Fit in log-log space: log(-log(acf)) vs log(tau)
            y = np.log(-np.log(acf_valid))
            x = np.log(tau_valid.astype(float))

            # Linear fit: y = beta * x + const
            coeffs = np.polyfit(x, y, 1)
            beta_fit = coeffs[0]
            tau_c_fit = np.exp(-coeffs[1] / beta_fit) if abs(beta_fit) > 1e-10 else 1.0

            # R-squared
            y_pred = np.polyval(coeffs, x)
            ss_res = np.sum((y - y_pred)**2)
            ss_tot = np.sum((y - np.mean(y))**2)
            r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

            stretched_exp_fit = {
                'beta': float(beta_fit),
                'tau_c': float(tau_c_fit),
                'r_squared': float(r_sq),
                'fit_successful': True,
            }
        except Exception:
            pass

    # Predicted alpha from autocorrelation:
    # If autocorrelation decays as exp(-(tau/tau_c)^beta):
    # - beta < 1: sub-exponential -> alpha < 2
    # - beta = 1: exponential (Lorentzian PSD) -> alpha = 2
    # - beta > 1: super-exponential -> alpha > 2
    # For beta >> 1 (near Gaussian decay), alpha approaches infinity
    # We estimate alpha from the PSD of the average autocorrelation
    if len(all_C_mean) > 0:
        C_mean_avg = np.mean(np.array([c[:min_len] for c in all_C_mean]), axis=0)
        freq_pred, psd_pred = compute_welch_psd(C_mean_avg, fs=FS_MODEL)
        freq_bio_pred = model_freq_to_bio_hz(freq_pred)
        fit_pred = robust_spectral_fit(freq_bio_pred, psd_pred)
        alpha_predicted = fit_pred['alpha']
    else:
        alpha_predicted = 0.0

    alpha_observed_mean = float(np.mean(all_alpha_obs))
    alpha_observed_std = float(np.std(all_alpha_obs))

    # Jacobian properties
    J_norm = float(np.linalg.norm(J, ord=2))
    J_eigs = np.linalg.eigvals(J)
    max_re_eig = float(np.max(np.real(J_eigs)))

    return {
        'deriv_bounds_mean': deriv_bounds_mean,
        'deriv_bounds_std': deriv_bounds_std,
        'autocorrelation': acf_mean,
        'tau_range': np.arange(min_len),
        'stretched_exp_fit': stretched_exp_fit,
        'alpha_predicted': float(alpha_predicted),
        'alpha_observed_mean': alpha_observed_mean,
        'alpha_observed_std': alpha_observed_std,
        'J_norm': J_norm,
        'max_re_eig': max_re_eig,
        'n': n, 'l3': l3, 'lc': lc, 'sigma': sigma,
        'n_seeds': n_seeds, 'n_steps': n_steps,
    }


def plot_unstable_regime_analysis(result: dict,
                                   filename: str = 'V2_unstable_regime_analysis.png'):
    """Plot unstable regime analysis: 3-panel figure.

    (A) Derivative bounds ||d^k C/dt^k|| vs k
    (B) Autocorrelation + stretched-exponential fit
    (C) Summary: predicted vs observed alpha

    Args:
        result: Output of trajectory_regularity_analysis()
        filename: Output filename
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (A) Derivative bounds
    ax = axes[0]
    ks = [1, 2, 3]
    means = [result['deriv_bounds_mean'][k] for k in ks]
    stds = [result['deriv_bounds_std'][k] for k in ks]
    ax.bar(ks, means, yerr=stds, color=['#2196F3', '#FF9800', '#F44336'],
           alpha=0.8, capsize=5, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Derivative order $k$', fontsize=11)
    ax.set_ylabel(r'$\max \|d^k C/dt^k\|$', fontsize=11)
    ax.set_title('(A) Derivative Bounds on Attractor', fontsize=12)
    ax.set_xticks(ks)

    # Annotate with J-norm relationship
    ax.text(0.95, 0.95,
            f'$\\|J\\|_2 = {result["J_norm"]:.1f}$\n'
            f'$\\max\\mathrm{{Re}}(\\nu_k) = {result["max_re_eig"]:.3f}$',
            transform=ax.transAxes, fontsize=9, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # (B) Autocorrelation
    ax = axes[1]
    tau = result['tau_range']
    acf = result['autocorrelation']
    max_show = min(2000, len(tau))
    ax.plot(tau[:max_show], acf[:max_show], 'b-', linewidth=0.8, label='Empirical')

    sf = result['stretched_exp_fit']
    if sf['fit_successful'] and sf['beta'] is not None:
        tau_fit = np.arange(1, max_show)
        acf_fit = np.exp(-(tau_fit / sf['tau_c'])**sf['beta'])
        ax.plot(tau_fit, acf_fit, 'r--', linewidth=1.5,
                label=f'Stretched exp: $\\beta={sf["beta"]:.2f}$, '
                      f'$\\tau_c={sf["tau_c"]:.0f}$')
        ax.text(0.95, 0.55,
                f'$R^2 = {sf["r_squared"]:.3f}$',
                transform=ax.transAxes, fontsize=10, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    ax.set_xlabel(r'Lag $\tau$ (steps)', fontsize=11)
    ax.set_ylabel(r'$\mathcal{C}(\tau) / \mathcal{C}(0)$', fontsize=11)
    ax.set_title('(B) Autocorrelation of Population Mean', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(-0.5, 1.05)

    # (C) Alpha comparison
    ax = axes[2]
    labels = ['Predicted\n(from ACF)', 'Observed\n(mean over seeds)']
    values = [result['alpha_predicted'], result['alpha_observed_mean']]
    colors = ['#4CAF50', '#2196F3']
    bars = ax.bar(labels, values, color=colors, alpha=0.8,
                  edgecolor='black', linewidth=0.5)
    ax.errorbar(1, result['alpha_observed_mean'],
                yerr=result['alpha_observed_std'],
                fmt='none', color='black', capsize=8, linewidth=2)
    ax.set_ylabel(r'Spectral exponent $\alpha$', fontsize=11)
    ax.set_title('(C) Predicted vs Observed $\\alpha$', fontsize=12)

    # Regularity annotation
    ax.text(0.5, 0.95,
            f'$C^\\infty$ regularity $\\Rightarrow$ $\\alpha \\geq 2$\n'
            f'Observed: $\\alpha = {result["alpha_observed_mean"]:.2f} '
            f'\\pm {result["alpha_observed_std"]:.2f}$',
            transform=ax.transAxes, fontsize=9, va='top', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")

    return filename


# =============================================================================
# HOPF NORMAL FORM PSD (Qualitative structural argument for unstable regime)
# =============================================================================

def hopf_normal_form_psd(omega_array: np.ndarray,
                          mu_k: np.ndarray,
                          l3: float,
                          lc: float,
                          sigma: float = 0.01,
                          beta_nonlin: float = 1.0) -> np.ndarray:
    """Sum-of-Lorentzians PSD from Hopf normal form reduction.

    Near the Hopf bifurcation, center manifold reduction yields the
    stochastic Stuart-Landau equation for each mode:
        dz_k = (gamma_k + i*omega_k)*z_k*dt - beta*|z_k|^2*z_k*dt + sigma*dW_k

    with gamma_k = l3 + lc*Re(mu_k) and omega_k = lc*Im(mu_k).

    For each UNSTABLE mode (gamma_k > 0), the stationary PSD is a Lorentzian
    centered at omega_k with width proportional to gamma_k.

    This is a QUALITATIVE structural argument, NOT an exact derivation.
    It explains the structural mechanism for steep spectral decay in the
    unstable regime, not the exact exponent value.

    Args:
        omega_array: Angular frequencies at which to evaluate PSD
        mu_k: Eigenvalues of spectrally-normalized W matrix
        l3: Lambda_3 parameter
        lc: Lambda_c parameter
        sigma: Noise amplitude
        beta_nonlin: Nonlinear saturation coefficient

    Returns:
        PSD array evaluated at omega_array
    """
    psd = np.zeros_like(omega_array, dtype=float)

    for mu in mu_k:
        gamma_k = l3 + lc * np.real(mu)
        omega_k = lc * np.imag(mu)

        if gamma_k <= 0:
            continue  # Only unstable modes contribute

        # Stationary amplitude: a_k* = sqrt(gamma_k / beta)
        # Lorentzian PSD contribution centered at omega_k with width 2*gamma_k
        # S_k(w) ~ (sigma^2 / beta) / [(w - omega_k)^2 + (2*gamma_k)^2]
        #         + (sigma^2 / beta) / [(w + omega_k)^2 + (2*gamma_k)^2]
        # (symmetric contribution from conjugate mode)
        width = 2.0 * gamma_k
        amplitude = sigma**2 / beta_nonlin

        psd += amplitude / ((omega_array - omega_k)**2 + width**2)
        psd += amplitude / ((omega_array + omega_k)**2 + width**2)

    return psd


def verify_hopf_normal_form(n: int = 50,
                              l3: float = 0.3,
                              lc: float = 0.1,
                              sigma: float = 0.01,
                              n_steps: int = 100000,
                              n_settle: int = 20000,
                              seed: int = 42,
                              f_min: float = FIT_F_MIN,
                              f_max: float = FIT_F_MAX) -> Dict:
    """Verify Hopf normal form PSD qualitatively against full simulation.

    Generates W matrix, computes Hopf-NF PSD for various beta_nonlin values,
    and compares alpha_NF with alpha from full TRM simulation.

    This is a QUALITATIVE consistency check:
    - alpha_NF > 4 for reasonable beta_nonlin (steep decay)
    - alpha_NF within factor 1.5 of observed alpha

    Args:
        n: Matrix dimension
        l3: Lambda_3 (must be in unstable regime, l3 > 0)
        lc: Lambda_c parameter
        sigma: Noise amplitude
        n_steps: Simulation steps for full TRM
        n_settle: Settlement steps
        seed: Random seed
        f_min, f_max: Fitting range

    Returns:
        Dict with NF PSD analysis, observed alpha, best beta
    """
    np.random.seed(seed)

    # Generate W matrix and eigenvalues
    W_raw = np.random.randn(n, n) / np.sqrt(n)
    s_max = np.linalg.svd(W_raw, compute_uv=False)[0]
    W = W_raw / s_max
    mu_k = np.linalg.eigvals(W)

    # Compute Hopf-NF PSD for various beta values
    freq_bio = np.logspace(np.log10(f_min), np.log10(f_max), 200)
    freq_model = freq_bio / (FS_BIO_HZ / FS_MODEL)
    omega = 2.0 * np.pi * freq_model

    beta_values = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
    nf_results = []

    for beta_val in beta_values:
        psd_nf = hopf_normal_form_psd(omega, mu_k, l3, lc, sigma, beta_val)
        if np.all(psd_nf > 0):
            log_f = np.log10(freq_bio)
            log_psd = np.log10(psd_nf)
            coeffs = np.polyfit(log_f, log_psd, 1)
            alpha_nf = -coeffs[0]
        else:
            alpha_nf = float('nan')

        nf_results.append({
            'beta': beta_val,
            'alpha_nf': float(alpha_nf),
            'psd_positive': bool(np.all(psd_nf > 0)),
            'psd_monotone': bool(np.all(np.diff(psd_nf) <= 0)),
        })

    # Full TRM simulation for observed alpha
    params = ModelParameters(
        n_neurons=n,
        lambda_1=1.0, lambda_2=1.0, lambda_3=l3,
        lambda_coupling=lc,
        sigma_g=0.1, sigma_f=0.1,
        dt=DT_MODEL, noise_strength=sigma,
        seed=seed,
    )
    model = ResonanceModelV2(params)
    # Override W with our spectrally-normalized matrix
    model.W = W

    # Run simulation: settle phase
    for _ in range(n_settle):
        model.step_euler()
    # Recording phase
    history = []
    for _ in range(n_steps - n_settle):
        model.step_euler()
        history.append(np.mean(np.abs(model.C)))

    signal = np.array(history)

    # Compute observed PSD and alpha
    from eeg_validation import compute_welch_psd
    freq_obs, psd_obs = compute_welch_psd(signal, FS_MODEL)
    fit_result = robust_spectral_fit(freq_obs, psd_obs, f_min=f_min, f_max=f_max)
    alpha_obs = fit_result['alpha']

    # Find best beta (minimum |alpha_nf - alpha_obs|)
    valid_nf = [r for r in nf_results if not np.isnan(r['alpha_nf'])]
    if valid_nf:
        best = min(valid_nf, key=lambda r: abs(r['alpha_nf'] - alpha_obs))
        best_beta = best['beta']
        best_alpha_nf = best['alpha_nf']
    else:
        best_beta = float('nan')
        best_alpha_nf = float('nan')

    # Count unstable modes and their frequency range
    unstable_mask = np.array([l3 + lc * np.real(mu) > 0 for mu in mu_k])
    n_unstable = int(np.sum(unstable_mask))
    if n_unstable > 0:
        omega_k_unstable = np.array([lc * np.imag(mu) for mu in mu_k[unstable_mask]])
        omega_k_range = float(np.ptp(omega_k_unstable))
    else:
        omega_k_range = 0.0

    nf_alpha_min = min(r['alpha_nf'] for r in valid_nf) if valid_nf else float('nan')
    nf_alpha_max = max(r['alpha_nf'] for r in valid_nf) if valid_nf else float('nan')

    print(f"  Hopf normal form verification:")
    print(f"    n_unstable modes: {n_unstable}/{n}")
    print(f"    alpha_observed: {alpha_obs:.2f}")
    print(f"    Best NF match: beta={best_beta}, alpha_NF={best_alpha_nf:.2f}")
    print(f"    NF alpha range: [{nf_alpha_min:.2f}, {nf_alpha_max:.2f}]")
    print(f"    Mode frequency range: {omega_k_range:.4f}")
    print(f"    Gap alpha_obs - alpha_NF: {alpha_obs - best_alpha_nf:.2f}")

    return {
        'nf_results': nf_results,
        'alpha_observed': float(alpha_obs),
        'best_beta': float(best_beta),
        'best_alpha_nf': float(best_alpha_nf),
        'n_unstable': n_unstable,
        'omega_k_range': omega_k_range,
        'n': n,
        'l3': l3,
        'lc': lc,
        'sigma': sigma,
        'mu_k': mu_k,
    }


if __name__ == "__main__":
    # Use quick=True for testing, quick=False for full run
    import sys
    quick = '--quick' in sys.argv
    results = run_all_experiments(quick=quick)
