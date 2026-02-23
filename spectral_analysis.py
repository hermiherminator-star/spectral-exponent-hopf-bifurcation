"""
Spectral Analysis and Biological Timescale Mapping for the TRM.

Computes power spectral density (PSD) of the model dynamics and establishes
a mapping between model time units and biological timescales.

Timescale convention:
    dt = 0.01 model units = 1 ms biological time
    => memory_window = 50 steps = 50 ms (beta-band, ~20 Hz)
    => sigma_g = sigma_f = 10 steps = 10 ms (gamma range, ~100 Hz)
    => Nyquist frequency = 1/(2*dt) = 500 Hz (biologically plausible)

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from typing import Dict, List, Tuple
from scipy.signal import welch

from model_v2 import ResonanceModelV2, ModelParameters

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# TIMESCALE MAPPING
# =============================================================================

# Convention: 1 model time unit = 100 ms => dt=0.01 = 1 ms
DT_MODEL = 0.01          # model step size
DT_BIO_MS = 1.0          # biological equivalent in ms
FS_MODEL = 1.0 / DT_MODEL   # model sampling frequency (100 Hz in model units)
FS_BIO_HZ = 1000.0       # biological sampling frequency = 1000 Hz


def model_freq_to_bio_hz(freq_model: np.ndarray) -> np.ndarray:
    """Convert model frequency to biological Hz."""
    return freq_model * (FS_BIO_HZ / FS_MODEL)


# =============================================================================
# POWER SPECTRAL DENSITY
# =============================================================================

def compute_power_spectrum(
    params: ModelParameters = None,
    n_steps: int = 10000,
    n_settle: int = 1000,
    nperseg: int = 1024,
) -> Dict:
    """
    Compute power spectral density of model dynamics.

    Returns PSD of:
    - Mean C(t) (population average)
    - A(t) (coherence)
    - Individual C_j(t)

    Also fits 1/f^alpha exponent in log-log space.
    """
    if params is None:
        params = ModelParameters(n_neurons=5, seed=42)

    model = ResonanceModelV2(params)

    # Settle
    model.run_simulation(n_settle)
    model.history = []  # Clear settle history

    # Main simulation
    model.run_simulation(n_steps)
    h = model.get_history_arrays()

    C = h['C']          # (n_steps, n_neurons)
    coh = h['coherence']  # (n_steps,)

    # Population mean
    C_mean = np.mean(C, axis=1)

    # PSD via Welch's method
    fs = FS_MODEL  # model sampling frequency

    freq_C, psd_C = welch(C_mean, fs=fs, nperseg=min(nperseg, len(C_mean)))
    freq_A, psd_A = welch(coh, fs=fs, nperseg=min(nperseg, len(coh)))

    # Individual neuron PSDs
    psd_neurons = []
    for j in range(params.n_neurons):
        freq_j, psd_j = welch(C[:, j], fs=fs, nperseg=min(nperseg, len(C[:, j])))
        psd_neurons.append(psd_j)
    psd_neurons = np.array(psd_neurons)

    # Convert to biological frequencies
    freq_bio_C = model_freq_to_bio_hz(freq_C)
    freq_bio_A = model_freq_to_bio_hz(freq_A)

    # Fit 1/f^alpha exponent (in log-log space, excluding DC and very high freq)
    alpha_C, fit_C = _fit_spectral_exponent(freq_C, psd_C)
    alpha_A, fit_A = _fit_spectral_exponent(freq_A, psd_A)

    # Band power (in biological Hz)
    delta_power = _bandpower(freq_bio_C, psd_C, 1, 4)
    theta_power = _bandpower(freq_bio_C, psd_C, 4, 8)
    alpha_power = _bandpower(freq_bio_C, psd_C, 8, 13)
    beta_power = _bandpower(freq_bio_C, psd_C, 13, 30)
    gamma_power = _bandpower(freq_bio_C, psd_C, 30, 100)

    return {
        'freq_model_C': freq_C,
        'freq_model_A': freq_A,
        'freq_bio_C': freq_bio_C,
        'freq_bio_A': freq_bio_A,
        'psd_C': psd_C,
        'psd_A': psd_A,
        'psd_neurons': psd_neurons,
        'alpha_C': alpha_C,
        'alpha_A': alpha_A,
        'fit_C': fit_C,
        'fit_A': fit_A,
        'band_power': {
            'delta': delta_power,
            'theta': theta_power,
            'alpha': alpha_power,
            'beta': beta_power,
            'gamma': gamma_power,
        },
    }


def _fit_spectral_exponent(freq: np.ndarray, psd: np.ndarray,
                            f_min: float = 0.5, f_max: float = None) -> Tuple[float, np.ndarray]:
    """Fit 1/f^alpha exponent in log-log space."""
    if f_max is None:
        f_max = freq[-1] * 0.5

    mask = (freq >= f_min) & (freq <= f_max) & (psd > 0) & (freq > 0)
    if np.sum(mask) < 5:
        return 0.0, np.zeros_like(freq)

    log_f = np.log10(freq[mask])
    log_psd = np.log10(psd[mask])

    # Linear fit in log-log space: log(PSD) = -alpha * log(f) + const
    coeffs = np.polyfit(log_f, log_psd, 1)
    alpha = -coeffs[0]  # Negative because PSD ~ 1/f^alpha

    # Generate fit line for all frequencies
    fit = np.zeros_like(psd)
    valid = freq > 0
    fit[valid] = 10 ** np.polyval(coeffs, np.log10(freq[valid]))

    return alpha, fit


def _bandpower(freq: np.ndarray, psd: np.ndarray,
               f_low: float, f_high: float) -> float:
    """Compute band power between f_low and f_high Hz."""
    mask = (freq >= f_low) & (freq <= f_high)
    if not np.any(mask):
        return 0.0
    # np.trapz removed in numpy 2.0+; use np.trapezoid if available
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    return _trapz(psd[mask], freq[mask])


# =============================================================================
# REGIME COMPARISON
# =============================================================================

def spectral_regime_comparison(
    n_steps: int = 10000,
    n_settle: int = 1000,
    n_neurons: int = 5,
    seed: int = 42,
) -> Dict:
    """
    Compare PSD across three dynamical regimes.

    Returns PSD for past-dominated, balanced, and future-dominated regimes.
    """
    regimes = [
        ("Past-dominated", 0.8, 0.2),
        ("Balanced", 0.5, 0.5),
        ("Future-dominated", 0.2, 0.8),
    ]

    results = []
    for r_name, lam1, lam2 in regimes:
        params = ModelParameters(
            n_neurons=n_neurons, seed=seed,
            lambda_1=lam1, lambda_2=lam2,
            lambda_3=0.3, lambda_coupling=0.1,
            noise_strength=0.01, dt=0.01,
        )
        psd_result = compute_power_spectrum(params, n_steps, n_settle)
        psd_result['regime_name'] = r_name
        results.append(psd_result)

    return {'regimes': results}


# =============================================================================
# PLOTTING
# =============================================================================

def plot_power_spectrum(psd_result: Dict):
    """Plot PSD with biological frequency axis and exponent fit."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Panel A: Population mean PSD ---
    ax = axes[0]
    freq_bio = psd_result['freq_bio_C']
    psd = psd_result['psd_C']
    valid = (freq_bio > 0) & (psd > 0)

    ax.loglog(freq_bio[valid], psd[valid], 'b-', linewidth=1.5,
              label='Population mean C(t)')

    # Fit line
    fit = psd_result['fit_C']
    fit_valid = valid & (fit > 0)
    if np.any(fit_valid):
        ax.loglog(freq_bio[fit_valid], fit[fit_valid], 'r--', linewidth=1.5,
                  label=f'Fit: 1/f^{{{psd_result["alpha_C"]:.2f}}}')

    # Mark biological bands
    band_colors = {'delta': '#88ccee', 'theta': '#44aa99', 'alpha': '#117733',
                   'beta': '#ddcc77', 'gamma': '#cc6677'}
    band_ranges = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
                   'beta': (13, 30), 'gamma': (30, 100)}
    ylim = ax.get_ylim()
    for band, (f_lo, f_hi) in band_ranges.items():
        ax.axvspan(f_lo, f_hi, alpha=0.1, color=band_colors[band])
        ax.text(np.sqrt(f_lo * f_hi), ylim[1] * 0.5, band,
                fontsize=8, ha='center', va='bottom', color=band_colors[band],
                fontweight='bold')

    ax.set_xlabel('Frequency (Hz, biological)', fontsize=11)
    ax.set_ylabel('Power Spectral Density', fontsize=11)
    ax.set_title(f'(A) PSD of Population Mean\n'
                 f'Spectral exponent: {psd_result["alpha_C"]:.2f}',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim(0.5, 500)

    # --- Panel B: Coherence PSD ---
    ax = axes[1]
    freq_bio_A = psd_result['freq_bio_A']
    psd_A = psd_result['psd_A']
    valid_A = (freq_bio_A > 0) & (psd_A > 0)

    ax.loglog(freq_bio_A[valid_A], psd_A[valid_A], 'g-', linewidth=1.5,
              label='Coherence A(t)')

    fit_A = psd_result['fit_A']
    fit_valid_A = valid_A & (fit_A > 0)
    if np.any(fit_valid_A):
        ax.loglog(freq_bio_A[fit_valid_A], fit_A[fit_valid_A], 'r--', linewidth=1.5,
                  label=f'Fit: 1/f^{{{psd_result["alpha_A"]:.2f}}}')

    # Individual neurons (faded)
    for j in range(psd_result['psd_neurons'].shape[0]):
        psd_j = psd_result['psd_neurons'][j]
        valid_j = valid & (psd_j > 0)
        ax.loglog(freq_bio[valid_j], psd_j[valid_j], '-', color='gray',
                  alpha=0.3, linewidth=0.5)

    ax.set_xlabel('Frequency (Hz, biological)', fontsize=11)
    ax.set_ylabel('Power Spectral Density', fontsize=11)
    ax.set_title(f'(B) PSD of Coherence + Individual Neurons\n'
                 f'Coherence exponent: {psd_result["alpha_A"]:.2f}',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim(0.5, 500)

    fig.suptitle('Power Spectral Density with Biological Timescale Mapping\n'
                 '(Convention: dt=0.01 = 1 ms)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_spectral_regimes(regime_results: Dict):
    """Plot PSD comparison across three regimes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = ['#d62728', '#2ca02c', '#1f77b4']
    regimes = regime_results['regimes']

    # --- Panel A: Population PSD ---
    ax = axes[0]
    for r_idx, r in enumerate(regimes):
        freq_bio = r['freq_bio_C']
        psd = r['psd_C']
        valid = (freq_bio > 0) & (psd > 0)
        ax.loglog(freq_bio[valid], psd[valid], '-', color=colors[r_idx],
                  linewidth=1.5,
                  label=f'{r["regime_name"]} (a={r["alpha_C"]:.2f})')

    ax.set_xlabel('Frequency (Hz, biological)', fontsize=11)
    ax.set_ylabel('Power Spectral Density', fontsize=11)
    ax.set_title('(A) Population PSD by Regime', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim(0.5, 500)

    # --- Panel B: Band power comparison ---
    ax = axes[1]
    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    x = np.arange(len(bands))
    width = 0.25

    for r_idx, r in enumerate(regimes):
        powers = [r['band_power'][b] for b in bands]
        # Normalize to total power for comparison
        total = sum(powers) + 1e-30
        powers_norm = [p / total for p in powers]
        ax.bar(x + (r_idx - 1) * width, powers_norm, width,
               color=colors[r_idx], alpha=0.8,
               label=r['regime_name'])

    ax.set_xticks(x)
    ax.set_xticklabels([b.capitalize() for b in bands])
    ax.set_xlabel('Frequency Band', fontsize=11)
    ax.set_ylabel('Normalized Band Power', fontsize=11)
    ax.set_title('(B) Band Power Distribution by Regime',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Spectral Properties: Regime Comparison\n'
                 '(Biological timescale: dt=0.01 = 1 ms)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("SPECTRAL ANALYSIS + BIOLOGICAL TIMESCALE MAPPING")
    print("=" * 70)
    t_start = time.time()

    # --- Timescale calibration table ---
    print("\n[Timescale Calibration]")
    print("-" * 50)
    print(f"  dt = {DT_MODEL} model units = {DT_BIO_MS} ms")
    print(f"  memory_window = 50 steps = 50 ms (~20 Hz beta cycle)")
    print(f"  sigma_g = sigma_f = 10 steps = 10 ms (~100 Hz gamma range)")
    print(f"  Nyquist = {FS_BIO_HZ / 2:.0f} Hz")
    print(f"  Sampling rate = {FS_BIO_HZ:.0f} Hz")

    # --- PSD at default parameters ---
    print("\n[Phase 1] Power Spectral Density (default params, 10000 steps)")
    print("-" * 50)
    t1 = time.time()
    psd_result = compute_power_spectrum(n_steps=10000, n_settle=1000)
    print(f"  Duration: {time.time() - t1:.1f}s")
    print(f"  Spectral exponent (pop. mean): alpha = {psd_result['alpha_C']:.3f}")
    print(f"  Spectral exponent (coherence): alpha = {psd_result['alpha_A']:.3f}")
    print(f"  Band power: delta={psd_result['band_power']['delta']:.4f}, "
          f"theta={psd_result['band_power']['theta']:.4f}, "
          f"alpha={psd_result['band_power']['alpha']:.4f}, "
          f"beta={psd_result['band_power']['beta']:.4f}, "
          f"gamma={psd_result['band_power']['gamma']:.4f}")

    # --- Regime comparison ---
    print("\n[Phase 2] Regime comparison (3 regimes, 10000 steps each)")
    print("-" * 50)
    t2 = time.time()
    regime_results = spectral_regime_comparison(n_steps=10000, n_settle=1000)
    print(f"  Duration: {time.time() - t2:.1f}s")
    for r in regime_results['regimes']:
        print(f"  {r['regime_name']:20s}: alpha(C) = {r['alpha_C']:.3f}, "
              f"alpha(A) = {r['alpha_A']:.3f}")

    # --- Plotting ---
    print("\n[Plotting]")
    fig1 = plot_power_spectrum(psd_result)
    save_fig(fig1, 'V2_power_spectrum.png')

    fig2 = plot_spectral_regimes(regime_results)
    save_fig(fig2, 'V2_spectral_regimes.png')

    # --- Summary ---
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("SPECTRAL ANALYSIS SUMMARY")
    print("=" * 70)
    print(f"  Spectral exponent (population): {psd_result['alpha_C']:.3f}")
    print(f"  Spectral exponent (coherence):  {psd_result['alpha_A']:.3f}")
    print(f"  Timescale: dt=0.01 = 1 ms")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Figures: V2_power_spectrum.png, V2_spectral_regimes.png")
    print("=" * 70)
