"""
EEG Validation: Preliminary Empirical Comparison with Sleep-EDF Data.

Compares the TRM's spectral properties across lambda_3 regimes with
EEG spectral exponent gradients across sleep stages (vigilance states).

Data source: Sleep-EDF Expanded v1.0.0 (PhysioNet)
  - Kemp et al. 2000
  - 2 EEG channels: Fpz-Cz, Pz-Oz (100 Hz)
  - Sleep stages: W (Wake), R (REM), 1, 2, 3, 4

Key design principles:
  1. IDENTICAL spectral fit pipeline for EEG and model (robust_spectral_fit)
  2. Subject-level aggregation (anti-pseudoreplication)
  3. Shuffle control (stage-label permutation, not sample shuffling)
  4. Conservative language: "structural consistency" not "validation"

Author: Hermann Bauer
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
import warnings
from typing import Dict, List, Tuple, Optional
from scipy.signal import welch
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from model_v2 import ResonanceModelV2, ModelParameters
from spectral_analysis import (
    DT_MODEL, FS_BIO_HZ, FS_MODEL, model_freq_to_bio_hz, _bandpower
)
from information_measures import mutual_information_matrix

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# WELCH-PARAMETER CONSTANTS (IDENTICAL for EEG and Model!)
# =============================================================================

WELCH_WINDOW_SEC = 4.0      # 4 seconds window length
WELCH_OVERLAP = 0.5         # 50% overlap
WELCH_WINDOW_TYPE = 'hann'  # Hanning taper
FIT_F_MIN = 2.0             # Hz, lower fit boundary
FIT_F_MAX = 40.0            # Hz, upper fit boundary

# Timescale convention (from spectral_analysis.py)
# DT_MODEL = 0.01           # 1 model step = 1 ms biological
# FS_BIO_HZ = 1000.0        # Effective biological sampling rate
FS_EEG_HZ = 100.0           # Sleep-EDF EEG sampling rate

# Sleep stage ordering: vigilance gradient
STAGE_ORDER = ['W', 'R', '1', '2', '3-4']
STAGE_LABELS = {
    'W': 'Wake',
    'R': 'REM',
    '1': 'Stage 1',
    '2': 'Stage 2',
    '3-4': 'Deep Sleep',
}
STAGE_NUMERIC_ORDER = {'W': 0, 'R': 1, '1': 2, '2': 3, '3-4': 4}

# Mapping from MNE annotation labels to our stage keys
# Sleep-EDF uses: 'Sleep stage W', 'Sleep stage R', 'Sleep stage 1', etc.
MNE_STAGE_MAP = {
    'Sleep stage W': 'W',
    'Sleep stage R': 'R',
    'Sleep stage 1': '1',
    'Sleep stage 2': '2',
    'Sleep stage 3': '3-4',
    'Sleep stage 4': '3-4',
}


# =============================================================================
# SHARED FIT PIPELINE (IDENTICAL for EEG and Model!)
# =============================================================================

def compute_welch_psd(signal: np.ndarray, fs: float,
                       welch_window_sec: float = WELCH_WINDOW_SEC,
                       overlap: float = WELCH_OVERLAP,
                       window: str = WELCH_WINDOW_TYPE) -> Tuple[np.ndarray, np.ndarray]:
    """Welch PSD with IDENTICAL parameters for EEG and model.

    Args:
        signal: 1D time series
        fs: Sampling frequency (Hz)
        welch_window_sec: Window length in seconds
        overlap: Overlap fraction
        window: Window function
    Returns:
        freq, psd (arrays in Hz)
    """
    nperseg = int(welch_window_sec * fs)
    noverlap = int(nperseg * overlap)
    # Ensure signal is long enough
    if len(signal) < nperseg:
        nperseg = len(signal)
        noverlap = nperseg // 2

    freq, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=noverlap,
                       window=window, scaling='density')
    return freq, psd


def robust_spectral_fit(freq: np.ndarray, psd: np.ndarray,
                         f_min: float = FIT_F_MIN,
                         f_max: float = FIT_F_MAX) -> Dict:
    """Robust 1/f fit in the [f_min, f_max] Hz range.

    IDENTICAL function for EEG and model PSD.
    Uses Huber regression (scipy.optimize.least_squares, loss='huber')
    on log-log scale. Line-noise frequencies (48-52 Hz, 58-62 Hz)
    are automatically excluded.

    Args:
        freq: Frequency array (Hz, biological for model, native for EEG)
        psd: Power Spectral Density array
        f_min: Lower fit boundary (default 2 Hz)
        f_max: Upper fit boundary (default 40 Hz)
    Returns:
        Dict: alpha (exponent), offset, r_squared, fit_line
    """
    # Mask: fit range + exclude DC + exclude line noise
    mask = ((freq >= f_min) & (freq <= f_max) &
            (psd > 0) & (freq > 0))

    # Exclude 50 Hz line noise band (Europe) and 60 Hz (US)
    line_noise_mask = (((freq >= 48) & (freq <= 52)) |
                       ((freq >= 58) & (freq <= 62)))
    mask = mask & ~line_noise_mask

    if np.sum(mask) < 5:
        return {'alpha': 0.0, 'offset': 0.0, 'r_squared': 0.0,
                'fit_line': np.zeros_like(psd)}

    log_f = np.log10(freq[mask])
    log_psd = np.log10(psd[mask])

    # Huber-robust linear regression in log-log space
    # Model: log10(PSD) = -alpha * log10(f) + offset
    def residuals(params):
        a, b = params
        return log_psd - (-a * log_f + b)

    # Initial guess from OLS
    coeffs_init = np.polyfit(log_f, log_psd, 1)
    x0 = [-coeffs_init[0], coeffs_init[1]]

    result = least_squares(residuals, x0, loss='huber', f_scale=0.5)
    alpha = result.x[0]
    offset = result.x[1]

    # R-squared
    ss_res = np.sum(result.fun ** 2)
    ss_tot = np.sum((log_psd - np.mean(log_psd)) ** 2)
    r_squared = 1.0 - ss_res / (ss_tot + 1e-30)

    # Generate fit line for all frequencies
    fit_line = np.zeros_like(psd)
    valid = freq > 0
    fit_line[valid] = 10 ** (-alpha * np.log10(freq[valid]) + offset)

    return {
        'alpha': float(alpha),
        'offset': float(offset),
        'r_squared': float(r_squared),
        'fit_line': fit_line,
    }


# =============================================================================
# EEG DATA LOADING (Subject-level aggregation!)
# =============================================================================

def _check_mne_available() -> bool:
    """Check if MNE is available."""
    try:
        import mne
        return True
    except ImportError:
        return False


def load_sleep_edf(subjects: List[int] = None,
                    channel: str = 'EEG Fpz-Cz',
                    epoch_sec: float = 30.0) -> Dict:
    """Load Sleep-EDF via MNE, extract 30s epochs per (subject, stage).

    Args:
        subjects: List of subject indices (default: range(20))
        channel: EEG channel name
        epoch_sec: Epoch length in seconds
    Returns:
        Dict[subject_id -> Dict[stage -> List[np.ndarray(n_samples,)]]]
    """
    import mne
    from mne.datasets.sleep_physionet.age import fetch_data

    if subjects is None:
        subjects = list(range(20))

    all_data = {}

    for subj_idx in subjects:
        print(f"  Loading subject {subj_idx}...", end=" ", flush=True)
        try:
            # Fetch PSG and hypnogram files
            # fetch_data returns [[psg, hyp]] for single subject
            files = fetch_data(subjects=[subj_idx], recording=[1])
            psg_file, hyp_file = files[0]

            # Read raw EEG
            raw = mne.io.read_raw_edf(psg_file, preload=True, verbose=False)

            # Read annotations (hypnogram)
            annot = mne.read_annotations(hyp_file)
            raw.set_annotations(annot, verbose=False)

            # Get events from annotations
            events, event_id = mne.events_from_annotations(
                raw, chunk_duration=epoch_sec, verbose=False)

            # Map events to our stage labels
            subj_data = {stage: [] for stage in STAGE_ORDER}

            # Pick channel
            if channel in raw.ch_names:
                ch_idx = raw.ch_names.index(channel)
            else:
                # Try alternative channel names
                alt_names = ['EEG Fpz-Cz', 'EEG FpzCz', 'EEG Pz-Oz']
                found = False
                for alt in alt_names:
                    if alt in raw.ch_names:
                        ch_idx = raw.ch_names.index(alt)
                        found = True
                        break
                if not found:
                    print(f"Channel not found, skipping")
                    continue

            sfreq = raw.info['sfreq']
            n_samples = int(epoch_sec * sfreq)

            # Reverse map: event_id -> stage_key
            eid_to_stage = {}
            for desc, eid in event_id.items():
                if desc in MNE_STAGE_MAP:
                    eid_to_stage[eid] = MNE_STAGE_MAP[desc]

            for event in events:
                onset_sample = event[0]
                event_code = event[2]

                if event_code not in eid_to_stage:
                    continue

                stage = eid_to_stage[event_code]

                # Extract epoch data
                start = onset_sample
                end = start + n_samples
                if end > raw.n_times:
                    continue

                epoch_data = raw.get_data(picks=[ch_idx],
                                           start=start, stop=end)[0]

                if len(epoch_data) == n_samples:
                    subj_data[stage].append(epoch_data)

            # Count epochs
            counts = {s: len(subj_data[s]) for s in STAGE_ORDER}
            total = sum(counts.values())
            print(f"OK ({total} epochs: " +
                  ", ".join(f"{s}={counts[s]}" for s in STAGE_ORDER) + ")")

            if total > 0:
                all_data[subj_idx] = subj_data

        except Exception as e:
            print(f"Error: {e}")
            continue

    return all_data


# =============================================================================
# EEG ANALYSIS (Subject-level, NO epoch pooling!)
# =============================================================================

def compute_eeg_spectral_per_subject(all_data: Dict,
                                       fs: float = FS_EEG_HZ,
                                       min_epochs: int = 5) -> Dict:
    """Spectral exponent per (subject, stage) - ANTI-PSEUDOREPLICATION.

    1. Per subject, per stage: Average Welch PSD over epochs
    2. robust_spectral_fit() on average PSD
    3. Return: One exponent per (subject, stage) pair

    Args:
        all_data: Dict[subject_id -> Dict[stage -> List[epochs]]]
        fs: EEG sampling frequency
        min_epochs: Minimum epochs required per stage
    Returns:
        Dict[stage -> np.ndarray(n_subjects,)]  # Exponent per subject
    """
    exponents = {stage: [] for stage in STAGE_ORDER}
    subject_ids = []

    for subj_id, subj_data in sorted(all_data.items()):
        subj_has_all = True
        subj_exponents = {}

        for stage in STAGE_ORDER:
            epochs = subj_data.get(stage, [])
            if len(epochs) < min_epochs:
                subj_has_all = False
                break

            # Average Welch PSD over epochs (within subject)
            psds = []
            for epoch in epochs:
                freq, psd = compute_welch_psd(epoch, fs)
                psds.append(psd)

            mean_psd = np.mean(psds, axis=0)

            # Fit spectral exponent using SHARED pipeline
            fit_result = robust_spectral_fit(freq, mean_psd,
                                              f_min=FIT_F_MIN, f_max=FIT_F_MAX)
            subj_exponents[stage] = fit_result['alpha']

        if subj_has_all:
            subject_ids.append(subj_id)
            for stage in STAGE_ORDER:
                exponents[stage].append(subj_exponents[stage])

    # Convert to arrays
    for stage in STAGE_ORDER:
        exponents[stage] = np.array(exponents[stage])

    return {
        'exponents': exponents,
        'subject_ids': subject_ids,
        'n_subjects': len(subject_ids),
    }


def compute_eeg_bandpower_per_subject(all_data: Dict,
                                        fs: float = FS_EEG_HZ,
                                        min_epochs: int = 5) -> Dict:
    """Bandpower per (subject, stage) - subject-level aggregation.

    Returns:
        Dict[stage -> Dict[band -> np.ndarray(n_subjects,)]]
    """
    bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
             'beta': (13, 30), 'gamma': (30, 45)}

    bandpower = {stage: {b: [] for b in bands} for stage in STAGE_ORDER}

    for subj_id, subj_data in sorted(all_data.items()):
        for stage in STAGE_ORDER:
            epochs = subj_data.get(stage, [])
            if len(epochs) < min_epochs:
                continue

            # Average PSD over epochs
            psds = []
            for epoch in epochs:
                freq, psd = compute_welch_psd(epoch, fs)
                psds.append(psd)
            mean_psd = np.mean(psds, axis=0)

            # Compute bandpower
            total_power = _bandpower(freq, mean_psd, 0.5, 45)
            for band_name, (f_lo, f_hi) in bands.items():
                bp = _bandpower(freq, mean_psd, f_lo, f_hi)
                bandpower[stage][band_name].append(bp / (total_power + 1e-30))

    # Convert to arrays
    for stage in STAGE_ORDER:
        for band_name in bands:
            bandpower[stage][band_name] = np.array(bandpower[stage][band_name])

    return bandpower


def compute_eeg_mi_per_subject(all_data_ch1: Dict, all_data_ch2: Dict,
                                 fs: float = FS_EEG_HZ,
                                 min_epochs: int = 5,
                                 n_bins: int = 20) -> Dict:
    """Pairwise MI between 2 EEG channels per (subject, stage).

    Args:
        all_data_ch1: Data from channel 1
        all_data_ch2: Data from channel 2
    Returns:
        Dict[stage -> np.ndarray(n_subjects,)] MI values
    """
    from information_measures import estimate_entropy, estimate_joint_entropy

    mi_values = {stage: [] for stage in STAGE_ORDER}

    common_subjects = set(all_data_ch1.keys()) & set(all_data_ch2.keys())

    for subj_id in sorted(common_subjects):
        for stage in STAGE_ORDER:
            epochs1 = all_data_ch1[subj_id].get(stage, [])
            epochs2 = all_data_ch2[subj_id].get(stage, [])

            n_ep = min(len(epochs1), len(epochs2))
            if n_ep < min_epochs:
                continue

            # Concatenate epoch pairs for MI estimation
            sig1 = np.concatenate(epochs1[:n_ep])
            sig2 = np.concatenate(epochs2[:n_ep])

            h1 = estimate_entropy(sig1, n_bins)
            h2 = estimate_entropy(sig2, n_bins)
            h12 = estimate_joint_entropy(sig1, sig2, n_bins)
            mi = max(0.0, h1 + h2 - h12)
            mi_values[stage].append(mi)

    for stage in STAGE_ORDER:
        mi_values[stage] = np.array(mi_values[stage])

    return mi_values


# =============================================================================
# MODEL REGIME SWEEP (same fit pipeline!)
# =============================================================================

def compute_model_regime_sweep(lambda3_values: np.ndarray = None,
                                 n_seeds: int = 10,
                                 n_steps: int = 10000,
                                 n_settle: int = 1000,
                                 n_neurons: int = 5) -> Dict:
    """TRM for each lambda_3: PSD -> robust_spectral_fit() (SAME function!).

    The model time series is converted to biological Hz before fitting.

    Args:
        lambda3_values: Array of lambda_3 values to sweep
        n_seeds: Number of random seeds per lambda_3
        n_steps: Simulation steps
        n_settle: Settle steps (discarded)
        n_neurons: Number of model neurons
    Returns:
        Dict with results per lambda_3 value
    """
    if lambda3_values is None:
        lambda3_values = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])

    results = {}

    for l3 in lambda3_values:
        alphas = []
        bandpowers = {b: [] for b in ['delta', 'theta', 'alpha', 'beta', 'gamma']}

        for seed in range(n_seeds):
            params = ModelParameters(
                n_neurons=n_neurons, seed=seed + 100,
                lambda_1=0.5, lambda_2=0.5,
                lambda_3=float(l3),
                lambda_coupling=0.1,
                noise_strength=0.01, dt=DT_MODEL,
            )
            model = ResonanceModelV2(params)

            # Settle
            model.run_simulation(n_settle)
            model.history = []

            # Main simulation
            model.run_simulation(n_steps)
            h = model.get_history_arrays()
            C_mean = np.mean(h['C'], axis=1)  # Population mean

            # Compute Welch PSD in MODEL frequency space
            freq_model, psd_model = compute_welch_psd(
                C_mean, fs=FS_MODEL,
                welch_window_sec=WELCH_WINDOW_SEC,
                overlap=WELCH_OVERLAP, window=WELCH_WINDOW_TYPE)

            # Convert to biological Hz for fitting
            freq_bio = model_freq_to_bio_hz(freq_model)

            # Fit spectral exponent using IDENTICAL pipeline
            fit = robust_spectral_fit(freq_bio, psd_model,
                                       f_min=FIT_F_MIN, f_max=FIT_F_MAX)
            alphas.append(fit['alpha'])

            # Bandpower
            bands_def = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
                         'beta': (13, 30), 'gamma': (30, 100)}
            total = _bandpower(freq_bio, psd_model, 0.5, 100)
            for bname, (flo, fhi) in bands_def.items():
                bp = _bandpower(freq_bio, psd_model, flo, fhi) / (total + 1e-30)
                bandpowers[bname].append(bp)

        alphas = np.array(alphas)
        results[float(l3)] = {
            'alpha_mean': float(np.mean(alphas)),
            'alpha_se': float(np.std(alphas) / np.sqrt(len(alphas))),
            'alpha_all': alphas,
            'bandpower': {b: np.array(v) for b, v in bandpowers.items()},
        }
        print(f"  lambda_3={l3:+.1f}: alpha={np.mean(alphas):.3f} "
              f"+/- {np.std(alphas)/np.sqrt(len(alphas)):.3f}")

    return results


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def spearman_with_ci(x_order: np.ndarray, y_values: np.ndarray,
                      n_bootstrap: int = 10000, seed: int = 42) -> Dict:
    """Spearman Rank Correlation with bootstrap 95% CI.

    Args:
        x_order: Ordinal x values
        y_values: Corresponding y values
    Returns:
        Dict: r, p, ci_low, ci_high
    """
    r, p = spearmanr(x_order, y_values)

    # Bootstrap CI
    rng = np.random.RandomState(seed)
    boot_r = []
    n = len(x_order)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        br, _ = spearmanr(x_order[idx], y_values[idx])
        if not np.isnan(br):
            boot_r.append(br)

    boot_r = np.array(boot_r)
    ci_low = np.percentile(boot_r, 2.5) if len(boot_r) > 0 else np.nan
    ci_high = np.percentile(boot_r, 97.5) if len(boot_r) > 0 else np.nan

    return {'r': float(r), 'p': float(p),
            'ci_low': float(ci_low), 'ci_high': float(ci_high)}


def shuffle_control(subject_exponents_by_stage: Dict,
                     n_shuffles: int = 1000, seed: int = 42) -> Dict:
    """Permutation control: Permute stage LABELS (NOT samples!).

    PRECISE: For each subject, the stage labels of epochs are randomly
    permuted. The epoch itself (time structure, autocorrelation) remains
    intact. Only the mapping "epoch X = stage Y" is destroyed.

    Then re-compute per-stage mean exponents and Spearman correlation.
    p = proportion of |rho_shuffle| >= |rho_observed|.

    Args:
        subject_exponents_by_stage: Dict[stage -> np.ndarray(n_subjects,)]
    Returns:
        Dict['p_value', 'observed_rho', 'null_distribution']
    """
    stages = STAGE_ORDER
    n_stages = len(stages)

    # Check all stages have same number of subjects
    n_subjects = len(subject_exponents_by_stage[stages[0]])

    # Collect all exponents per subject: shape (n_subjects, n_stages)
    exponent_matrix = np.column_stack(
        [subject_exponents_by_stage[s] for s in stages])

    # Observed: Spearman of stage-means vs stage order
    stage_means = np.mean(exponent_matrix, axis=0)
    stage_order = np.arange(n_stages)
    rho_obs, _ = spearmanr(stage_order, stage_means)

    # Shuffle: permute stage labels per subject
    rng = np.random.RandomState(seed)
    null_rhos = []

    for _ in range(n_shuffles):
        shuffled_matrix = np.zeros_like(exponent_matrix)
        for subj in range(n_subjects):
            perm = rng.permutation(n_stages)
            shuffled_matrix[subj, :] = exponent_matrix[subj, perm]

        shuffle_means = np.mean(shuffled_matrix, axis=0)
        rho_shuf, _ = spearmanr(stage_order, shuffle_means)
        null_rhos.append(rho_shuf)

    null_rhos = np.array(null_rhos)
    p_value = np.mean(np.abs(null_rhos) >= np.abs(rho_obs))

    return {
        'p_value': float(p_value),
        'observed_rho': float(rho_obs),
        'null_distribution': null_rhos,
    }


def subject_consistency_ratio(exponents_by_stage: Dict) -> Dict:
    """How many subjects show Wake exponent < Deep Sleep exponent?

    Args:
        exponents_by_stage: Dict[stage -> np.ndarray(n_subjects,)]
    Returns:
        Dict['n_consistent', 'n_total', 'ratio', 'per_subject_direction']
    """
    wake = exponents_by_stage.get('W', np.array([]))
    deep = exponents_by_stage.get('3-4', np.array([]))

    n = min(len(wake), len(deep))
    if n == 0:
        return {'n_consistent': 0, 'n_total': 0, 'ratio': 0.0,
                'per_subject_direction': np.array([])}

    wake = wake[:n]
    deep = deep[:n]

    # Expected direction: Wake exponent < Deep Sleep exponent
    # (flatter spectrum = lower exponent = higher arousal)
    direction = wake < deep
    n_consistent = int(np.sum(direction))

    return {
        'n_consistent': n_consistent,
        'n_total': n,
        'ratio': float(n_consistent / n),
        'per_subject_direction': direction,
    }


# =============================================================================
# OPTIONAL BULLETPROOF TESTS
# =============================================================================

def dt_invariance_test(dt_values: List[float] = None,
                        n_seeds: int = 5, n_steps: int = 5000) -> Dict:
    """Show spectral exponent is invariant under dt rescaling.

    Runs model at 3 different dt values, fits exponent.
    If all exponents within +/- 0.2 -> scale-invariant.

    Returns:
        Dict[dt -> alpha_mean], max_deviation
    """
    if dt_values is None:
        dt_values = [0.005, 0.01, 0.02]

    results = {}

    for dt in dt_values:
        alphas = []
        fs_model_local = 1.0 / dt
        fs_bio_local = 1000.0  # Convention: always map to 1000 Hz

        for seed in range(n_seeds):
            params = ModelParameters(
                n_neurons=5, seed=seed + 200,
                lambda_3=0.3, lambda_coupling=0.1,
                noise_strength=0.01, dt=dt,
            )
            model = ResonanceModelV2(params)
            model.run_simulation(int(n_steps * 0.2))  # Settle
            model.history = []
            model.run_simulation(n_steps)
            h = model.get_history_arrays()
            C_mean = np.mean(h['C'], axis=1)

            freq_m, psd_m = compute_welch_psd(C_mean, fs=fs_model_local,
                                                welch_window_sec=WELCH_WINDOW_SEC)
            freq_bio = freq_m * (fs_bio_local / fs_model_local)
            fit = robust_spectral_fit(freq_bio, psd_m)
            alphas.append(fit['alpha'])

        results[dt] = float(np.mean(alphas))

    alphas_all = list(results.values())
    max_dev = max(alphas_all) - min(alphas_all)

    return {'dt_alphas': results, 'max_deviation': float(max_dev)}


def welch_sensitivity_check(signal: np.ndarray, fs: float,
                              windows: List[float] = None) -> Dict:
    """Sensitivity: Does the exponent change with Welch window length?

    Returns:
        Dict[window_sec -> alpha], max_deviation
    """
    if windows is None:
        windows = [4.0, 6.0, 8.0]

    results = {}
    for w in windows:
        freq, psd = compute_welch_psd(signal, fs, welch_window_sec=w)
        fit = robust_spectral_fit(freq, psd)
        results[w] = fit['alpha']

    alphas = list(results.values())
    max_dev = max(alphas) - min(alphas)

    return {'window_alphas': results, 'max_deviation': float(max_dev)}


# =============================================================================
# COMPARISON PLOTS
# =============================================================================

def compare_spectral_exponent(eeg_results: Dict, model_results: Dict,
                                shuffle_results: Dict = None,
                                consistency: Dict = None) -> plt.Figure:
    """Dual-panel plot: EEG vs Model + Shuffle control.

    Panel A: EEG exponent (mean+SEM over subjects) vs stage
    Panel B: Model exponent (mean+SEM over seeds) vs lambda_3
    Inset/Panel C: Shuffle null distribution with observed rho
    """
    n_panels = 3 if shuffle_results else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

    # --- Panel A: EEG ---
    ax = axes[0]
    exponents = eeg_results['exponents']
    stages = STAGE_ORDER
    means = [np.mean(exponents[s]) for s in stages]
    sems = [np.std(exponents[s]) / np.sqrt(len(exponents[s]))
            for s in stages]
    x = np.arange(len(stages))

    ax.errorbar(x, means, yerr=sems, fmt='o-', color='#1f77b4',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([STAGE_LABELS.get(s, s) for s in stages],
                         fontsize=9, rotation=30, ha='right')
    ax.set_xlabel('Sleep Stage (decreasing arousal)', fontsize=11)
    ax.set_ylabel('Spectral Exponent (1/f slope)', fontsize=11)

    # Spearman on group means
    r_eeg, p_eeg = spearmanr(x, means)
    n_subj = eeg_results['n_subjects']

    title_a = f'(A) EEG Spectral Exponent (N={n_subj})'
    if consistency:
        title_a += (f'\n{consistency["n_consistent"]}/{consistency["n_total"]} '
                    f'subjects: Wake < Deep Sleep')
    ax.set_title(title_a, fontsize=11, fontweight='bold')
    ax.text(0.05, 0.95, f'Spearman r={r_eeg:.2f}\np={p_eeg:.3f}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.grid(True, alpha=0.3)

    # --- Panel B: Model ---
    ax = axes[1]
    l3_values = sorted(model_results.keys())
    m_means = [model_results[l3]['alpha_mean'] for l3 in l3_values]
    m_sems = [model_results[l3]['alpha_se'] for l3 in l3_values]

    ax.errorbar(l3_values, m_means, yerr=m_sems, fmt='s-', color='#d62728',
                capsize=5, linewidth=2, markersize=8)
    ax.set_xlabel('lambda_3 (anti-restoring strength)', fontsize=11)
    ax.set_ylabel('Spectral Exponent (1/f slope)', fontsize=11)

    r_model, p_model = spearmanr(l3_values, m_means)
    ax.set_title(f'(B) Model Spectral Exponent',
                 fontsize=11, fontweight='bold')
    ax.text(0.05, 0.95, f'Spearman r={r_model:.2f}\np={p_model:.3f}',
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.grid(True, alpha=0.3)

    # --- Panel C: Shuffle control ---
    if shuffle_results and n_panels == 3:
        ax = axes[2]
        null = shuffle_results['null_distribution']
        ax.hist(null, bins=40, density=True, alpha=0.7, color='steelblue',
                edgecolor='black', linewidth=0.5, label='Null (shuffled)')
        ax.axvline(shuffle_results['observed_rho'], color='red', linewidth=2,
                   linestyle='--',
                   label=f'Observed rho={shuffle_results["observed_rho"]:.2f}')
        ax.set_xlabel('Spearman rho (shuffled)', fontsize=11)
        ax.set_ylabel('Density', fontsize=11)
        ax.set_title(f'(C) Shuffle Control (p={shuffle_results["p_value"]:.3f})',
                     fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Spectral Exponent: EEG Arousal Gradient vs Model',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def compare_bandpower(eeg_bandpower: Dict, model_results: Dict) -> plt.Figure:
    """Stacked bar chart: EEG vs Model bandpower distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    band_colors = {'delta': '#88ccee', 'theta': '#44aa99', 'alpha': '#117733',
                   'beta': '#ddcc77', 'gamma': '#cc6677'}

    # --- Panel A: EEG ---
    ax = axes[0]
    x = np.arange(len(STAGE_ORDER))
    bottom = np.zeros(len(STAGE_ORDER))

    for band in bands:
        values = []
        for stage in STAGE_ORDER:
            bp_arr = eeg_bandpower[stage].get(band, np.array([]))
            values.append(np.mean(bp_arr) if len(bp_arr) > 0 else 0.0)
        values = np.array(values)
        ax.bar(x, values, bottom=bottom, color=band_colors[band],
               label=band.capitalize(), alpha=0.85)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([STAGE_LABELS.get(s, s) for s in STAGE_ORDER],
                         fontsize=9, rotation=30, ha='right')
    ax.set_ylabel('Normalized Band Power', fontsize=11)
    ax.set_title('(A) EEG Band Power by Sleep Stage',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')

    # --- Panel B: Model ---
    ax = axes[1]
    l3_values = sorted(model_results.keys())
    x = np.arange(len(l3_values))
    bottom = np.zeros(len(l3_values))

    for band in bands:
        values = []
        for l3 in l3_values:
            bp = model_results[l3]['bandpower'].get(band, np.array([]))
            values.append(np.mean(bp) if len(bp) > 0 else 0.0)
        values = np.array(values)
        ax.bar(x, values, bottom=bottom, color=band_colors[band],
               label=band.capitalize(), alpha=0.85)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels([f'{l3:+.1f}' for l3 in l3_values], fontsize=9)
    ax.set_xlabel('lambda_3', fontsize=11)
    ax.set_ylabel('Normalized Band Power', fontsize=11)
    ax.set_title('(B) Model Band Power by lambda_3',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Band Power Distribution: EEG vs Model',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def compare_information(eeg_mi: Dict, model_mi: Dict = None) -> plt.Figure:
    """MI trend: EEG vs Model over vigilance grade.

    NOTE: This is EXPLORATORY only due to 2-channel / 100 Hz limitations.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # EEG MI
    stages = [s for s in STAGE_ORDER if len(eeg_mi.get(s, [])) > 0]
    means = [np.mean(eeg_mi[s]) for s in stages]
    sems = [np.std(eeg_mi[s]) / np.sqrt(len(eeg_mi[s])) for s in stages]
    x = np.arange(len(stages))

    ax.errorbar(x, means, yerr=sems, fmt='o-', color='#1f77b4',
                capsize=5, linewidth=2, markersize=8, label='EEG MI (2 channels)')

    ax.set_xticks(x)
    ax.set_xticklabels([STAGE_LABELS.get(s, s) for s in stages],
                         fontsize=9, rotation=30, ha='right')
    ax.set_xlabel('Sleep Stage (decreasing arousal)', fontsize=11)
    ax.set_ylabel('Pairwise Mutual Information (bits)', fontsize=11)
    ax.set_title('Exploratory: Pairwise MI Across Vigilance States\n'
                 '(2 channels, 100 Hz - illustrative only)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def run_full_eeg_validation(n_subjects: int = 20, n_seeds: int = 10) -> Dict:
    """Complete pipeline:
    1. EEG laden (subject-level)
    2. EEG exponents per (subject, stage)
    3. Model regime sweep with SAME fit pipeline
    4. Spearman + shuffle control
    5. Generate plots
    6. Return results as Dict
    """
    results = {}
    t_start = time.time()

    print("\n" + "=" * 70)
    print("EEG VALIDATION: PRELIMINARY EMPIRICAL COMPARISON")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Phase 1: EEG Loading
    # ---------------------------------------------------------------
    has_mne = _check_mne_available()
    if not has_mne:
        print("\n[SKIP] MNE not available - skipping EEG analysis")
        results['eeg_available'] = False
    else:
        print(f"\n[Phase 1] Loading Sleep-EDF (first {n_subjects} subjects)")
        print("-" * 50)
        t1 = time.time()
        eeg_data = load_sleep_edf(subjects=list(range(n_subjects)))
        print(f"  Loaded {len(eeg_data)} subjects in {time.time()-t1:.1f}s")
        results['eeg_available'] = True
        results['n_subjects_loaded'] = len(eeg_data)

        if len(eeg_data) < 3:
            print("  WARNING: Too few subjects loaded. EEG analysis may be unreliable.")

        # ---------------------------------------------------------------
        # Phase 2: EEG Spectral Analysis (subject-level)
        # ---------------------------------------------------------------
        print(f"\n[Phase 2] EEG spectral exponent per (subject, stage)")
        print("-" * 50)
        t2 = time.time()
        eeg_spectral = compute_eeg_spectral_per_subject(eeg_data, fs=FS_EEG_HZ)
        results['eeg_spectral'] = eeg_spectral
        print(f"  N={eeg_spectral['n_subjects']} subjects with all stages")
        for stage in STAGE_ORDER:
            exp = eeg_spectral['exponents'][stage]
            if len(exp) > 0:
                print(f"    {STAGE_LABELS.get(stage, stage):12s}: "
                      f"alpha = {np.mean(exp):.3f} +/- {np.std(exp)/np.sqrt(len(exp)):.3f}")
        print(f"  Duration: {time.time()-t2:.1f}s")

        # Subject-level consistency
        consistency = subject_consistency_ratio(eeg_spectral['exponents'])
        results['consistency'] = consistency
        print(f"  Subject consistency: {consistency['n_consistent']}/"
              f"{consistency['n_total']} Wake < Deep Sleep")

    # ---------------------------------------------------------------
    # Phase 3: Model Regime Sweep (SAME pipeline!)
    # ---------------------------------------------------------------
    print(f"\n[Phase 3] Model regime sweep (lambda_3, {n_seeds} seeds each)")
    print("-" * 50)
    t3 = time.time()
    model_results = compute_model_regime_sweep(n_seeds=n_seeds)
    results['model_results'] = model_results
    print(f"  Duration: {time.time()-t3:.1f}s")

    # ---------------------------------------------------------------
    # Phase 4: Statistics
    # ---------------------------------------------------------------
    print(f"\n[Phase 4] Statistical tests")
    print("-" * 50)

    if has_mne and results.get('eeg_spectral', {}).get('n_subjects', 0) >= 3:
        # Shuffle control
        shuffle = shuffle_control(eeg_spectral['exponents'], n_shuffles=1000)
        results['shuffle'] = shuffle
        print(f"  Shuffle control: observed rho={shuffle['observed_rho']:.3f}, "
              f"p={shuffle['p_value']:.3f}")
    else:
        results['shuffle'] = None
        print("  [SKIP] Insufficient EEG data for shuffle control")

    # ---------------------------------------------------------------
    # Phase 5: Plots
    # ---------------------------------------------------------------
    print(f"\n[Phase 5] Generating plots")
    print("-" * 50)

    if has_mne and results.get('eeg_spectral', {}).get('n_subjects', 0) >= 3:
        # Spectral exponent comparison
        fig1 = compare_spectral_exponent(
            eeg_spectral, model_results,
            shuffle_results=results.get('shuffle'),
            consistency=results.get('consistency'))
        save_fig(fig1, 'V2_eeg_spectral_comparison.png')

        # Bandpower comparison
        print("  Computing EEG bandpower...")
        eeg_bp = compute_eeg_bandpower_per_subject(eeg_data)
        fig2 = compare_bandpower(eeg_bp, model_results)
        save_fig(fig2, 'V2_eeg_bandpower_comparison.png')
        results['eeg_bandpower'] = eeg_bp
    else:
        print("  [SKIP] No EEG data for comparison plots")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("EEG VALIDATION SUMMARY")
    print("=" * 70)
    print(f"  Total time: {total_time:.1f}s")
    if has_mne and results.get('eeg_spectral'):
        n = eeg_spectral['n_subjects']
        print(f"  EEG subjects: {n}")
        if results.get('consistency'):
            c = results['consistency']
            print(f"  Subject consistency: {c['n_consistent']}/{c['n_total']} "
                  f"({c['ratio']*100:.0f}%)")
        if results.get('shuffle'):
            s = results['shuffle']
            print(f"  Shuffle control: p={s['p_value']:.3f}")
    print(f"  Model sweep: {len(model_results)} lambda_3 values, "
          f"{n_seeds} seeds each")
    print("=" * 70)

    return results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    results = run_full_eeg_validation(n_subjects=20, n_seeds=10)
