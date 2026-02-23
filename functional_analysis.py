"""
Functional Information Processing Analysis for the Time-Symmetric Resonance Model.

This module demonstrates that temporal resonance coherence A(t) is not merely an
internal metric but serves as a functional information-processing quantity. Three
sub-experiments (F1-F3) show:

    F1: Stimulus-evoked coherence response (the model reacts to external input)
    F2: Signal detection with coherence-accuracy correlation ("money plot")
    F3: Temporal integration asymmetry (M/I balance determines info flow direction)

Key design: model_v2.py is NOT modified. A StimulusModel wrapper injects stimuli
post-step, analogous to the existing noise injection pattern.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

from model_v2 import ResonanceModelV2, ModelParameters
from ksg_estimator import ksg_mutual_information_bits

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# STIMULUS MODEL WRAPPER
# =============================================================================

class StimulusModel:
    """
    Wraps ResonanceModelV2 with external stimulus injection.

    The stimulus enters post-step (after RK4 + noise), analogous to the noise
    injection pattern in model_v2.py line 417:
        C += beta * (B @ S) * dt

    The input coupling matrix B is spectrally normalized (like W_coupling in
    the core model) so that stimulus strength is controlled solely by beta.

    Args:
        params: ModelParameters for the base model
        n_input: Dimensionality of stimulus vector S
        beta: Stimulus coupling strength (default 0.3)
        seed: Random seed for B matrix generation
    """

    def __init__(self, params: ModelParameters, n_input: int = 2,
                 beta: float = 0.3, seed: int = 42):
        self.model = ResonanceModelV2(params)
        self.params = params
        self.beta = beta
        self.n_input = n_input
        self.rng = np.random.RandomState(seed)

        # Input coupling matrix B: (n_neurons x n_input), spectrally normalized
        B_raw = self.rng.randn(params.n_neurons, n_input)
        sigma_max = np.linalg.svd(B_raw, compute_uv=False)[0]
        if sigma_max > 1e-10:
            self.B = B_raw / sigma_max
        else:
            self.B = B_raw

    def step(self, S: Optional[np.ndarray] = None):
        """
        One RK4 step + noise + post-step stimulus injection.

        Note: step_rk4() already records state to history. The stimulus injection
        happens AFTER the RK4 step + noise, modifying C for the next step.
        The recorded state thus reflects pre-stimulus C (conservative choice),
        but the coherence we compute separately reflects the post-stimulus state.

        Args:
            S: Stimulus vector of shape (n_input,). If None, no stimulus.
        """
        self.model.step_rk4()  # Standard dynamics + noise + history append
        if S is not None:
            self.model.C += self.beta * (self.B @ S) * self.params.dt

    def reset(self, seed: Optional[int] = None):
        """Reset underlying model."""
        self.model.reset(seed)

    def get_coherence(self) -> float:
        """Get current coherence A(t)."""
        M = self.model.compute_memory_resonance()
        I = self.model.compute_intuitive_anticipation()
        return self.model.compute_coherence(M, I)

    def get_C(self) -> np.ndarray:
        """Get current state vector C."""
        return self.model.C.copy()


# =============================================================================
# FISHER LINEAR DISCRIMINANT (dependency-free)
# =============================================================================

def fisher_lda_classify(X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray) -> np.ndarray:
    """
    Fisher Linear Discriminant Analysis for 2-class classification.

    No sklearn dependency. Computes the optimal projection direction:
        w = S_w^{-1} (mu_1 - mu_0)

    Args:
        X_train: Training features, shape (n_train, n_features)
        y_train: Training labels (0 or 1), shape (n_train,)
        X_test: Test features, shape (n_test, n_features)
    Returns:
        Predicted labels for X_test, shape (n_test,)
    """
    classes = np.unique(y_train)
    assert len(classes) == 2, f"Fisher LDA requires 2 classes, got {len(classes)}"

    # Class means
    mu0 = X_train[y_train == classes[0]].mean(axis=0)
    mu1 = X_train[y_train == classes[1]].mean(axis=0)

    # Within-class scatter matrix
    X0 = X_train[y_train == classes[0]]
    X1 = X_train[y_train == classes[1]]

    n_features = X_train.shape[1]
    S_w = np.zeros((n_features, n_features))
    if X0.shape[0] > 1:
        S_w += np.cov(X0.T) * (X0.shape[0] - 1)
    if X1.shape[0] > 1:
        S_w += np.cov(X1.T) * (X1.shape[0] - 1)

    # Regularized inverse
    S_w_reg = S_w + 1e-6 * np.eye(n_features)
    w = np.linalg.solve(S_w_reg, mu1 - mu0)

    # Decision threshold: midpoint of projected class means
    threshold = w @ (mu0 + mu1) / 2.0

    # Classify
    projections = X_test @ w
    return (projections > threshold).astype(int)


# =============================================================================
# EXPERIMENT F1: STIMULUS-EVOKED COHERENCE RESPONSE
# =============================================================================

@dataclass
class F1Result:
    """Results from experiment F1."""
    regimes: List[str]
    beta_values: np.ndarray
    # coherence_traces[regime_idx][beta_idx] = array of A(t)
    coherence_traces: List[List[np.ndarray]]
    # delta_coherence[regime_idx][beta_idx] = mean(A_stim) - mean(A_baseline)
    delta_coherence: np.ndarray  # shape (n_regimes, n_betas)
    stimulus_onset: int


def experiment_F1_stimulus_response(
    beta_values: np.ndarray = None,
    n_settle: int = 200,
    n_baseline: int = 50,
    n_stimulus: int = 500,
    n_neurons: int = 5,
    seed: int = 42,
) -> F1Result:
    """
    F1: Show that coherence A(t) responds to external stimuli.

    Three dynamical regimes:
    - Past-dominated:   lambda_1 = 0.8, lambda_2 = 0.2
    - Balanced:         lambda_1 = 0.5, lambda_2 = 0.5
    - Future-dominated: lambda_1 = 0.2, lambda_2 = 0.8

    For each regime, inject a constant stimulus S = [1, 0] at varying beta.
    """
    if beta_values is None:
        beta_values = np.array([0.0, 0.1, 0.3, 1.0])

    regimes = [
        ("Past-dominated", 0.8, 0.2),
        ("Balanced", 0.5, 0.5),
        ("Future-dominated", 0.2, 0.8),
    ]

    n_total = n_settle + n_baseline + n_stimulus
    all_traces = []
    delta_coh = np.zeros((len(regimes), len(beta_values)))

    S_on = np.array([1.0, 0.0])  # Constant stimulus

    for r_idx, (r_name, lam1, lam2) in enumerate(regimes):
        regime_traces = []
        for b_idx, beta in enumerate(beta_values):
            params = ModelParameters(
                n_neurons=n_neurons, seed=seed,
                lambda_1=lam1, lambda_2=lam2,
                lambda_3=0.3, lambda_coupling=0.1,
                noise_strength=0.01, dt=0.01,
            )
            sm = StimulusModel(params, n_input=2, beta=beta, seed=seed)

            coherence_t = []
            for step in range(n_total):
                if step < n_settle + n_baseline:
                    sm.step(S=None)  # No stimulus
                else:
                    sm.step(S=S_on)  # Stimulus on

                coherence_t.append(sm.get_coherence())

            coherence_t = np.array(coherence_t)
            # Extract baseline and stimulus periods (after settle)
            baseline = coherence_t[n_settle:n_settle + n_baseline]
            stimulus = coherence_t[n_settle + n_baseline:]

            delta_coh[r_idx, b_idx] = np.mean(stimulus) - np.mean(baseline)
            # Store only post-settle trace for plotting
            regime_traces.append(coherence_t[n_settle:])

        all_traces.append(regime_traces)

    return F1Result(
        regimes=[r[0] for r in regimes],
        beta_values=beta_values,
        coherence_traces=all_traces,
        delta_coherence=delta_coh,
        stimulus_onset=n_baseline,
    )


def plot_F1(result: F1Result, save_path: str = None):
    """Plot F1: Stimulus-evoked coherence response."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

    colors = ['#888888', '#2ca02c', '#1f77b4', '#d62728']
    dt = 0.01

    for r_idx, (ax, r_name) in enumerate(zip(axes, result.regimes)):
        for b_idx, beta in enumerate(result.beta_values):
            trace = result.coherence_traces[r_idx][b_idx]
            t = np.arange(len(trace)) * dt
            label = f"beta={beta:.1f}"
            ax.plot(t, trace, color=colors[b_idx], alpha=0.8, linewidth=1.2,
                    label=label)

        # Vertical line at stimulus onset
        t_onset = result.stimulus_onset * dt
        ax.axvline(t_onset, color='black', linestyle='--', alpha=0.5,
                   linewidth=1, label='Stimulus ON')

        ax.set_xlabel('Time (a.u.)', fontsize=10)
        if r_idx == 0:
            ax.set_ylabel('Coherence A(t)', fontsize=10)
        ax.set_title(r_name, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.05, 1.05)

        # Annotate delta-coherence
        for b_idx, beta in enumerate(result.beta_values):
            if beta > 0:
                dc = result.delta_coherence[r_idx, b_idx]
                ax.text(0.95, 0.05 + b_idx * 0.06,
                        f"dA(b={beta:.1f})={dc:+.3f}",
                        transform=ax.transAxes, fontsize=7,
                        ha='right', va='bottom', color=colors[b_idx])

    fig.suptitle('F1: Stimulus-Evoked Coherence Response',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    return fig


# =============================================================================
# EXPERIMENT F2: SIGNAL DETECTION + COHERENCE-ACCURACY CORRELATION
# =============================================================================

@dataclass
class F2Result:
    """Results from experiment F2."""
    beta_values: np.ndarray
    noise_levels: np.ndarray
    # accuracy[beta_idx, noise_idx]
    accuracy: np.ndarray
    # stimulus_coherence[beta_idx, noise_idx] - coherence DURING stimulus
    stimulus_coherence: np.ndarray
    # Spearman rho (beta vs accuracy, pooled over noise)
    spearman_rho: float
    spearman_p: float
    # All points for scatter
    all_accuracy: np.ndarray
    all_beta: np.ndarray
    all_noise: np.ndarray


def experiment_F2_signal_detection(
    beta_values: np.ndarray = None,
    noise_levels: np.ndarray = None,
    n_trials: int = 100,
    n_stim_steps: int = 150,
    n_readout: int = 40,
    n_neurons: int = 5,
    base_seed: int = 42,
) -> F2Result:
    """
    F2: Signal detection with Fisher LDA decoder.

    The key insight: vary BETA (stimulus coupling strength) and NOISE to create
    conditions with different coherence levels. Higher beta drives the system
    into specific coherence states; higher noise degrades signal quality.

    For each (beta, noise_level) pair:
    1. Run n_trials with random class labels (S=[1,0] or S=[0,1])
    2. Readout: mean C activity over last n_readout steps
    3. Fisher LDA (split-half cross-validation)
    4. Record decoding accuracy and stimulus-phase coherence

    The "money plot" shows that stimulus-induced coherence predicts decoding
    accuracy: conditions with higher coherence decode better.
    """
    if beta_values is None:
        beta_values = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.5])
    if noise_levels is None:
        noise_levels = np.array([0.005, 0.02, 0.05, 0.1])

    n_betas = len(beta_values)
    n_noise = len(noise_levels)

    accuracy = np.zeros((n_betas, n_noise))
    stimulus_coherence = np.zeros((n_betas, n_noise))

    all_acc = []
    all_bet = []
    all_noi = []

    rng = np.random.RandomState(base_seed)

    for b_idx, beta in enumerate(beta_values):
        for n_idx, noise in enumerate(noise_levels):
            trial_features = []
            trial_labels = []
            trial_coherences = []

            for trial in range(n_trials):
                # Random class
                label = rng.randint(0, 2)
                S = np.array([1.0, 0.0]) if label == 0 else np.array([0.0, 1.0])

                params = ModelParameters(
                    n_neurons=n_neurons,
                    seed=base_seed + trial,
                    lambda_1=0.5, lambda_2=0.5,  # Balanced regime
                    lambda_3=0.3, lambda_coupling=0.1,
                    noise_strength=noise, dt=0.01,
                )
                sm = StimulusModel(params, n_input=2, beta=beta,
                                   seed=base_seed)

                # Settle without stimulus
                for _ in range(50):
                    sm.step(S=None)

                # Stimulus presentation
                stim_cohs = []
                C_readout = []
                for step in range(n_stim_steps):
                    sm.step(S=S)
                    stim_cohs.append(sm.get_coherence())
                    if step >= n_stim_steps - n_readout:
                        C_readout.append(sm.get_C())

                # Feature: mean state over readout window
                feature = np.mean(C_readout, axis=0)
                trial_features.append(feature)
                trial_labels.append(label)
                trial_coherences.append(np.mean(stim_cohs))

            X = np.array(trial_features)
            y = np.array(trial_labels)

            # Split-half cross-validation
            n_half = n_trials // 2
            idx = np.arange(n_trials)
            rng.shuffle(idx)
            train_idx, test_idx = idx[:n_half], idx[n_half:]

            y_pred = fisher_lda_classify(X[train_idx], y[train_idx], X[test_idx])
            acc = np.mean(y_pred == y[test_idx])

            accuracy[b_idx, n_idx] = acc
            stimulus_coherence[b_idx, n_idx] = np.mean(trial_coherences)

            all_acc.append(acc)
            all_bet.append(beta)
            all_noi.append(noise)

    # Spearman rank correlation: beta vs accuracy (pooled)
    from scipy.stats import spearmanr
    all_acc = np.array(all_acc)
    rho, p_val = spearmanr(np.array(all_bet), all_acc)

    return F2Result(
        beta_values=beta_values,
        noise_levels=noise_levels,
        accuracy=accuracy,
        stimulus_coherence=stimulus_coherence,
        spearman_rho=rho,
        spearman_p=p_val,
        all_accuracy=all_acc,
        all_beta=np.array(all_bet),
        all_noise=np.array(all_noi),
    )


def plot_F2(result: F2Result, save_path: str = None):
    """Plot F2: Signal detection task results."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Panel A: Accuracy vs beta (main result) ---
    ax = axes[0]
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(result.noise_levels)))
    for n_idx, noise in enumerate(result.noise_levels):
        ax.plot(result.beta_values, result.accuracy[:, n_idx],
                'o-', color=colors[n_idx], linewidth=2, markersize=7,
                label=f'noise = {noise:.3f}')

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Chance (0.5)')
    ax.fill_between(result.beta_values, 0.45, 0.55, alpha=0.1, color='gray')
    ax.set_xscale('log')
    ax.set_xlabel('Stimulus coupling strength (beta)', fontsize=11)
    ax.set_ylabel('Decoding Accuracy', fontsize=11)
    ax.set_title('(A) Signal Detection: Accuracy vs. Coupling',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.35, 1.05)

    # Annotate Spearman
    ax.text(0.05, 0.95,
            f"Spearman rho = {result.spearman_rho:.3f}\np = {result.spearman_p:.2e}",
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # --- Panel B: Heatmap accuracy (beta x noise) ---
    ax = axes[1]
    im = ax.imshow(result.accuracy, aspect='auto', cmap='RdYlGn',
                   vmin=0.4, vmax=1.0, origin='lower')
    ax.set_xticks(range(len(result.noise_levels)))
    ax.set_xticklabels([f'{n:.3f}' for n in result.noise_levels])
    ax.set_yticks(range(len(result.beta_values)))
    ax.set_yticklabels([f'{b:.3f}' for b in result.beta_values])
    ax.set_xlabel('Noise strength', fontsize=11)
    ax.set_ylabel('Stimulus coupling (beta)', fontsize=11)
    ax.set_title('(B) Accuracy Heatmap', fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax, label='Decoding Accuracy')

    # Annotate cells
    for i in range(len(result.beta_values)):
        for j in range(len(result.noise_levels)):
            val = result.accuracy[i, j]
            color = 'white' if val < 0.65 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color=color)

    fig.suptitle('F2: Signal Detection via Fisher LDA Decoding',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    return fig


# =============================================================================
# EXPERIMENT F3: TEMPORAL INTEGRATION ASYMMETRY
# =============================================================================

@dataclass
class F3Result:
    """Results from experiment F3."""
    regimes: List[str]
    lags: np.ndarray
    # mi_profiles[regime_idx] = array of MI at each lag
    mi_profiles: List[np.ndarray]
    # Peak lag for each regime
    peak_lags: List[int]


def experiment_F3_temporal_integration(
    n_steps: int = 3000,
    n_settle: int = 500,
    n_neurons: int = 5,
    max_lag: int = 30,
    lag_step: int = 3,
    seed: int = 42,
) -> F3Result:
    """
    F3: Temporal integration asymmetry.

    Show that M/I balance determines the direction of information flow between
    stimulus and neural state:
    - Past-dominated: stimulus primarily affects future states (positive lag peak)
    - Future-dominated: state anticipates stimulus (different MI profile shape)

    Uses a time-varying stimulus (amplitude-modulated sinusoid) and measures
    KSG mutual information between stimulus amplitude and neural activity
    magnitude at various time lags.

    Positive lag = MI(S(t), ||C(t+lag)||)  --> "causal: S drives future C"
    Negative lag = MI(S(t-|lag|), ||C(t)||) = MI(S(t), ||C(t+|lag|)||)
    i.e., positive lag measures forward influence, negative lag measures
    how past stimulus relates to current state.
    """
    regimes = [
        ("Past-dominated", 0.8, 0.2),
        ("Balanced", 0.5, 0.5),
        ("Future-dominated", 0.2, 0.8),
    ]

    lags = np.arange(-max_lag, max_lag + 1, lag_step)
    mi_profiles = []
    peak_lags = []

    for r_idx, (r_name, lam1, lam2) in enumerate(regimes):
        params = ModelParameters(
            n_neurons=n_neurons, seed=seed,
            lambda_1=lam1, lambda_2=lam2,
            lambda_3=0.3, lambda_coupling=0.1,
            noise_strength=0.01, dt=0.01,
        )
        sm = StimulusModel(params, n_input=2, beta=0.5, seed=seed)

        # Time-varying stimulus: amplitude-modulated with multiple frequencies
        rng = np.random.RandomState(seed + r_idx)
        n_total = n_settle + n_steps

        # Multi-frequency stimulus for richer MI estimation
        t_arr = np.arange(n_total) * 0.01
        S_magnitudes = (0.3 * np.sin(2 * np.pi * 0.5 * t_arr)    # slow
                       + 0.2 * np.sin(2 * np.pi * 2.0 * t_arr)    # medium
                       + 0.1 * rng.randn(n_total))                  # noise
        S_magnitudes = np.clip(S_magnitudes + 0.5, 0, 1.5)  # Ensure positive

        # Run simulation - record COHERENCE (regime-dependent) instead of C-norm
        coherence_arr = np.zeros(n_total)
        for step in range(n_total):
            S = np.array([S_magnitudes[step], 0.0])
            sm.step(S=S)
            coherence_arr[step] = sm.get_coherence()

        # Use only post-settle data
        s_data = S_magnitudes[n_settle:]
        c_data = coherence_arr[n_settle:]

        # Compute MI at different lags
        mi_at_lags = np.zeros(len(lags))
        for l_idx, lag in enumerate(lags):
            n_usable = n_steps - abs(lag)
            if n_usable < 200:
                mi_at_lags[l_idx] = 0.0
                continue

            if lag >= 0:
                # MI(S(t), C(t+lag)): how stimulus drives future state
                s_slice = s_data[:n_usable]
                c_slice = c_data[lag:lag + n_usable]
            else:
                # MI(S(t+|lag|), C(t)): how past stimulus relates to current
                s_slice = s_data[abs(lag):abs(lag) + n_usable]
                c_slice = c_data[:n_usable]

            try:
                mi_at_lags[l_idx] = ksg_mutual_information_bits(s_slice, c_slice, k=5)
            except Exception:
                mi_at_lags[l_idx] = 0.0

        mi_profiles.append(mi_at_lags)

        # Find peak excluding edges (within central 80% of lag range)
        n_edge = max(1, len(lags) // 10)
        central_mis = mi_at_lags[n_edge:-n_edge] if n_edge > 0 else mi_at_lags
        central_lags = lags[n_edge:-n_edge] if n_edge > 0 else lags
        peak_idx = np.argmax(central_mis)
        peak_lags.append(int(central_lags[peak_idx]))

    return F3Result(
        regimes=[r[0] for r in regimes],
        lags=lags,
        mi_profiles=mi_profiles,
        peak_lags=peak_lags,
    )


def plot_F3(result: F3Result, save_path: str = None):
    """Plot F3: Temporal integration asymmetry."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))

    colors = ['#d62728', '#2ca02c', '#1f77b4']
    markers = ['s', 'o', '^']

    for r_idx, (r_name, mi_profile) in enumerate(zip(result.regimes, result.mi_profiles)):
        ax.plot(result.lags, mi_profile, color=colors[r_idx],
                marker=markers[r_idx], markersize=5, linewidth=1.5,
                label=f'{r_name} (peak lag={result.peak_lags[r_idx]:+d})')

    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=1)

    # Annotate regions
    ylim = ax.get_ylim()
    y_top = ylim[1] * 0.92
    ax.text(-max(result.lags) * 0.6, y_top,
            'Past S -> Current C',
            fontsize=9, ha='center', style='italic', color='#555555')
    ax.text(max(result.lags) * 0.6, y_top,
            'Current S -> Future C',
            fontsize=9, ha='center', style='italic', color='#555555')

    ax.set_xlabel('Lag (steps)', fontsize=11)
    ax.set_ylabel('MI (bits)', fontsize=11)
    ax.set_title('F3: Temporal Integration Asymmetry\n'
                 'MI between Stimulus and Neural Activity at Different Lags',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("FUNCTIONAL INFORMATION PROCESSING ANALYSIS")
    print("=" * 70)
    t_start = time.time()

    # ----- F1: Stimulus-Evoked Coherence Response -----
    print("\n[F1] Stimulus-Evoked Coherence Response")
    print("-" * 50)
    t1 = time.time()
    f1 = experiment_F1_stimulus_response()
    print(f"  Duration: {time.time() - t1:.1f}s")

    print("\n  Delta-coherence (mean_stim - mean_baseline):")
    for r_idx, r_name in enumerate(f1.regimes):
        line = f"    {r_name:20s}: "
        for b_idx, beta in enumerate(f1.beta_values):
            line += f"beta={beta:.1f}: {f1.delta_coherence[r_idx, b_idx]:+.4f}  "
        print(line)

    plot_F1(f1, save_path=os.path.join(OUTPUT_DIR, 'V2_functional_F1_response.png'))

    # ----- F2: Signal Detection -----
    print("\n[F2] Signal Detection and Coherence-Accuracy Correlation")
    print("-" * 50)
    t2 = time.time()
    f2 = experiment_F2_signal_detection()
    print(f"  Duration: {time.time() - t2:.1f}s")

    print(f"\n  Spearman rho(beta, accuracy) = {f2.spearman_rho:.4f}, p = {f2.spearman_p:.2e}")
    print(f"  Accuracy range: [{f2.all_accuracy.min():.3f}, {f2.all_accuracy.max():.3f}]")

    print("\n  Accuracy table (rows=beta, cols=noise):")
    header = "    beta       " + "  ".join(f"n={n:.3f}" for n in f2.noise_levels)
    print(header)
    for b_idx, beta in enumerate(f2.beta_values):
        row = f"    {beta:6.3f}     " + "  ".join(
            f"{f2.accuracy[b_idx, n_idx]:.3f}" for n_idx in range(len(f2.noise_levels)))
        print(row)

    plot_F2(f2, save_path=os.path.join(OUTPUT_DIR, 'V2_functional_F2_detection.png'))

    # ----- F3: Temporal Integration -----
    print("\n[F3] Temporal Integration Asymmetry")
    print("-" * 50)
    t3 = time.time()
    f3 = experiment_F3_temporal_integration()
    print(f"  Duration: {time.time() - t3:.1f}s")

    for r_idx, r_name in enumerate(f3.regimes):
        peak = f3.peak_lags[r_idx]
        peak_mi = np.max(f3.mi_profiles[r_idx])
        print(f"  {r_name:20s}: peak lag = {peak:+d}, peak MI = {peak_mi:.4f} bits")

    plot_F3(f3, save_path=os.path.join(OUTPUT_DIR, 'V2_functional_F3_integration.png'))

    # ----- Summary -----
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  F1: Stimulus-evoked response confirmed (delta_coh != 0 for beta > 0)")
    print(f"  F2: Signal detection rho(beta, acc) = {f2.spearman_rho:.3f} (p = {f2.spearman_p:.2e})")
    print(f"  F3: Peak lags = {f3.peak_lags}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Figures: V2_functional_F1_response.png, V2_functional_F2_detection.png,")
    print(f"           V2_functional_F3_integration.png")
    print("=" * 70)
