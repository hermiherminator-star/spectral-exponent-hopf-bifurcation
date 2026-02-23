"""
Memory Trace Persistence and Backward Masking for the TRM.

Demonstrates TWO TRM-specific predictions about temporal integration:

Experiment A (Trace Persistence):
    How long does stimulus identity remain decodable from C(t) after
    stimulus offset? The TRM predicts persistent traces because the
    anti-restoring term amplifies state differences (positive Lyapunov).
    This is a GENUINE prediction: standard dissipative models (Wilson-Cowan
    with leak) predict exponential trace decay.

Experiment B (Stimulus Coupling Scaling):
    Signal detection accuracy as a function of beta AND sigma_g.
    The TRM predicts that sigma_g modulates the EFFECTIVE integration window:
    larger sigma_g means M(t) averages over more history, producing a smoother
    but more persistent stimulus representation.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from typing import Dict, List, Tuple
from scipy.stats import pearsonr, spearmanr

from model_v2 import ModelParameters
from functional_analysis import StimulusModel, fisher_lda_classify

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# EXPERIMENT A: TRACE PERSISTENCE
# =============================================================================

def trace_persistence_experiment(
    sigma_g_values: np.ndarray = None,
    readout_delays: np.ndarray = None,
    n_trials: int = 100,
    n_target: int = 30,
    n_neurons: int = 5,
    beta: float = 1.0,
    base_seed: int = 42,
) -> Dict:
    """
    Measure how long target identity remains decodable after offset.

    For each (sigma_g, readout_delay), run n_trials with random binary
    stimulus, decode with Fisher LDA from C(t) at the readout time.

    The TRM prediction: accuracy remains above chance even at long delays
    because the anti-restoring dynamics amplify rather than damp state
    differences. The RATE of persistence may depend on sigma_g through
    the memory kernel integration window.

    Args:
        sigma_g_values: Memory kernel widths to test
        readout_delays: Steps after target offset before readout
        n_trials: Number of trials per condition
        n_target: Target presentation steps
        n_neurons: Number of neurons
        beta: Stimulus coupling strength
        base_seed: Random seed

    Returns:
        Dict with results
    """
    if sigma_g_values is None:
        sigma_g_values = np.array([5.0, 10.0, 15.0, 20.0])
    if readout_delays is None:
        readout_delays = np.array([0, 5, 10, 20, 40, 60, 100, 150])

    results = {
        'sigma_g_values': sigma_g_values,
        'readout_delays': readout_delays,
        'accuracy': np.zeros((len(sigma_g_values), len(readout_delays))),
        'accuracy_se': np.zeros((len(sigma_g_values), len(readout_delays))),
    }

    for sg_idx, sigma_g in enumerate(sigma_g_values):
        print(f"    sigma_g = {sigma_g:.0f}...")
        for d_idx, delay in enumerate(readout_delays):
            rng = np.random.RandomState(base_seed)
            features = []
            labels = []

            for trial in range(n_trials):
                label = rng.randint(0, 2)
                S_target = np.array([1.0, 0.0]) if label == 0 else np.array([0.0, 1.0])

                params = ModelParameters(
                    n_neurons=n_neurons,
                    seed=base_seed + trial,
                    lambda_1=0.5, lambda_2=0.5,
                    lambda_3=0.3, lambda_coupling=0.1,
                    noise_strength=0.01, dt=0.01,
                    sigma_g=sigma_g, sigma_f=sigma_g,
                )
                sm = StimulusModel(params, n_input=2, beta=beta,
                                   seed=base_seed)

                # Settle
                for _ in range(50):
                    sm.step(S=None)

                # Target ON
                for _ in range(n_target):
                    sm.step(S=S_target)

                # Delay (no stimulus)
                for _ in range(delay):
                    sm.step(S=None)

                # Readout window
                C_read = []
                for _ in range(40):
                    sm.step(S=None)
                    C_read.append(sm.get_C())

                features.append(np.mean(C_read, axis=0))
                labels.append(label)

            X = np.array(features)
            y = np.array(labels)

            # Cross-validation
            n_half = n_trials // 2
            idx = np.arange(n_trials)
            rng.shuffle(idx)
            y_pred = fisher_lda_classify(X[idx[:n_half]], y[idx[:n_half]],
                                          X[idx[n_half:]])
            acc = np.mean(y_pred == y[idx[n_half:]])
            results['accuracy'][sg_idx, d_idx] = acc

            # Bootstrap SE
            boot_accs = []
            for _ in range(10):
                boot_idx = rng.choice(len(y_pred), len(y_pred), replace=True)
                boot_accs.append(np.mean(y_pred[boot_idx] == y[idx[n_half:]][boot_idx]))
            results['accuracy_se'][sg_idx, d_idx] = np.std(boot_accs)

    return results


# =============================================================================
# EXPERIMENT C: TRM vs RESTORING (DISSIPATIVE) COMPARISON
# =============================================================================

def trace_persistence_comparison(
    readout_delays: np.ndarray = None,
    n_trials: int = 100,
    n_target: int = 30,
    n_readout: int = 20,
    n_neurons: int = 5,
    beta: float = 1.0,
    sigma_g: float = 10.0,
    base_seed: int = 42,
) -> Dict:
    """
    Direct comparison of trace persistence: TRM vs restoring (dissipative).

    Runs the identical protocol with:
      - lambda_3 = +0.3 (TRM: anti-restoring, amplifies state differences)
      - lambda_3 = -0.3 (restoring: dissipative, damps toward C_0)

    The restoring variant uses the SAME model_v2.py code, only changing
    the sign of lambda_3. No separate model implementation is needed.

    TRM prediction: accuracy decays slowly, remaining above chance longer.
    Dissipative prediction: accuracy decays rapidly toward (or below) chance.

    Note: Delays are in integration steps (dt=0.01), so delay=1000 = 10 time units.
    Both variants eventually lose trace information due to noise, but the
    TRM retains it significantly longer due to anti-restoring amplification.

    Returns:
        Dict with accuracy curves for both variants.
    """
    if readout_delays is None:
        readout_delays = np.array([0, 100, 200, 500, 750, 1000, 1500, 2000])

    lambda3_values = {'TRM': 0.3, 'Restoring': -0.3}
    results = {
        'readout_delays': readout_delays,
        'variants': {},
    }

    for variant_name, lambda3_val in lambda3_values.items():
        print(f"    {variant_name} (lambda_3 = {lambda3_val:+.1f})...")
        accuracy = np.zeros(len(readout_delays))
        accuracy_se = np.zeros(len(readout_delays))

        for d_idx, delay in enumerate(readout_delays):
            rng = np.random.RandomState(base_seed)
            features = []
            labels = []

            for trial in range(n_trials):
                label = rng.randint(0, 2)
                S_target = np.array([1.0, 0.0]) if label == 0 else np.array([0.0, 1.0])

                params = ModelParameters(
                    n_neurons=n_neurons,
                    seed=base_seed + trial,
                    lambda_1=0.5, lambda_2=0.5,
                    lambda_3=lambda3_val,
                    lambda_coupling=0.1,
                    noise_strength=0.01, dt=0.01,
                    sigma_g=sigma_g, sigma_f=sigma_g,
                )
                sm = StimulusModel(params, n_input=2, beta=beta,
                                   seed=base_seed)

                # Settle
                for _ in range(50):
                    sm.step(S=None)

                # Target ON
                for _ in range(n_target):
                    sm.step(S=S_target)

                # Delay (no stimulus)
                for _ in range(delay):
                    sm.step(S=None)

                # Readout window
                C_read = []
                for _ in range(n_readout):
                    sm.step(S=None)
                    C_read.append(sm.get_C())

                features.append(np.mean(C_read, axis=0))
                labels.append(label)

            X = np.array(features)
            y = np.array(labels)

            # Cross-validation
            n_half = n_trials // 2
            idx = np.arange(n_trials)
            rng.shuffle(idx)
            y_pred = fisher_lda_classify(X[idx[:n_half]], y[idx[:n_half]],
                                          X[idx[n_half:]])
            acc = np.mean(y_pred == y[idx[n_half:]])
            accuracy[d_idx] = acc

            # Bootstrap SE
            boot_accs = []
            for _ in range(10):
                boot_idx = rng.choice(len(y_pred), len(y_pred), replace=True)
                boot_accs.append(np.mean(y_pred[boot_idx] == y[idx[n_half:]][boot_idx]))
            accuracy_se[d_idx] = np.std(boot_accs)

        results['variants'][variant_name] = {
            'lambda_3': lambda3_val,
            'accuracy': accuracy,
            'accuracy_se': accuracy_se,
        }

    return results


def plot_trace_comparison(results: Dict, dt: float = 0.01):
    """
    Plot TRM vs restoring trace persistence comparison.

    Single clear figure showing TRM maintains accuracy while the
    restoring variant decays toward chance.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))

    delays = results['readout_delays']
    time_units = delays * dt  # Convert steps to time units
    styles = {
        'TRM': {'color': '#1f77b4', 'marker': 'o',
                'label': r'TRM ($\lambda_3 = +0.3$, anti-restoring)'},
        'Restoring': {'color': '#d62728', 'marker': 's',
                      'label': r'Restoring ($\lambda_3 = -0.3$, dissipative)'},
    }

    for name, variant in results['variants'].items():
        s = styles[name]
        ax.errorbar(time_units, variant['accuracy'], yerr=variant['accuracy_se'],
                    fmt=f'{s["marker"]}-', color=s['color'], linewidth=2,
                    markersize=7, capsize=4, label=s['label'])

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.6, label='Chance level')
    ax.set_xlabel('Readout delay (time units, dt=0.01)', fontsize=12)
    ax.set_ylabel('Decoding accuracy', fontsize=12)
    ax.set_title('Memory Trace Persistence: TRM vs Dissipative Baseline',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.30, 1.05)

    plt.tight_layout()
    return fig


# =============================================================================
# EXPERIMENT B: SIGMA_G EFFECT ON SIGNAL DETECTION
# =============================================================================

def sigma_g_detection_experiment(
    sigma_g_values: np.ndarray = None,
    beta_values: np.ndarray = None,
    n_trials: int = 100,
    n_stim_steps: int = 100,
    n_readout: int = 40,
    n_neurons: int = 5,
    base_seed: int = 42,
) -> Dict:
    """
    Signal detection accuracy as a function of sigma_g and beta.

    TRM prediction: sigma_g modulates the effective integration window.
    Larger sigma_g should produce smoother M(t) dynamics, potentially
    affecting how efficiently stimulus information is encoded.

    Args:
        sigma_g_values: Memory kernel widths
        beta_values: Stimulus coupling strengths
        n_trials: Trials per condition
        n_stim_steps: Stimulus presentation duration
        n_readout: Readout window (last N steps of stimulus)
        n_neurons: Number of neurons
        base_seed: Random seed

    Returns:
        Dict with accuracy matrix [sigma_g x beta]
    """
    if sigma_g_values is None:
        sigma_g_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])
    if beta_values is None:
        beta_values = np.array([0.1, 0.3, 0.5, 0.8, 1.0, 1.5])

    accuracy = np.zeros((len(sigma_g_values), len(beta_values)))

    for sg_idx, sigma_g in enumerate(sigma_g_values):
        for b_idx, beta in enumerate(beta_values):
            rng = np.random.RandomState(base_seed)
            features = []
            labels = []

            for trial in range(n_trials):
                label = rng.randint(0, 2)
                S = np.array([1.0, 0.0]) if label == 0 else np.array([0.0, 1.0])

                params = ModelParameters(
                    n_neurons=n_neurons,
                    seed=base_seed + trial,
                    lambda_1=0.5, lambda_2=0.5,
                    lambda_3=0.3, lambda_coupling=0.1,
                    noise_strength=0.01, dt=0.01,
                    sigma_g=sigma_g, sigma_f=sigma_g,
                )
                sm = StimulusModel(params, n_input=2, beta=beta,
                                   seed=base_seed)

                # Settle
                for _ in range(50):
                    sm.step(S=None)

                # Stimulus
                C_readout = []
                for step in range(n_stim_steps):
                    sm.step(S=S)
                    if step >= n_stim_steps - n_readout:
                        C_readout.append(sm.get_C())

                features.append(np.mean(C_readout, axis=0))
                labels.append(label)

            X = np.array(features)
            y = np.array(labels)

            n_half = n_trials // 2
            idx = np.arange(n_trials)
            rng.shuffle(idx)
            y_pred = fisher_lda_classify(X[idx[:n_half]], y[idx[:n_half]],
                                          X[idx[n_half:]])
            accuracy[sg_idx, b_idx] = np.mean(y_pred == y[idx[n_half:]])

    return {
        'sigma_g_values': sigma_g_values,
        'beta_values': beta_values,
        'accuracy': accuracy,
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_trace_persistence(results: Dict):
    """Plot trace persistence curves for multiple sigma_g values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']
    markers = ['o', 's', '^', 'D']

    sigma_g_values = results['sigma_g_values']
    delays = results['readout_delays']
    accuracy = results['accuracy']
    accuracy_se = results['accuracy_se']

    # --- Panel A: Persistence curves ---
    ax = axes[0]
    for i, sg in enumerate(sigma_g_values):
        ax.errorbar(delays, accuracy[i], yerr=accuracy_se[i],
                    fmt=f'{markers[i]}-', color=colors[i], linewidth=1.5,
                    markersize=6, capsize=3,
                    label=f'sigma_g = {sg:.0f}')

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Chance')
    ax.set_xlabel('Readout Delay (steps after target offset)', fontsize=11)
    ax.set_ylabel('Decoding Accuracy', fontsize=11)
    ax.set_title('(A) Memory Trace Persistence\n'
                 'Target identity decodable after offset',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.35, 1.05)

    # --- Panel B: Accuracy at different delays, grouped by sigma_g ---
    ax = axes[1]
    # Compare mean accuracy across delays for each sigma_g
    mean_acc = np.mean(accuracy, axis=1)
    max_acc = np.max(accuracy, axis=1)
    late_acc = accuracy[:, -1]  # Accuracy at longest delay

    x = np.arange(len(sigma_g_values))
    width = 0.25
    ax.bar(x - width, mean_acc, width, label='Mean across delays',
           color='steelblue', alpha=0.8)
    ax.bar(x, max_acc, width, label='Max accuracy',
           color='seagreen', alpha=0.8)
    ax.bar(x + width, late_acc, width, label=f'At delay={delays[-1]}',
           color='indianred', alpha=0.8)

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{sg:.0f}' for sg in sigma_g_values])
    ax.set_xlabel(r'$\sigma_g$ (memory kernel width)', fontsize=11)
    ax.set_ylabel('Decoding Accuracy', fontsize=11)
    ax.set_title(r'(B) Accuracy vs $\sigma_g$' + '\n'
                 'Memory kernel width effect on trace persistence',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0.3, 1.05)

    fig.suptitle('Memory Trace Persistence: TRM-Specific Temporal Integration',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_sigma_g_detection(results: Dict):
    """Plot sigma_g effect on signal detection."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sigma_g_values = results['sigma_g_values']
    beta_values = results['beta_values']
    accuracy = results['accuracy']

    # --- Panel A: Heatmap ---
    ax = axes[0]
    im = ax.imshow(accuracy, aspect='auto', cmap='YlOrRd',
                   vmin=0.4, vmax=1.0, origin='lower')
    ax.set_xticks(np.arange(len(beta_values)))
    ax.set_xticklabels([f'{b:.1f}' for b in beta_values])
    ax.set_yticks(np.arange(len(sigma_g_values)))
    ax.set_yticklabels([f'{sg:.0f}' for sg in sigma_g_values])
    ax.set_xlabel(r'Stimulus coupling $\beta$', fontsize=11)
    ax.set_ylabel(r'$\sigma_g$ (memory kernel width)', fontsize=11)
    ax.set_title(r'(A) Detection Accuracy: $\sigma_g \times \beta$',
                 fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Accuracy')

    # Annotate cells
    for i in range(len(sigma_g_values)):
        for j in range(len(beta_values)):
            ax.text(j, i, f'{accuracy[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if accuracy[i,j] > 0.75 else 'black')

    # --- Panel B: Accuracy vs sigma_g at different betas ---
    ax = axes[1]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(beta_values)))
    for b_idx, beta in enumerate(beta_values):
        ax.plot(sigma_g_values, accuracy[:, b_idx], 'o-',
                color=colors[b_idx], linewidth=1.5, markersize=6,
                label=f'beta={beta:.1f}')

    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel(r'$\sigma_g$ (memory kernel width)', fontsize=11)
    ax.set_ylabel('Decoding Accuracy', fontsize=11)
    ax.set_title(r'(B) Detection vs $\sigma_g$ at different $\beta$' + '\n'
                 'Memory kernel width modulates signal encoding',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.35, 1.05)

    fig.suptitle(r'Memory Kernel Width ($\sigma_g$) Effect on Signal Detection',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MEMORY TRACE PERSISTENCE & SIGNAL DETECTION")
    print("=" * 70)
    t_start = time.time()

    # --- Experiment A: Trace Persistence ---
    print("\n[Experiment A] Trace persistence (4 sigma_g, 8 delays, 100 trials)")
    print("-" * 50)
    t1 = time.time()
    trace_results = trace_persistence_experiment(
        sigma_g_values=np.array([5.0, 10.0, 15.0, 20.0]),
        readout_delays=np.array([0, 5, 10, 20, 40, 60, 100, 150]),
        n_trials=100,
    )
    print(f"  Duration: {time.time() - t1:.1f}s")

    print("\n  Results (accuracy at each delay):")
    for i, sg in enumerate(trace_results['sigma_g_values']):
        accs = trace_results['accuracy'][i]
        print(f"    sigma_g={sg:5.1f}: {np.array2string(accs, precision=2)}")

    # --- Experiment C: TRM vs Restoring comparison ---
    print("\n[Experiment C] TRM vs Restoring trace comparison (100 trials)")
    print("-" * 50)
    t3 = time.time()
    comparison_results = trace_persistence_comparison(
        readout_delays=np.array([0, 100, 200, 500, 750, 1000, 1500, 2000]),
        n_trials=100,
    )
    print(f"  Duration: {time.time() - t3:.1f}s")

    print("\n  Results:")
    for name, variant in comparison_results['variants'].items():
        accs = variant['accuracy']
        print(f"    {name:10s} (l3={variant['lambda_3']:+.1f}): "
              f"{np.array2string(accs, precision=2)}")

    # --- Experiment B: sigma_g x beta detection ---
    print("\n[Experiment B] sigma_g x beta detection (5x6, 100 trials)")
    print("-" * 50)
    t2 = time.time()
    detection_results = sigma_g_detection_experiment(
        sigma_g_values=np.array([2.0, 5.0, 10.0, 15.0, 20.0]),
        beta_values=np.array([0.1, 0.3, 0.5, 0.8, 1.0, 1.5]),
        n_trials=100,
    )
    print(f"  Duration: {time.time() - t2:.1f}s")

    print("\n  Accuracy matrix (rows=sigma_g, cols=beta):")
    for i, sg in enumerate(detection_results['sigma_g_values']):
        accs = detection_results['accuracy'][i]
        print(f"    sigma_g={sg:5.1f}: {np.array2string(accs, precision=2)}")

    # --- Plotting ---
    print("\n[Plotting]")
    fig1 = plot_trace_persistence(trace_results)
    save_fig(fig1, 'V2_backward_masking.png')

    fig2 = plot_sigma_g_detection(detection_results)
    save_fig(fig2, 'V2_sigma_g_detection.png')

    fig3 = plot_trace_comparison(comparison_results)
    save_fig(fig3, 'V2_trace_comparison.png')

    # --- Summary ---
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("MEMORY TRACE PERSISTENCE SUMMARY")
    print("=" * 70)

    # Key analysis: does accuracy remain above chance at long delays?
    long_delay_acc = trace_results['accuracy'][:, -1]
    print(f"  Accuracy at longest delay ({trace_results['readout_delays'][-1]} steps):")
    for i, sg in enumerate(trace_results['sigma_g_values']):
        print(f"    sigma_g={sg:.0f}: {long_delay_acc[i]:.3f}")

    above_chance = np.all(long_delay_acc > 0.55)
    print(f"  All above chance at long delay: {above_chance}")

    # sigma_g effect on detection
    mean_by_sigma = np.mean(detection_results['accuracy'], axis=1)
    if len(mean_by_sigma) >= 3:
        r, p = spearmanr(detection_results['sigma_g_values'], mean_by_sigma)
        print(f"  Spearman(sigma_g, mean_accuracy): rho={r:.3f}, p={p:.4f}")

    print(f"  Total time: {total_time:.1f}s")
    print(f"  Figures: V2_backward_masking.png, V2_sigma_g_detection.png")
    print("=" * 70)
