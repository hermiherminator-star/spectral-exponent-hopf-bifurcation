"""
Symmetry Ablation Study for the Time-Symmetric Resonance Model.

Tests whether the symmetric parametrization (sigma_g = sigma_f) is functionally
necessary or merely convenient. Sweeps sigma_g vs sigma_f independently and
measures coherence bandwidth, Lyapunov exponent, and signal detection accuracy.

Key result: If symmetry is functionally special, the diagonal (sigma_g = sigma_f)
should show superior functional performance compared to off-diagonal configurations.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from typing import Dict, List, Tuple

from model_v2 import ResonanceModelV2, ModelParameters
from functional_analysis import StimulusModel, fisher_lda_classify

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    """Save figure to project directory."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# CORE ABLATION SWEEP
# =============================================================================

def symmetry_ablation_sweep(
    sigma_g_values: np.ndarray = None,
    sigma_f_values: np.ndarray = None,
    n_steps: int = 500,
    n_neurons: int = 5,
    seed: int = 42,
) -> Dict:
    """
    Sweep sigma_g vs sigma_f and measure coherence + Lyapunov for each pair.

    Returns dict with 2D arrays indexed by (sigma_g_idx, sigma_f_idx).
    """
    if sigma_g_values is None:
        sigma_g_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])
    if sigma_f_values is None:
        sigma_f_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])

    ng = len(sigma_g_values)
    nf = len(sigma_f_values)

    coherence_mean = np.zeros((ng, nf))
    coherence_std = np.zeros((ng, nf))
    coherence_range = np.zeros((ng, nf))
    lyapunov_max = np.zeros((ng, nf))

    for gi, sg in enumerate(sigma_g_values):
        for fi, sf in enumerate(sigma_f_values):
            params = ModelParameters(
                n_neurons=n_neurons, seed=seed,
                lambda_1=0.5, lambda_2=0.5,
                lambda_3=0.3, lambda_coupling=0.1,
                noise_strength=0.01, dt=0.01,
                sigma_g=sg, sigma_f=sf,
            )
            model = ResonanceModelV2(params)
            model.run_simulation(n_steps)
            h = model.get_history_arrays()

            coh = h['coherence']
            coherence_mean[gi, fi] = np.mean(coh)
            coherence_std[gi, fi] = np.std(coh)
            coherence_range[gi, fi] = np.ptp(coh)

            # Simple Lyapunov estimate via perturbation
            lyap = _fast_lyapunov(params, n_steps=300, seed=seed)
            lyapunov_max[gi, fi] = lyap

    return {
        'sigma_g_values': sigma_g_values,
        'sigma_f_values': sigma_f_values,
        'coherence_mean': coherence_mean,
        'coherence_std': coherence_std,
        'coherence_range': coherence_range,
        'lyapunov_max': lyapunov_max,
    }


def _fast_lyapunov(params: ModelParameters, n_steps: int = 300,
                   seed: int = 42, eps: float = 1e-8) -> float:
    """Fast Lyapunov estimate via perturbation growth."""
    model = ResonanceModelV2(params)
    # Settle
    model.run_simulation(100)

    # Perturb and measure divergence
    C_ref = model.C.copy()
    rng = np.random.RandomState(seed + 999)
    delta = rng.randn(params.n_neurons)
    delta = delta / np.linalg.norm(delta) * eps

    # Run reference
    model_ref = ResonanceModelV2(params)
    model_ref.C = C_ref.copy()
    model_ref.memory_bank = model.memory_bank.copy()
    model_ref.future_bank = model.future_bank.copy()
    model_ref.psi_past_phase = model.psi_past_phase.copy()
    model_ref.psi_future_phase = model.psi_future_phase.copy()
    model_ref.g_kernel = model.g_kernel.copy()
    model_ref.f_kernel = model.f_kernel.copy()
    model_ref.W_coupling = model.W_coupling.copy()

    # Run perturbed
    model_pert = ResonanceModelV2(params)
    model_pert.C = C_ref + delta
    model_pert.memory_bank = model.memory_bank.copy()
    model_pert.future_bank = model.future_bank.copy()
    model_pert.psi_past_phase = model.psi_past_phase.copy()
    model_pert.psi_future_phase = model.psi_future_phase.copy()
    model_pert.g_kernel = model.g_kernel.copy()
    model_pert.f_kernel = model.f_kernel.copy()
    model_pert.W_coupling = model.W_coupling.copy()

    # Suppress noise for Lyapunov measurement
    model_ref.params = ModelParameters(
        n_neurons=params.n_neurons, seed=params.seed,
        lambda_1=params.lambda_1, lambda_2=params.lambda_2,
        lambda_3=params.lambda_3, lambda_coupling=params.lambda_coupling,
        noise_strength=0.0, dt=params.dt,
        sigma_g=params.sigma_g, sigma_f=params.sigma_f,
    )
    model_pert.params = model_ref.params

    lyap_sum = 0.0
    n_rescales = 0
    for step in range(n_steps):
        model_ref.step_rk4()
        model_pert.step_rk4()

        diff = model_pert.C - model_ref.C
        dist = np.linalg.norm(diff)

        if dist > 0 and step % 50 == 49:
            lyap_sum += np.log(dist / eps)
            n_rescales += 1
            # Rescale
            model_pert.C = model_ref.C + diff / dist * eps

    if n_rescales == 0:
        return 0.0
    return lyap_sum / (n_rescales * 50 * params.dt)


# =============================================================================
# SIGNAL DETECTION ABLATION
# =============================================================================

def symmetry_ablation_accuracy(
    sigma_g_values: np.ndarray = None,
    sigma_f_values: np.ndarray = None,
    n_trials: int = 50,
    n_stim_steps: int = 150,
    n_readout: int = 40,
    beta: float = 0.3,
    n_neurons: int = 5,
    base_seed: int = 42,
) -> Dict:
    """
    Signal detection accuracy for each (sigma_g, sigma_f) pair.

    This is the critical test: does symmetry (sigma_g = sigma_f) produce
    the best signal detection performance?
    """
    if sigma_g_values is None:
        sigma_g_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])
    if sigma_f_values is None:
        sigma_f_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])

    ng = len(sigma_g_values)
    nf = len(sigma_f_values)
    accuracy = np.zeros((ng, nf))

    rng = np.random.RandomState(base_seed)

    for gi, sg in enumerate(sigma_g_values):
        for fi, sf in enumerate(sigma_f_values):
            trial_features = []
            trial_labels = []

            for trial in range(n_trials):
                label = rng.randint(0, 2)
                S = np.array([1.0, 0.0]) if label == 0 else np.array([0.0, 1.0])

                params = ModelParameters(
                    n_neurons=n_neurons,
                    seed=base_seed + trial,
                    lambda_1=0.5, lambda_2=0.5,
                    lambda_3=0.3, lambda_coupling=0.1,
                    noise_strength=0.01, dt=0.01,
                    sigma_g=sg, sigma_f=sf,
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

                feature = np.mean(C_readout, axis=0)
                trial_features.append(feature)
                trial_labels.append(label)

            X = np.array(trial_features)
            y = np.array(trial_labels)

            # Split-half cross-validation
            n_half = n_trials // 2
            idx = np.arange(n_trials)
            rng.shuffle(idx)
            train_idx, test_idx = idx[:n_half], idx[n_half:]

            y_pred = fisher_lda_classify(X[train_idx], y[train_idx],
                                          X[test_idx])
            acc = np.mean(y_pred == y[test_idx])
            accuracy[gi, fi] = acc

    return {
        'sigma_g_values': sigma_g_values,
        'sigma_f_values': sigma_f_values,
        'accuracy': accuracy,
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_symmetry_heatmaps(sweep_results: Dict, accuracy_results: Dict):
    """Plot heatmaps of coherence and accuracy with diagonal highlighted."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    sg = sweep_results['sigma_g_values']
    sf = sweep_results['sigma_f_values']
    n = len(sg)

    # --- Panel A: Coherence Range Heatmap ---
    ax = axes[0]
    im = ax.imshow(sweep_results['coherence_range'], aspect='equal',
                   cmap='viridis', origin='lower')
    ax.set_xticks(range(n))
    ax.set_xticklabels([f'{v:.0f}' for v in sf])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{v:.0f}' for v in sg])
    ax.set_xlabel(r'$\sigma_f$', fontsize=12)
    ax.set_ylabel(r'$\sigma_g$', fontsize=12)
    ax.set_title('(A) Coherence Range', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Range(A)')

    # Highlight diagonal
    for i in range(n):
        ax.plot(i, i, 's', markersize=18, markeredgecolor='red',
                markerfacecolor='none', markeredgewidth=2)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = sweep_results['coherence_range'][i, j]
            color = 'white' if val < np.median(sweep_results['coherence_range']) else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color=color)

    # --- Panel B: Lyapunov Heatmap ---
    ax = axes[1]
    im = ax.imshow(sweep_results['lyapunov_max'], aspect='equal',
                   cmap='RdYlBu_r', origin='lower')
    ax.set_xticks(range(n))
    ax.set_xticklabels([f'{v:.0f}' for v in sf])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{v:.0f}' for v in sg])
    ax.set_xlabel(r'$\sigma_f$', fontsize=12)
    ax.set_ylabel(r'$\sigma_g$', fontsize=12)
    ax.set_title(r'(B) $\lambda_{\max}$ (Lyapunov)', fontsize=12,
                 fontweight='bold')
    plt.colorbar(im, ax=ax, label=r'$\lambda_{\max}$')

    for i in range(n):
        ax.plot(i, i, 's', markersize=18, markeredgecolor='red',
                markerfacecolor='none', markeredgewidth=2)

    for i in range(n):
        for j in range(n):
            val = sweep_results['lyapunov_max'][i, j]
            color = 'white' if val > np.median(sweep_results['lyapunov_max']) else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color=color)

    # --- Panel C: Signal Detection Accuracy ---
    ax = axes[2]
    im = ax.imshow(accuracy_results['accuracy'], aspect='equal',
                   cmap='RdYlGn', vmin=0.4, vmax=1.0, origin='lower')
    ax.set_xticks(range(n))
    ax.set_xticklabels([f'{v:.0f}' for v in sf])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{v:.0f}' for v in sg])
    ax.set_xlabel(r'$\sigma_f$', fontsize=12)
    ax.set_ylabel(r'$\sigma_g$', fontsize=12)
    ax.set_title('(C) Signal Detection Accuracy', fontsize=12,
                 fontweight='bold')
    plt.colorbar(im, ax=ax, label='Accuracy')

    for i in range(n):
        ax.plot(i, i, 's', markersize=18, markeredgecolor='red',
                markerfacecolor='none', markeredgewidth=2)

    for i in range(n):
        for j in range(n):
            val = accuracy_results['accuracy'][i, j]
            color = 'white' if val < 0.65 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=8, color=color)

    fig.suptitle('Symmetry Ablation: Effect of Independent '
                 r'$\sigma_g$ vs $\sigma_f$ Variation'
                 '\n(Red squares = symmetric diagonal)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_symmetry_diagonal_comparison(sweep_results: Dict,
                                       accuracy_results: Dict):
    """Compare diagonal (symmetric) vs off-diagonal (asymmetric) performance."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sg = sweep_results['sigma_g_values']
    n = len(sg)

    # Extract diagonal and off-diagonal values
    diag_coh = np.array([sweep_results['coherence_range'][i, i] for i in range(n)])
    diag_acc = np.array([accuracy_results['accuracy'][i, i] for i in range(n)])

    # Off-diagonal: for each sigma_g, mean accuracy of all sigma_f != sigma_g
    off_diag_acc_mean = []
    off_diag_acc_std = []
    off_diag_coh_mean = []
    off_diag_coh_std = []
    for i in range(n):
        off_acc = [accuracy_results['accuracy'][i, j] for j in range(n) if j != i]
        off_coh = [sweep_results['coherence_range'][i, j] for j in range(n) if j != i]
        off_diag_acc_mean.append(np.mean(off_acc))
        off_diag_acc_std.append(np.std(off_acc))
        off_diag_coh_mean.append(np.mean(off_coh))
        off_diag_coh_std.append(np.std(off_coh))

    off_diag_acc_mean = np.array(off_diag_acc_mean)
    off_diag_acc_std = np.array(off_diag_acc_std)
    off_diag_coh_mean = np.array(off_diag_coh_mean)
    off_diag_coh_std = np.array(off_diag_coh_std)

    x = np.arange(n)
    width = 0.35

    # --- Panel A: Coherence Range ---
    ax = axes[0]
    ax.bar(x - width/2, diag_coh, width, color='#d62728', alpha=0.8,
           label='Symmetric (diag)')
    ax.bar(x + width/2, off_diag_coh_mean, width, color='#1f77b4', alpha=0.8,
           yerr=off_diag_coh_std, capsize=4, label='Asymmetric (off-diag)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{v:.0f}' for v in sg])
    ax.set_xlabel(r'$\sigma_g = \sigma_f$ (diagonal)', fontsize=11)
    ax.set_ylabel('Coherence Range', fontsize=11)
    ax.set_title('(A) Coherence Bandwidth', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # --- Panel B: Accuracy ---
    ax = axes[1]
    ax.bar(x - width/2, diag_acc, width, color='#d62728', alpha=0.8,
           label='Symmetric (diag)')
    ax.bar(x + width/2, off_diag_acc_mean, width, color='#1f77b4', alpha=0.8,
           yerr=off_diag_acc_std, capsize=4, label='Asymmetric (off-diag)')
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, label='Chance')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{v:.0f}' for v in sg])
    ax.set_xlabel(r'$\sigma_g = \sigma_f$ (diagonal)', fontsize=11)
    ax.set_ylabel('Signal Detection Accuracy', fontsize=11)
    ax.set_title('(B) Functional Performance', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0.35, 1.05)

    # Overall comparison
    mean_diag_acc = np.mean(diag_acc)
    mean_offdiag_acc = np.mean(off_diag_acc_mean)
    advantage = mean_diag_acc - mean_offdiag_acc

    fig.suptitle(f'Symmetric vs Asymmetric: Accuracy advantage = '
                 f'{advantage:+.3f}\n'
                 f'(Diag mean = {mean_diag_acc:.3f}, '
                 f'Off-diag mean = {mean_offdiag_acc:.3f})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("SYMMETRY ABLATION STUDY")
    print("=" * 70)
    t_start = time.time()

    sigma_values = np.array([2.0, 5.0, 10.0, 15.0, 20.0])

    # --- Phase 1: Coherence + Lyapunov Sweep ---
    print("\n[Phase 1] Coherence + Lyapunov sweep (5x5 grid)")
    print("-" * 50)
    t1 = time.time()
    sweep = symmetry_ablation_sweep(
        sigma_g_values=sigma_values,
        sigma_f_values=sigma_values,
        n_steps=500, n_neurons=5, seed=42,
    )
    print(f"  Duration: {time.time() - t1:.1f}s")

    print("\n  Coherence range (rows=sigma_g, cols=sigma_f):")
    for gi, sg in enumerate(sigma_values):
        row = f"    sg={sg:5.1f}:  " + "  ".join(
            f"{sweep['coherence_range'][gi, fi]:.3f}" for fi in range(len(sigma_values)))
        print(row)

    # --- Phase 2: Signal Detection Accuracy ---
    print("\n[Phase 2] Signal detection accuracy (5x5 grid, 50 trials each)")
    print("-" * 50)
    t2 = time.time()
    acc_results = symmetry_ablation_accuracy(
        sigma_g_values=sigma_values,
        sigma_f_values=sigma_values,
        n_trials=50, beta=0.3, n_neurons=5, base_seed=42,
    )
    print(f"  Duration: {time.time() - t2:.1f}s")

    print("\n  Accuracy (rows=sigma_g, cols=sigma_f):")
    for gi, sg in enumerate(sigma_values):
        row = f"    sg={sg:5.1f}:  " + "  ".join(
            f"{acc_results['accuracy'][gi, fi]:.3f}" for fi in range(len(sigma_values)))
        print(row)

    # --- Diagonal vs off-diagonal comparison ---
    n = len(sigma_values)
    diag_acc = np.mean([acc_results['accuracy'][i, i] for i in range(n)])
    off_acc_all = []
    for i in range(n):
        for j in range(n):
            if i != j:
                off_acc_all.append(acc_results['accuracy'][i, j])
    off_acc = np.mean(off_acc_all)

    print(f"\n  Diagonal (symmetric) mean accuracy: {diag_acc:.3f}")
    print(f"  Off-diagonal (asymmetric) mean accuracy: {off_acc:.3f}")
    print(f"  Advantage: {diag_acc - off_acc:+.3f}")

    # --- Plotting ---
    print("\n[Plotting]")
    fig1 = plot_symmetry_heatmaps(sweep, acc_results)
    save_fig(fig1, 'V2_symmetry_ablation_heatmap.png')

    fig2 = plot_symmetry_diagonal_comparison(sweep, acc_results)
    save_fig(fig2, 'V2_symmetry_ablation_accuracy.png')

    # --- Summary ---
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print("SYMMETRY ABLATION SUMMARY")
    print("=" * 70)
    print(f"  Grid: {n}x{n} (sigma_g x sigma_f)")
    print(f"  Symmetric advantage (accuracy): {diag_acc - off_acc:+.3f}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Figures: V2_symmetry_ablation_heatmap.png, V2_symmetry_ablation_accuracy.png")
    print("=" * 70)
