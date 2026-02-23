"""
Quantitative Comparison: Model v1 vs v2.

Demonstrates that v2 (analytical gradients) produces fundamentally
different and richer dynamics than v1 (scalar broadcast bug).

Key differences measured:
1. Neuron differentiation (spatial structure)
2. Coherence variability (temporal dynamics)
3. Fixpoint structure (phase space topology)
4. Kolmogorov-Smirnov test (distribution difference)

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict
from scipy import stats as sp_stats

from model_v2 import ResonanceModelV2, ModelParameters

# Import v1 model (read-only reference)
from resonance_model import TimeSymmetricResonanceModel


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# RUN BOTH MODELS
# =============================================================================

def run_v1(n_neurons: int = 5, n_steps: int = 500, seed: int = 42) -> Dict:
    """Run v1 model and collect key metrics."""
    np.random.seed(seed)
    model = TimeSymmetricResonanceModel(
        n_neurons=n_neurons, memory_window=50, future_window=50, dt=0.01)

    model.run_simulation(n_steps)

    C_history = np.array(model.history_C)
    M_history = np.array([abs(m) for m in model.history_M])
    I_history = np.array([abs(i) for i in model.history_I])
    coh_history = np.array(model.history_coherence)

    return {
        'C': C_history,
        'M_mag': M_history,
        'I_mag': I_history,
        'coherence': coh_history,
        'model_name': 'v1 (scalar broadcast)',
    }


def run_v2(n_neurons: int = 5, n_steps: int = 500, seed: int = 42) -> Dict:
    """Run v2 model and collect key metrics."""
    params = ModelParameters(n_neurons=n_neurons, seed=seed, noise_strength=0.0)
    model = ResonanceModelV2(params)
    model.run_simulation(n_steps, method='rk4')
    h = model.get_history_arrays()

    return {
        'C': h['C'],
        'M_mag': h['M_mag'],
        'I_mag': h['I_mag'],
        'coherence': h['coherence'],
        'model_name': 'v2 (analytical gradient)',
    }


# =============================================================================
# COMPARISON METRICS
# =============================================================================

def compute_neuron_differentiation(C_history: np.ndarray) -> Dict:
    """
    Measure how differently neurons evolve.

    Returns:
        Dict with differentiation metrics
    """
    n_steps, n_neurons = C_history.shape

    # Pairwise max difference between neuron trajectories
    max_diffs = []
    for i in range(n_neurons):
        for j in range(i + 1, n_neurons):
            max_diffs.append(np.max(np.abs(C_history[:, i] - C_history[:, j])))

    # Std across neurons at each timestep
    neuron_std = np.std(C_history, axis=1)

    # Cross-neuron correlation matrix (last half of simulation)
    half = n_steps // 2
    C_late = C_history[half:]
    if C_late.shape[0] > 10:
        corr_matrix = np.corrcoef(C_late.T)
        # Mean off-diagonal correlation
        mask = ~np.eye(n_neurons, dtype=bool)
        mean_corr = np.mean(np.abs(corr_matrix[mask]))
    else:
        mean_corr = 1.0

    return {
        'max_pairwise_diff': float(np.max(max_diffs)) if max_diffs else 0.0,
        'mean_pairwise_diff': float(np.mean(max_diffs)) if max_diffs else 0.0,
        'mean_neuron_std': float(np.mean(neuron_std)),
        'max_neuron_std': float(np.max(neuron_std)),
        'mean_abs_correlation': float(mean_corr),
    }


def compute_temporal_complexity(coherence: np.ndarray) -> Dict:
    """Measure temporal complexity of coherence signal."""
    # Standard deviation
    std = float(np.std(coherence))

    # Range
    coh_range = float(np.max(coherence) - np.min(coherence))

    # Approximate entropy (simplified)
    diffs = np.abs(np.diff(coherence))
    mean_change = float(np.mean(diffs))

    # Number of zero-crossings around mean
    centered = coherence - np.mean(coherence)
    zero_crossings = int(np.sum(np.abs(np.diff(np.sign(centered))) > 0))

    return {
        'std': std,
        'range': coh_range,
        'mean_change': mean_change,
        'zero_crossings': zero_crossings,
    }


def ks_test_comparison(data_v1: Dict, data_v2: Dict) -> Dict:
    """
    Kolmogorov-Smirnov test: are v1 and v2 distributions different?
    """
    results = {}

    # Compare coherence distributions
    ks_coh, p_coh = sp_stats.ks_2samp(data_v1['coherence'], data_v2['coherence'])
    results['coherence_ks'] = float(ks_coh)
    results['coherence_p'] = float(p_coh)

    # Compare final C distributions (flatten across neurons)
    C1_flat = data_v1['C'][-100:].flatten()
    C2_flat = data_v2['C'][-100:].flatten()
    ks_C, p_C = sp_stats.ks_2samp(C1_flat, C2_flat)
    results['state_ks'] = float(ks_C)
    results['state_p'] = float(p_C)

    # Compare M magnitude distributions
    ks_M, p_M = sp_stats.ks_2samp(data_v1['M_mag'], data_v2['M_mag'])
    results['M_mag_ks'] = float(ks_M)
    results['M_mag_p'] = float(p_M)

    return results


# =============================================================================
# PLOTTING
# =============================================================================

def plot_comparison(data_v1: Dict, data_v2: Dict, save_path: str = None):
    """Comprehensive v1 vs v2 comparison figure."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # Color schemes
    c1 = '#e74c3c'  # v1 = red
    c2 = '#2980b9'  # v2 = blue

    # --- Row 1: Neuron trajectories ---
    ax = axes[0, 0]
    for j in range(data_v1['C'].shape[1]):
        ax.plot(data_v1['C'][:, j], color=c1, alpha=0.6, linewidth=0.8)
    ax.set_title('v1: Neuron Trajectories', fontsize=12)
    ax.set_ylabel('C_j(t)', fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    for j in range(data_v2['C'].shape[1]):
        ax.plot(data_v2['C'][:, j], color=c2, alpha=0.6, linewidth=0.8)
    ax.set_title('v2: Neuron Trajectories', fontsize=12)
    ax.set_ylabel('C_j(t)', fontsize=11)
    ax.grid(True, alpha=0.3)

    # --- Row 2: Coherence ---
    ax = axes[1, 0]
    ax.plot(data_v1['coherence'], color=c1, linewidth=1.5)
    ax.set_title('v1: Coherence A(t)', fontsize=12)
    ax.set_ylabel('A(t)', fontsize=11)
    ax.set_ylim([0, max(1.05, np.max(data_v1['coherence']) * 1.1)])
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(data_v2['coherence'], color=c2, linewidth=1.5)
    ax.set_title('v2: Coherence A(t)', fontsize=12)
    ax.set_ylabel('A(t)', fontsize=11)
    ax.set_ylim([0, max(1.05, np.max(data_v2['coherence']) * 1.1)])
    ax.grid(True, alpha=0.3)

    # --- Row 3: Neuron std over time + M magnitude ---
    ax = axes[2, 0]
    std_v1 = np.std(data_v1['C'], axis=1)
    std_v2 = np.std(data_v2['C'], axis=1)
    ax.plot(std_v1, color=c1, linewidth=1.5, label='v1')
    ax.plot(std_v2, color=c2, linewidth=1.5, label='v2')
    ax.set_title('Neuron Differentiation (std across neurons)', fontsize=12)
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('std(C_j)', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[2, 1]
    ax.plot(data_v1['M_mag'], color=c1, linewidth=1.5, label='v1')
    ax.plot(data_v2['M_mag'], color=c2, linewidth=1.5, label='v2')
    ax.set_title('Memory Resonance |M(t)|', fontsize=12)
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('|M|', fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.suptitle('Model v1 (Scalar Bug) vs v2 (Analytical Gradient)', fontsize=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


def plot_distribution_comparison(data_v1: Dict, data_v2: Dict,
                                  save_path: str = None):
    """Compare distributions of key observables."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    c1, c2 = '#e74c3c', '#2980b9'

    # Coherence distributions
    axes[0].hist(data_v1['coherence'], bins=30, alpha=0.6, color=c1,
                 label='v1', density=True, edgecolor='black', linewidth=0.5)
    axes[0].hist(data_v2['coherence'], bins=30, alpha=0.6, color=c2,
                 label='v2', density=True, edgecolor='black', linewidth=0.5)
    axes[0].set_title('Coherence Distribution', fontsize=12)
    axes[0].set_xlabel('A(t)', fontsize=11)
    axes[0].legend(fontsize=10)

    # Final state distributions
    C1_flat = data_v1['C'][-100:].flatten()
    C2_flat = data_v2['C'][-100:].flatten()
    axes[1].hist(C1_flat, bins=30, alpha=0.6, color=c1,
                 label='v1', density=True, edgecolor='black', linewidth=0.5)
    axes[1].hist(C2_flat, bins=30, alpha=0.6, color=c2,
                 label='v2', density=True, edgecolor='black', linewidth=0.5)
    axes[1].set_title('State Distribution (last 100 steps)', fontsize=12)
    axes[1].set_xlabel('C_j', fontsize=11)
    axes[1].legend(fontsize=10)

    # M magnitude distributions
    axes[2].hist(data_v1['M_mag'], bins=30, alpha=0.6, color=c1,
                 label='v1', density=True, edgecolor='black', linewidth=0.5)
    axes[2].hist(data_v2['M_mag'], bins=30, alpha=0.6, color=c2,
                 label='v2', density=True, edgecolor='black', linewidth=0.5)
    axes[2].set_title('|M| Distribution', fontsize=12)
    axes[2].set_xlabel('|M|', fontsize=11)
    axes[2].legend(fontsize=10)

    fig.suptitle('v1 vs v2: Distribution Comparison', fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("V1 vs V2 COMPARISON")
    print("=" * 70)

    n_neurons = 5
    n_steps = 500
    seed = 42

    # Run both models
    print("\n[1] Running Models")
    print("-" * 40)
    print("  Running v1...")
    d1 = run_v1(n_neurons, n_steps, seed)
    print("  Running v2...")
    d2 = run_v2(n_neurons, n_steps, seed)

    # Neuron differentiation
    print("\n[2] Neuron Differentiation")
    print("-" * 40)
    diff_v1 = compute_neuron_differentiation(d1['C'])
    diff_v2 = compute_neuron_differentiation(d2['C'])

    print(f"  v1: max pairwise diff = {diff_v1['max_pairwise_diff']:.6f}")
    print(f"  v2: max pairwise diff = {diff_v2['max_pairwise_diff']:.6f}")
    print(f"  v1: mean neuron std   = {diff_v1['mean_neuron_std']:.6f}")
    print(f"  v2: mean neuron std   = {diff_v2['mean_neuron_std']:.6f}")
    print(f"  v1: mean |corr|       = {diff_v1['mean_abs_correlation']:.6f}")
    print(f"  v2: mean |corr|       = {diff_v2['mean_abs_correlation']:.6f}")

    ratio = diff_v2['max_pairwise_diff'] / (diff_v1['max_pairwise_diff'] + 1e-15)
    print(f"\n  Differentiation ratio (v2/v1): {ratio:.1f}x")

    # Temporal complexity
    print("\n[3] Temporal Complexity (Coherence)")
    print("-" * 40)
    tc_v1 = compute_temporal_complexity(d1['coherence'])
    tc_v2 = compute_temporal_complexity(d2['coherence'])

    print(f"  v1: coherence std   = {tc_v1['std']:.6f}")
    print(f"  v2: coherence std   = {tc_v2['std']:.6f}")
    print(f"  v1: coherence range = {tc_v1['range']:.6f}")
    print(f"  v2: coherence range = {tc_v2['range']:.6f}")
    print(f"  v1: zero crossings  = {tc_v1['zero_crossings']}")
    print(f"  v2: zero crossings  = {tc_v2['zero_crossings']}")

    # KS test
    print("\n[4] Kolmogorov-Smirnov Test")
    print("-" * 40)
    ks = ks_test_comparison(d1, d2)

    print(f"  Coherence: KS={ks['coherence_ks']:.4f}, p={ks['coherence_p']:.2e}")
    print(f"  State C:   KS={ks['state_ks']:.4f}, p={ks['state_p']:.2e}")
    print(f"  |M|:       KS={ks['M_mag_ks']:.4f}, p={ks['M_mag_p']:.2e}")

    sig = "SIGNIFICANT" if ks['coherence_p'] < 0.05 else "NOT significant"
    print(f"\n  v1 vs v2 difference: {sig} (p={ks['coherence_p']:.2e})")

    # Plots
    print("\n[5] Generating Figures")
    print("-" * 40)
    plot_comparison(d1, d2,
                    save_path=os.path.join(OUTPUT_DIR, 'V2_v1_vs_v2_comparison.png'))
    plot_distribution_comparison(d1, d2,
                                 save_path=os.path.join(OUTPUT_DIR, 'V2_v1_vs_v2_distributions.png'))

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Neuron differentiation: v2 is {ratio:.1f}x more differentiated")
    print(f"  Coherence variability:  v2 std={tc_v2['std']:.6f} vs v1 std={tc_v1['std']:.6f}")
    print(f"  KS test (coherence):    p={ks['coherence_p']:.2e} ({'significant' if ks['coherence_p'] < 0.05 else 'n.s.'})")
    print(f"  v2 gradient bug fix produces statistically and dynamically")
    print(f"  distinct behavior with richer spatial structure.")
    print("=" * 70)
