"""
Connectome Simulation: Structural Constraint Experiment.

Tests whether anatomically derived connectivity constraints alter
model dynamics compared to random coupling. This is a STRUCTURAL
CONSTRAINT experiment, NOT a "biological replication".

Data source (primary): ENIGMA Toolbox with Griffa et al. 2022
Fallback: Synthetic small-world matrix

Author: Hermann Bauer
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
from typing import Dict, Optional

from model_v2 import ResonanceModelV2, ModelParameters
from spectral_analysis import (
    DT_MODEL, FS_MODEL, FS_BIO_HZ, model_freq_to_bio_hz, _bandpower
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
# CONNECTOME LOADING
# =============================================================================

def _check_enigma_available() -> bool:
    """Check if ENIGMA toolbox is available."""
    try:
        from enigmatoolbox.datasets import load_sc
        return True
    except ImportError:
        return False


def load_connectome(parcellation: str = 'aparc',
                     n_parcels: int = None) -> Dict:
    """Load connectome matrix from ENIGMA or generate fallback.

    Args:
        parcellation: Parcellation scheme (for ENIGMA)
        n_parcels: Number of parcels (for fallback generation)
    Returns:
        Dict with 'W_raw', 'labels', 'source'
    """
    if _check_enigma_available():
        try:
            from enigmatoolbox.datasets import load_sc
            # Try to load structural connectivity
            sc_matrix = load_sc(parcellation=parcellation)
            print(f"  Loaded ENIGMA connectome: {sc_matrix.shape}")
            return {
                'W_raw': sc_matrix,
                'labels': [f'P{i}' for i in range(sc_matrix.shape[0])],
                'source': f'ENIGMA ({parcellation})',
            }
        except Exception as e:
            print(f"  ENIGMA loading failed: {e}")

    # Fallback: Generate small-world connectome
    print("  Using fallback: synthetic small-world connectome")
    if n_parcels is None:
        n_parcels = 68  # Desikan-Killiany atlas size

    return _generate_smallworld_connectome(n_parcels)


def _generate_smallworld_connectome(n: int, k: int = 6,
                                      p_rewire: float = 0.1,
                                      seed: int = 42) -> Dict:
    """Generate a small-world connectivity matrix (Watts-Strogatz like).

    Args:
        n: Number of nodes
        k: Number of nearest neighbors (must be even)
        p_rewire: Rewiring probability
        seed: Random seed
    Returns:
        Dict with 'W_raw', 'labels', 'source'
    """
    rng = np.random.RandomState(seed)

    # Start with ring lattice
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(1, k // 2 + 1):
            W[i, (i + j) % n] = 1.0
            W[i, (i - j) % n] = 1.0

    # Rewire edges
    for i in range(n):
        for j in range(1, k // 2 + 1):
            if rng.random() < p_rewire:
                # Remove old edge, add new random one
                target = (i + j) % n
                W[i, target] = 0.0
                # Pick new target
                new_target = rng.randint(n)
                while new_target == i or W[i, new_target] > 0:
                    new_target = rng.randint(n)
                W[i, new_target] = 1.0

    # Symmetrize
    W = (W + W.T) / 2.0

    # Add distance-dependent weights
    for i in range(n):
        for j in range(i + 1, n):
            if W[i, j] > 0:
                dist = min(abs(i - j), n - abs(i - j))
                weight = np.exp(-dist / (n / 4.0))
                W[i, j] = weight
                W[j, i] = weight

    np.fill_diagonal(W, 0.0)

    return {
        'W_raw': W,
        'labels': [f'Node{i}' for i in range(n)],
        'source': f'Small-world (n={n}, k={k}, p={p_rewire})',
    }


def prepare_connectome_W(W_raw: np.ndarray) -> np.ndarray:
    """Symmetrize, zero diagonal, spectral normalization.

    Same normalization as model_v2.py:
    W = W_raw / sigma_max(W_raw) so coupling strength is
    controlled solely by lambda_coupling.
    """
    W = W_raw.copy()
    # Symmetrize
    W = (W + W.T) / 2.0
    # Zero diagonal
    np.fill_diagonal(W, 0.0)
    # Spectral normalization
    sigma_max = np.linalg.svd(W, compute_uv=False)[0]
    if sigma_max > 1e-10:
        W = W / sigma_max
    return W


# =============================================================================
# SIMULATION
# =============================================================================

def simulate_with_W(W: np.ndarray, params_override: Dict = None,
                     n_steps: int = 10000, n_settle: int = 1000,
                     seed: int = 42) -> Dict:
    """Run TRM simulation with a given W coupling matrix.

    Args:
        W: Pre-normalized coupling matrix (n x n)
        params_override: Optional parameter overrides
        n_steps: Simulation steps
        n_settle: Settle steps
        seed: Random seed
    Returns:
        Dict with history arrays and computed metrics
    """
    n = W.shape[0]
    params = ModelParameters(
        n_neurons=n, seed=seed,
        lambda_3=0.3, lambda_coupling=0.1,
        noise_strength=0.01, dt=DT_MODEL,
    )
    if params_override:
        for k, v in params_override.items():
            setattr(params, k, v)

    model = ResonanceModelV2(params)
    model.W_coupling = W  # Replace with our W

    # Settle
    model.run_simulation(n_settle)
    model.history = []

    # Main
    model.run_simulation(n_steps)
    h = model.get_history_arrays()

    # Metrics
    C_mean = np.mean(h['C'], axis=1)
    coherence_mean = float(np.mean(h['coherence']))
    coherence_std = float(np.std(h['coherence']))

    # PSD
    freq_m, psd_m = compute_welch_psd(C_mean, fs=FS_MODEL)
    freq_bio = model_freq_to_bio_hz(freq_m)
    fit = robust_spectral_fit(freq_bio, psd_m)

    return {
        'coherence_mean': coherence_mean,
        'coherence_std': coherence_std,
        'spectral_exponent': fit['alpha'],
        'r_squared': fit['r_squared'],
        'C_mean': C_mean,
        'freq_bio': freq_bio,
        'psd': psd_m,
        'history': h,
    }


def compare_random_vs_connectome(n_parcels: int = 20,
                                   n_seeds: int = 5,
                                   n_steps: int = 8000,
                                   n_settle: int = 1000) -> Dict:
    """Compare: Random W vs Connectome W dynamics.

    Args:
        n_parcels: Number of nodes (reduced for tractability)
        n_seeds: Seeds per condition
        n_steps: Simulation steps
        n_settle: Settle steps
    Returns:
        Dict with comparison results
    """
    print(f"  Comparing Random vs Connectome (n={n_parcels}, {n_seeds} seeds)")

    # Load or generate connectome
    conn = load_connectome(n_parcels=n_parcels)
    W_conn_raw = conn['W_raw']

    # Reduce to n_parcels if larger
    if W_conn_raw.shape[0] > n_parcels:
        W_conn_raw = W_conn_raw[:n_parcels, :n_parcels]

    W_conn = prepare_connectome_W(W_conn_raw)
    n = W_conn.shape[0]

    results = {'random': [], 'connectome': []}

    for seed in range(n_seeds):
        # Random W (standard model initialization)
        rng = np.random.RandomState(seed + 300)
        W_rand_raw = rng.randn(n, n) * 0.05
        np.fill_diagonal(W_rand_raw, 0.0)
        sigma_max = np.linalg.svd(W_rand_raw, compute_uv=False)[0]
        if sigma_max > 1e-10:
            W_rand = W_rand_raw / sigma_max
        else:
            W_rand = W_rand_raw

        # Simulate both
        r_random = simulate_with_W(W_rand, n_steps=n_steps,
                                     n_settle=n_settle, seed=seed + 400)
        r_conn = simulate_with_W(W_conn, n_steps=n_steps,
                                   n_settle=n_settle, seed=seed + 400)

        results['random'].append(r_random)
        results['connectome'].append(r_conn)

        print(f"    Seed {seed}: Random coh={r_random['coherence_mean']:.3f}, "
              f"alpha={r_random['spectral_exponent']:.2f} | "
              f"Conn coh={r_conn['coherence_mean']:.3f}, "
              f"alpha={r_conn['spectral_exponent']:.2f}")

    # Aggregate
    for cond in ['random', 'connectome']:
        cohs = [r['coherence_mean'] for r in results[cond]]
        alphas = [r['spectral_exponent'] for r in results[cond]]
        results[f'{cond}_coherence_mean'] = float(np.mean(cohs))
        results[f'{cond}_coherence_se'] = float(np.std(cohs) / np.sqrt(len(cohs)))
        results[f'{cond}_alpha_mean'] = float(np.mean(alphas))
        results[f'{cond}_alpha_se'] = float(np.std(alphas) / np.sqrt(len(alphas)))

    results['source'] = conn['source']
    results['n_parcels'] = n

    return results


# =============================================================================
# PLOTTING
# =============================================================================

def plot_connectome_comparison(results: Dict) -> plt.Figure:
    """Comparison plot: Random vs Connectome dynamics."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    conditions = ['random', 'connectome']
    colors = {'random': '#1f77b4', 'connectome': '#d62728'}
    labels = {'random': 'Random W', 'connectome': 'Connectome W'}

    # --- Panel A: Coherence comparison ---
    ax = axes[0]
    for i, cond in enumerate(conditions):
        cohs = [r['coherence_mean'] for r in results[cond]]
        ax.bar(i, np.mean(cohs), yerr=np.std(cohs) / np.sqrt(len(cohs)),
               color=colors[cond], alpha=0.7, capsize=5, label=labels[cond])
        # Individual points
        ax.scatter([i] * len(cohs), cohs, color=colors[cond], alpha=0.5,
                   zorder=3, s=30)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([labels[c] for c in conditions])
    ax.set_ylabel('Mean Coherence', fontsize=11)
    ax.set_title('(A) Coherence', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, None)

    # --- Panel B: Spectral exponent ---
    ax = axes[1]
    for i, cond in enumerate(conditions):
        alphas = [r['spectral_exponent'] for r in results[cond]]
        ax.bar(i, np.mean(alphas), yerr=np.std(alphas) / np.sqrt(len(alphas)),
               color=colors[cond], alpha=0.7, capsize=5, label=labels[cond])
        ax.scatter([i] * len(alphas), alphas, color=colors[cond], alpha=0.5,
                   zorder=3, s=30)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([labels[c] for c in conditions])
    ax.set_ylabel('Spectral Exponent', fontsize=11)
    ax.set_title('(B) Spectral Exponent', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # --- Panel C: PSD overlay ---
    ax = axes[2]
    for cond in conditions:
        # Use first seed as representative
        r = results[cond][0]
        valid = (r['freq_bio'] > 0) & (r['psd'] > 0)
        ax.loglog(r['freq_bio'][valid], r['psd'][valid],
                  color=colors[cond], linewidth=1.5, label=labels[cond])
    ax.set_xlabel('Frequency (Hz, biological)', fontsize=11)
    ax.set_ylabel('PSD', fontsize=11)
    ax.set_title('(C) Power Spectrum', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim(0.5, 500)

    source = results.get('source', 'Unknown')
    fig.suptitle(f'Structural Constraint Experiment: Random vs Connectome\n'
                 f'(Source: {source}, n={results["n_parcels"]})',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN
# =============================================================================

def run_connectome_experiment(n_parcels: int = 20, n_seeds: int = 5) -> Dict:
    """Run full connectome comparison experiment."""
    t_start = time.time()

    print("\n" + "=" * 70)
    print("CONNECTOME SIMULATION: STRUCTURAL CONSTRAINT EXPERIMENT")
    print("=" * 70)

    results = compare_random_vs_connectome(
        n_parcels=n_parcels, n_seeds=n_seeds)

    print(f"\n  Results:")
    print(f"    Random W:     coh={results['random_coherence_mean']:.3f} "
          f"+/- {results['random_coherence_se']:.3f}, "
          f"alpha={results['random_alpha_mean']:.2f} "
          f"+/- {results['random_alpha_se']:.2f}")
    print(f"    Connectome W: coh={results['connectome_coherence_mean']:.3f} "
          f"+/- {results['connectome_coherence_se']:.3f}, "
          f"alpha={results['connectome_alpha_mean']:.2f} "
          f"+/- {results['connectome_alpha_se']:.2f}")

    # Plot
    fig = plot_connectome_comparison(results)
    save_fig(fig, 'V2_connectome_comparison.png')

    total_time = time.time() - t_start
    print(f"\n  Total time: {total_time:.1f}s")

    return results


if __name__ == "__main__":
    results = run_connectome_experiment(n_parcels=20, n_seeds=5)
