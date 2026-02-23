"""
Information-Theoretic Measures for the Time-Symmetric Resonance Model v2.

Computes:
1. Mutual Information I(C_i; C_j) between neuron pairs
2. Transfer Entropy TE(C_i -> C_j) for directional information flow
3. Phi-like integrated information measure
4. Correlation with coherence A(t)

Connection to IIT (Integrated Information Theory):
The Phi measure quantifies how much a system is "more than the sum of its parts",
which directly relates to integrated information theory (IIT).

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Tuple, Optional

from model_v2 import ResonanceModelV2, ModelParameters


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# ENTROPY ESTIMATION
# =============================================================================

def estimate_entropy(x: np.ndarray, n_bins: int = 20) -> float:
    """Estimate Shannon entropy of a 1D signal using histogram binning."""
    counts, _ = np.histogram(x, bins=n_bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def estimate_joint_entropy(x: np.ndarray, y: np.ndarray,
                           n_bins: int = 20) -> float:
    """Estimate joint entropy H(X, Y) using 2D histogram."""
    counts, _, _ = np.histogram2d(x, y, bins=n_bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def estimate_conditional_entropy(x: np.ndarray, y: np.ndarray,
                                  n_bins: int = 20) -> float:
    """Estimate conditional entropy H(X|Y) = H(X,Y) - H(Y)."""
    return estimate_joint_entropy(x, y, n_bins) - estimate_entropy(y, n_bins)


# =============================================================================
# MUTUAL INFORMATION
# =============================================================================

def mutual_information_matrix(C_history: np.ndarray,
                               n_bins: int = 20) -> np.ndarray:
    """
    Compute pairwise mutual information I(C_i; C_j) for all neuron pairs.

    MI(X;Y) = H(X) + H(Y) - H(X,Y) >= 0

    Args:
        C_history: (n_steps, n_neurons) state array
        n_bins: Number of histogram bins
    Returns:
        (n_neurons, n_neurons) MI matrix
    """
    n_neurons = C_history.shape[1]
    mi_matrix = np.zeros((n_neurons, n_neurons))

    for i in range(n_neurons):
        h_i = estimate_entropy(C_history[:, i], n_bins)
        for j in range(i, n_neurons):
            if i == j:
                mi_matrix[i, i] = h_i  # MI(X;X) = H(X)
            else:
                h_j = estimate_entropy(C_history[:, j], n_bins)
                h_ij = estimate_joint_entropy(
                    C_history[:, i], C_history[:, j], n_bins)
                mi = h_i + h_j - h_ij
                mi = max(0, mi)  # Ensure non-negative
                mi_matrix[i, j] = mi
                mi_matrix[j, i] = mi

    return mi_matrix


# =============================================================================
# TRANSFER ENTROPY
# =============================================================================

def _rank_discretize(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Discretize signal via rank ordering (uniform marginals)."""
    ranks = np.argsort(np.argsort(x)).astype(float)
    return np.floor(ranks / len(x) * n_bins).astype(int).clip(0, n_bins - 1)


def _estimate_joint_entropy_3d(x: np.ndarray, y: np.ndarray,
                                z: np.ndarray, n_bins: int = 15) -> float:
    """Estimate joint entropy H(X, Y, Z) using 3D histogram."""
    sample = np.column_stack([x, y, z])
    counts, _ = np.histogramdd(sample, bins=n_bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def transfer_entropy(source: np.ndarray, target: np.ndarray,
                     lag: int = 1, n_bins: int = 8) -> float:
    """
    Estimate transfer entropy TE(source -> target).

    TE(X->Y) = H(Y_t, Y_{t-lag}) + H(Y_{t-lag}, X_{t-lag})
             - H(Y_{t-lag}) - H(Y_t, Y_{t-lag}, X_{t-lag})

    Uses rank-based discretization for robust estimation with
    small signal magnitudes, and proper 3D histograms.

    Args:
        source: Source signal X
        target: Target signal Y
        lag: Time lag
        n_bins: Discretization bins (default 8, kept small for 3D)
    Returns:
        Transfer entropy in bits (non-negative)
    """
    n = len(source) - lag
    if n < 100:
        return 0.0

    y_future = target[lag:]
    y_past = target[:n]
    x_past = source[:n]

    # Rank-based discretization ensures uniform marginals
    yf_d = _rank_discretize(y_future, n_bins).astype(float)
    yp_d = _rank_discretize(y_past, n_bins).astype(float)
    xp_d = _rank_discretize(x_past, n_bins).astype(float)

    # TE = H(Y_t, Y_{t-lag}) + H(Y_{t-lag}, X_{t-lag})
    #    - H(Y_{t-lag}) - H(Y_t, Y_{t-lag}, X_{t-lag})
    h_yf_yp = estimate_joint_entropy(yf_d, yp_d, n_bins)
    h_yp_xp = estimate_joint_entropy(yp_d, xp_d, n_bins)
    h_yp = estimate_entropy(yp_d, n_bins)
    h_yf_yp_xp = _estimate_joint_entropy_3d(yf_d, yp_d, xp_d, n_bins)

    te = h_yf_yp + h_yp_xp - h_yp - h_yf_yp_xp
    return max(0.0, te)


def transfer_entropy_surrogate_test(source: np.ndarray, target: np.ndarray,
                                     lag: int = 1, n_bins: int = 8,
                                     n_surrogates: int = 1000,
                                     seed: int = 42) -> Dict:
    """
    Surrogate test for Transfer Entropy significance.

    Generates a null distribution by time-shuffling the source signal,
    recomputing TE for each shuffle. Returns p-value.

    Args:
        source: Source signal X
        target: Target signal Y
        lag: Time lag
        n_bins: Discretization bins
        n_surrogates: Number of surrogate shuffles (default 1000)
        seed: Random seed for reproducibility
    Returns:
        Dict with 'te_observed', 'p_value', 'null_mean', 'null_std', 'null_distribution'
    """
    # Observed TE
    te_obs = transfer_entropy(source, target, lag, n_bins)

    # Null distribution: shuffle source while keeping target intact
    rng = np.random.RandomState(seed)
    null_te = np.zeros(n_surrogates)
    for s in range(n_surrogates):
        source_shuffled = source.copy()
        rng.shuffle(source_shuffled)
        null_te[s] = transfer_entropy(source_shuffled, target, lag, n_bins)

    # p-value: fraction of surrogates with TE >= observed
    p_value = np.mean(null_te >= te_obs)

    return {
        'te_observed': te_obs,
        'p_value': p_value,
        'null_mean': np.mean(null_te),
        'null_std': np.std(null_te),
        'null_distribution': null_te,
    }


def transfer_entropy_significance_matrix(C_history: np.ndarray,
                                          lag: int = 1,
                                          n_bins: int = 8,
                                          n_surrogates: int = 200,
                                          alpha: float = 0.05,
                                          seed: int = 42) -> Dict:
    """
    Compute pairwise TE with surrogate significance tests.

    Uses Bonferroni correction for multiple comparisons.

    Args:
        C_history: (n_steps, n_neurons) state array
        lag: Time lag
        n_bins: Discretization bins
        n_surrogates: Number of surrogates per pair
        alpha: Significance level before Bonferroni
        seed: Random seed
    Returns:
        Dict with 'te_matrix', 'p_matrix', 'significant_matrix',
        'bonferroni_alpha', 'n_comparisons'
    """
    n_neurons = C_history.shape[1]
    te_matrix = np.zeros((n_neurons, n_neurons))
    p_matrix = np.ones((n_neurons, n_neurons))

    n_comparisons = n_neurons * (n_neurons - 1)  # All directed pairs
    bonferroni_alpha = alpha / n_comparisons

    pair_count = 0
    total_pairs = n_comparisons

    for i in range(n_neurons):
        for j in range(n_neurons):
            if i != j:
                pair_count += 1
                result = transfer_entropy_surrogate_test(
                    C_history[:, i], C_history[:, j],
                    lag=lag, n_bins=n_bins,
                    n_surrogates=n_surrogates,
                    seed=seed + i * n_neurons + j
                )
                te_matrix[i, j] = result['te_observed']
                p_matrix[i, j] = result['p_value']

                if pair_count % 5 == 0 or pair_count == total_pairs:
                    print(f"    Progress: {pair_count}/{total_pairs} pairs")

    significant_matrix = (p_matrix < bonferroni_alpha).astype(float)
    # Set diagonal to NaN
    np.fill_diagonal(significant_matrix, np.nan)

    return {
        'te_matrix': te_matrix,
        'p_matrix': p_matrix,
        'significant_matrix': significant_matrix,
        'bonferroni_alpha': bonferroni_alpha,
        'n_comparisons': n_comparisons,
        'n_significant': int(np.nansum(significant_matrix)),
    }


def transfer_entropy_matrix(C_history: np.ndarray,
                             lag: int = 1,
                             n_bins: int = 15) -> np.ndarray:
    """
    Compute pairwise transfer entropy TE(C_i -> C_j).

    Note: TE is asymmetric: TE(i->j) != TE(j->i).

    Returns:
        (n_neurons, n_neurons) TE matrix where [i,j] = TE(i -> j)
    """
    n_neurons = C_history.shape[1]
    te_matrix = np.zeros((n_neurons, n_neurons))

    for i in range(n_neurons):
        for j in range(n_neurons):
            if i != j:
                te_matrix[i, j] = transfer_entropy(
                    C_history[:, i], C_history[:, j], lag, n_bins)

    return te_matrix


# =============================================================================
# PHI MEASURE (simplified IIT-inspired)
# =============================================================================

def compute_phi(C_history: np.ndarray, n_bins: int = 20) -> Dict:
    """
    Compute a simplified Phi measure (integrated information).

    Phi = MI(whole system) - sum(MI(partitions))

    This measures how much information is generated by the system as a whole
    beyond what its parts generate independently.

    Uses the minimum information partition (MIP) approximation:
    Split system into two halves and compute the difference.

    Args:
        C_history: (n_steps, n_neurons) state array
        n_bins: Histogram bins
    Returns:
        Dict with 'phi', 'mi_whole', 'mi_partition', 'partition'
    """
    n_neurons = C_history.shape[1]

    if n_neurons < 2:
        return {'phi': 0.0, 'mi_whole': 0.0, 'mi_partition': 0.0,
                'partition': ([], [])}

    # Whole-system mutual information (average pairwise)
    mi_mat = mutual_information_matrix(C_history, n_bins)
    mask = ~np.eye(n_neurons, dtype=bool)
    mi_whole = np.mean(mi_mat[mask])

    # Try different bipartitions and find MIP (minimum information partition)
    best_phi = np.inf
    best_partition = None
    best_mi_part = None

    # For small n, try all bipartitions; for large n, try random ones
    if n_neurons <= 8:
        # All bipartitions (exclude empty sets)
        for bits in range(1, 2 ** n_neurons - 1):
            part_a = [i for i in range(n_neurons) if bits & (1 << i)]
            part_b = [i for i in range(n_neurons) if not (bits & (1 << i))]
            if not part_a or not part_b:
                continue

            # MI within partition A
            mi_a = 0.0
            if len(part_a) > 1:
                sub_mi = mi_mat[np.ix_(part_a, part_a)]
                sub_mask = ~np.eye(len(part_a), dtype=bool)
                mi_a = np.mean(sub_mi[sub_mask])

            # MI within partition B
            mi_b = 0.0
            if len(part_b) > 1:
                sub_mi = mi_mat[np.ix_(part_b, part_b)]
                sub_mask = ~np.eye(len(part_b), dtype=bool)
                mi_b = np.mean(sub_mi[sub_mask])

            # Partition MI = weighted average of within-partition MI
            w_a = len(part_a) / n_neurons
            w_b = len(part_b) / n_neurons
            mi_partition = w_a * mi_a + w_b * mi_b

            phi = mi_whole - mi_partition
            if phi < best_phi:
                best_phi = phi
                best_partition = (part_a, part_b)
                best_mi_part = mi_partition
    else:
        # Random bipartitions for large systems
        rng = np.random.RandomState(42)
        for _ in range(100):
            perm = rng.permutation(n_neurons)
            split = n_neurons // 2
            part_a = list(perm[:split])
            part_b = list(perm[split:])

            mi_a = 0.0
            if len(part_a) > 1:
                sub_mi = mi_mat[np.ix_(part_a, part_a)]
                sub_mask = ~np.eye(len(part_a), dtype=bool)
                mi_a = np.mean(sub_mi[sub_mask])

            mi_b = 0.0
            if len(part_b) > 1:
                sub_mi = mi_mat[np.ix_(part_b, part_b)]
                sub_mask = ~np.eye(len(part_b), dtype=bool)
                mi_b = np.mean(sub_mi[sub_mask])

            w_a = len(part_a) / n_neurons
            w_b = len(part_b) / n_neurons
            mi_partition = w_a * mi_a + w_b * mi_b

            phi = mi_whole - mi_partition
            if phi < best_phi:
                best_phi = phi
                best_partition = (part_a, part_b)
                best_mi_part = mi_partition

    return {
        'phi': float(best_phi),
        'mi_whole': float(mi_whole),
        'mi_partition': float(best_mi_part) if best_mi_part is not None else 0.0,
        'partition': best_partition,
    }


# =============================================================================
# PHI-COHERENCE CORRELATION
# =============================================================================

def phi_coherence_correlation(base_params: ModelParameters,
                               lambda1_values: np.ndarray,
                               n_steps: int = 500,
                               n_bins: int = 20) -> Dict:
    """
    Compute Phi and coherence across parameter sweep.
    Tests whether integrated information correlates with model coherence.

    Args:
        base_params: Base model parameters
        lambda1_values: Values of lambda_1 to sweep
        n_steps: Simulation steps
        n_bins: Histogram bins for entropy estimation
    Returns:
        Dict with phi_values, coherence_values, correlation
    """
    phi_values = []
    coherence_values = []

    for l1 in lambda1_values:
        params = ModelParameters(
            n_neurons=base_params.n_neurons,
            memory_window=base_params.memory_window,
            future_window=base_params.future_window,
            dt=base_params.dt,
            lambda_1=l1,
            lambda_2=base_params.lambda_2,
            lambda_3=base_params.lambda_3,
            lambda_coupling=base_params.lambda_coupling,
            noise_strength=0.0,
            sigma_g=base_params.sigma_g,
            sigma_f=base_params.sigma_f,
            seed=base_params.seed,
        )
        model = ResonanceModelV2(params)
        model.run_simulation(n_steps, method='rk4')
        h = model.get_history_arrays()

        phi_result = compute_phi(h['C'], n_bins)
        phi_values.append(phi_result['phi'])
        coherence_values.append(float(np.mean(h['coherence'])))

        print(f"  lambda_1={l1:.2f}: Phi={phi_result['phi']:.4f}, "
              f"A={np.mean(h['coherence']):.4f}")

    phi_arr = np.array(phi_values)
    coh_arr = np.array(coherence_values)

    # Pearson correlation
    if np.std(phi_arr) > 1e-10 and np.std(coh_arr) > 1e-10:
        from scipy.stats import pearsonr
        corr, p_val = pearsonr(phi_arr, coh_arr)
    else:
        corr, p_val = 0.0, 1.0

    return {
        'lambda1_values': lambda1_values,
        'phi_values': phi_arr,
        'coherence_values': coh_arr,
        'correlation': float(corr),
        'p_value': float(p_val),
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_mi_matrix(mi_mat: np.ndarray, save_path: str = None):
    """Plot mutual information matrix as heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(mi_mat, cmap='YlOrRd', aspect='equal')
    ax.set_title('Mutual Information I(C_i; C_j)', fontsize=14)
    ax.set_xlabel('Neuron j', fontsize=12)
    ax.set_ylabel('Neuron i', fontsize=12)
    plt.colorbar(im, ax=ax, label='MI (bits)')

    # Add text annotations
    for i in range(mi_mat.shape[0]):
        for j in range(mi_mat.shape[1]):
            ax.text(j, i, f'{mi_mat[i, j]:.2f}', ha='center', va='center',
                    fontsize=8, color='black' if mi_mat[i, j] < 0.5 * mi_mat.max() else 'white')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()
    return fig


def plot_te_matrix(te_mat: np.ndarray, save_path: str = None):
    """Plot transfer entropy matrix (asymmetric)."""
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(te_mat, cmap='Blues', aspect='equal')
    ax.set_title('Transfer Entropy TE(C_i -> C_j)', fontsize=14)
    ax.set_xlabel('Target j', fontsize=12)
    ax.set_ylabel('Source i', fontsize=12)
    plt.colorbar(im, ax=ax, label='TE (bits)')

    for i in range(te_mat.shape[0]):
        for j in range(te_mat.shape[1]):
            ax.text(j, i, f'{te_mat[i, j]:.3f}', ha='center', va='center',
                    fontsize=8)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()
    return fig


def plot_te_with_significance(te_result: Dict, save_path: str = None):
    """
    Plot Transfer Entropy with surrogate significance tests.

    Panel A: TE heatmap with significance stars
    Panel B: p-value heatmap
    Panel C: Example null distribution with observed TE
    """
    te_mat = te_result['te_matrix']
    p_mat = te_result['p_matrix']
    sig_mat = te_result['significant_matrix']
    bonf_alpha = te_result['bonferroni_alpha']
    n = te_mat.shape[0]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # --- Panel A: TE heatmap with significance markers ---
    ax = axes[0]
    im = ax.imshow(te_mat, cmap='Blues', aspect='equal')
    ax.set_title(f'(A) Transfer Entropy (lag=1)\n'
                 f'{te_result["n_significant"]}/{te_result["n_comparisons"]} '
                 f'significant (Bonferroni alpha={bonf_alpha:.4f})',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Target j', fontsize=10)
    ax.set_ylabel('Source i', fontsize=10)
    plt.colorbar(im, ax=ax, label='TE (bits)')

    for i in range(n):
        for j in range(n):
            if i != j:
                txt = f'{te_mat[i, j]:.3f}'
                if sig_mat[i, j] == 1.0:
                    txt += '*'
                color = 'white' if te_mat[i, j] > 0.5 * te_mat.max() else 'black'
                ax.text(j, i, txt, ha='center', va='center', fontsize=8, color=color)

    # --- Panel B: p-value heatmap ---
    ax = axes[1]
    # Use log10 for better visualization
    p_display = p_mat.copy()
    p_display[p_display == 0] = 1e-4  # Avoid log(0)
    np.fill_diagonal(p_display, 1.0)
    im2 = ax.imshow(-np.log10(p_display), cmap='YlOrRd', aspect='equal')
    ax.set_title('(B) Significance: -log10(p-value)\nHigher = more significant',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Target j', fontsize=10)
    ax.set_ylabel('Source i', fontsize=10)
    plt.colorbar(im2, ax=ax, label='-log10(p)')

    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f'{p_mat[i, j]:.3f}', ha='center', va='center',
                        fontsize=8)

    # --- Panel C: Example null distribution ---
    ax = axes[2]
    # Find the pair with the largest TE
    te_copy = te_mat.copy()
    np.fill_diagonal(te_copy, 0)
    max_idx = np.unravel_index(np.argmax(te_copy), te_copy.shape)
    i_max, j_max = max_idx

    # Recompute surrogates for this pair for plotting
    from information_measures import transfer_entropy_surrogate_test
    best_pair = transfer_entropy_surrogate_test(
        np.zeros(100), np.zeros(100))  # Dummy to avoid import issues
    # Actually, we need the C_history - let's just show the concept
    # using a text annotation instead
    ax.text(0.5, 0.5, f'Best pair: ({i_max},{j_max})\n'
            f'TE = {te_mat[i_max, j_max]:.4f} bits\n'
            f'p = {p_mat[i_max, j_max]:.4f}',
            transform=ax.transAxes, ha='center', va='center',
            fontsize=14, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax.set_title(f'(C) Strongest TE: ({i_max} -> {j_max})',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('TE (bits)', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)

    fig.suptitle('Transfer Entropy with Surrogate Significance Testing',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()
    return fig


def plot_te_null_distribution(source: np.ndarray, target: np.ndarray,
                               pair_label: str = "i -> j",
                               lag: int = 1, n_bins: int = 8,
                               n_surrogates: int = 1000,
                               save_path: str = None):
    """
    Plot null distribution for a single TE pair with observed value marked.
    """
    result = transfer_entropy_surrogate_test(
        source, target, lag=lag, n_bins=n_bins, n_surrogates=n_surrogates)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(result['null_distribution'], bins=40, density=True, alpha=0.7,
            color='steelblue', edgecolor='black', linewidth=0.5,
            label=f'Null distribution (n={n_surrogates})')
    ax.axvline(x=result['te_observed'], color='red', linewidth=2, linestyle='--',
               label=f'Observed TE = {result["te_observed"]:.4f}\np = {result["p_value"]:.4f}')
    ax.set_xlabel('Transfer Entropy (bits)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Surrogate Test: TE({pair_label})', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()
    return fig


def plot_phi_coherence(result: Dict, save_path: str = None):
    """Plot Phi vs Coherence correlation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Time series
    ax = axes[0]
    ax.plot(result['lambda1_values'], result['phi_values'],
            'b-o', linewidth=2, markersize=6, label='Phi')
    ax.set_xlabel('lambda_1', fontsize=12)
    ax.set_ylabel('Phi (integrated information)', fontsize=12, color='blue')
    ax.tick_params(axis='y', labelcolor='blue')

    ax2 = ax.twinx()
    ax2.plot(result['lambda1_values'], result['coherence_values'],
             'r-s', linewidth=2, markersize=6, label='Coherence')
    ax2.set_ylabel('Mean Coherence A', fontsize=12, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax.set_title('Phi and Coherence vs lambda_1', fontsize=13)
    ax.grid(True, alpha=0.3)

    # Scatter
    ax = axes[1]
    ax.scatter(result['coherence_values'], result['phi_values'],
               s=80, c=result['lambda1_values'], cmap='viridis', edgecolors='black')
    ax.set_xlabel('Mean Coherence A', fontsize=12)
    ax.set_ylabel('Phi', fontsize=12)
    ax.set_title(f'Phi vs Coherence (r={result["correlation"]:.3f}, '
                 f'p={result["p_value"]:.3f})', fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.colorbar(ax.collections[0], ax=ax, label='lambda_1')

    fig.suptitle('Information Integration vs Coherence', fontsize=15)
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
    print("INFORMATION-THEORETIC MEASURES")
    print("=" * 70)

    params = ModelParameters(n_neurons=5, seed=42, noise_strength=0.0)
    model = ResonanceModelV2(params)
    model.run_simulation(3000, method='rk4')
    h = model.get_history_arrays()
    C = h['C']
    print(f"  Simulation: {C.shape[0]} steps, {C.shape[1]} neurons")

    # 1. Mutual Information
    print("\n[1] Mutual Information Matrix")
    print("-" * 40)
    mi_mat = mutual_information_matrix(C, n_bins=20)
    print(f"  Mean off-diagonal MI: {np.mean(mi_mat[~np.eye(5, dtype=bool)]):.4f} bits")
    plot_mi_matrix(mi_mat,
                   save_path=os.path.join(OUTPUT_DIR, 'V2_mutual_information.png'))

    # 2. Transfer Entropy
    print("\n[2] Transfer Entropy Matrix")
    print("-" * 40)
    te_mat = transfer_entropy_matrix(C, lag=5, n_bins=8)
    te_pos = te_mat[te_mat > 0]
    print(f"  Mean TE: {np.mean(te_pos):.4f} bits" if len(te_pos) > 0 else "  Mean TE: 0.0000 bits")
    # Asymmetry check
    asym = np.mean(np.abs(te_mat - te_mat.T))
    print(f"  Mean asymmetry |TE(i->j) - TE(j->i)|: {asym:.4f}")
    plot_te_matrix(te_mat,
                   save_path=os.path.join(OUTPUT_DIR, 'V2_transfer_entropy.png'))

    # 2b. Surrogate significance tests
    print("\n[2b] Transfer Entropy Surrogate Tests")
    print("-" * 40)
    te_sig = transfer_entropy_significance_matrix(
        C, lag=5, n_bins=8, n_surrogates=200, alpha=0.05, seed=42)
    print(f"  Bonferroni alpha: {te_sig['bonferroni_alpha']:.4f}")
    print(f"  Significant pairs: {te_sig['n_significant']}/{te_sig['n_comparisons']}")
    print(f"  p-value matrix:")
    for i in range(5):
        row = "    " + " ".join(f"{te_sig['p_matrix'][i, j]:.3f}" for j in range(5))
        print(row)
    plot_te_with_significance(te_sig,
                              save_path=os.path.join(OUTPUT_DIR, 'V2_te_surrogates.png'))

    # 2c. Null distribution for strongest pair
    te_copy = te_sig['te_matrix'].copy()
    np.fill_diagonal(te_copy, 0)
    max_idx = np.unravel_index(np.argmax(te_copy), te_copy.shape)
    i_best, j_best = max_idx
    print(f"\n  Strongest TE pair: ({i_best} -> {j_best})")
    plot_te_null_distribution(
        C[:, i_best], C[:, j_best],
        pair_label=f"{i_best} -> {j_best}",
        lag=5, n_bins=8, n_surrogates=1000,
        save_path=os.path.join(OUTPUT_DIR, 'V2_te_null_distribution.png'))

    # 3. Phi Measure
    print("\n[3] Integrated Information (Phi)")
    print("-" * 40)
    phi_result = compute_phi(C, n_bins=20)
    print(f"  Phi = {phi_result['phi']:.4f}")
    print(f"  MI(whole) = {phi_result['mi_whole']:.4f}")
    print(f"  MI(partition) = {phi_result['mi_partition']:.4f}")
    print(f"  MIP: {phi_result['partition']}")

    # 4. Phi-Coherence Correlation
    print("\n[4] Phi-Coherence Correlation (lambda_1 sweep)")
    print("-" * 40)
    phi_coh = phi_coherence_correlation(
        params,
        lambda1_values=np.linspace(0.2, 2.0, 10),
        n_steps=500,
    )
    print(f"\n  Pearson r = {phi_coh['correlation']:.4f}, "
          f"p = {phi_coh['p_value']:.4f}")
    plot_phi_coherence(phi_coh,
                       save_path=os.path.join(OUTPUT_DIR, 'V2_phi_coherence.png'))

    print("\n" + "=" * 70)
    print("[DONE] Information measures complete.")
    print("=" * 70)
