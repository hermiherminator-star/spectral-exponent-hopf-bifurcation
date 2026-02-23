"""
KSG (Kraskov-Stoegbauer-Grassberger) Mutual Information Estimator.

K-nearest-neighbor based MI estimation that avoids histogram binning bias.
Reference: Kraskov, Stoegbauer, Grassberger (2004) PRE 69, 066138.

Advantages over histogram-based MI:
1. No bin-width selection problem
2. Adaptive resolution (fine where data is dense)
3. Consistent estimator (converges to true MI)
4. Works well in higher dimensions

Author: Hermann Bauer
"""

import numpy as np
from scipy.spatial import KDTree
from scipy.special import digamma
import matplotlib.pyplot as plt
import os
from typing import Tuple, Optional

from model_v2 import ResonanceModelV2, ModelParameters

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# KSG ALGORITHM 1 (Kraskov et al. 2004)
# =============================================================================

def ksg_mutual_information(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """
    Estimate mutual information I(X; Y) using the KSG Algorithm 1.

    I(X;Y) = psi(k) - <psi(n_x + 1) + psi(n_y + 1)> + psi(N)

    where:
    - psi is the digamma function
    - k is the number of nearest neighbors
    - n_x, n_y are the number of points within the k-th neighbor distance
      in the marginal spaces
    - N is the total number of data points
    - <...> denotes average over all data points

    Args:
        x: 1D array, shape (N,)
        y: 1D array, shape (N,)
        k: Number of nearest neighbors (default 3)
    Returns:
        Estimated MI in nats. Divide by log(2) for bits.
    """
    N = len(x)
    assert len(y) == N, "x and y must have same length"
    assert N > k + 1, f"Need at least k+2={k+2} data points, got {N}"

    # Reshape to 2D for KDTree
    x_2d = x.reshape(-1, 1)
    y_2d = y.reshape(-1, 1)
    xy = np.column_stack([x, y])

    # Build KD-trees
    tree_xy = KDTree(xy)
    tree_x = KDTree(x_2d)
    tree_y = KDTree(y_2d)

    # For each point, find distance to k-th nearest neighbor in joint space
    # (k+1 because query includes the point itself)
    dists_xy, _ = tree_xy.query(xy, k=k + 1, p=np.inf)  # Chebyshev (max) norm
    eps_array = dists_xy[:, -1]  # k-th neighbor distance

    # Count points within eps in marginal spaces
    # n_x[i] = number of points j != i with |x_i - x_j| <= eps_i
    # n_y[i] = number of points j != i with |y_i - y_j| <= eps_i
    n_x = np.zeros(N, dtype=int)
    n_y = np.zeros(N, dtype=int)

    for i in range(N):
        eps_i = eps_array[i]
        if eps_i < 1e-15:
            # Degenerate case: k neighbors at same point
            eps_i = 1e-15

        # Count points strictly within eps_i in each marginal
        # We subtract 1 to exclude the point itself
        n_x[i] = tree_x.query_ball_point(x_2d[i], eps_i, p=np.inf,
                                          return_length=True) - 1
        n_y[i] = tree_y.query_ball_point(y_2d[i], eps_i, p=np.inf,
                                          return_length=True) - 1

    # KSG formula
    mi_nats = digamma(k) - np.mean(digamma(n_x + 1) + digamma(n_y + 1)) + digamma(N)
    return max(0.0, mi_nats)  # MI is non-negative


def ksg_mutual_information_bits(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """KSG MI in bits (divide nats by log(2))."""
    return ksg_mutual_information(x, y, k) / np.log(2)


def ksg_mutual_information_matrix(C_history: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Compute pairwise KSG MI I(C_i; C_j) for all neuron pairs.

    Args:
        C_history: (n_steps, n_neurons) state array
        k: Number of nearest neighbors for KSG
    Returns:
        (n_neurons, n_neurons) MI matrix in bits
    """
    n_neurons = C_history.shape[1]
    mi_matrix = np.zeros((n_neurons, n_neurons))

    for i in range(n_neurons):
        # MI(X;X) = H(X) -- estimate via KSG with self
        # For diagonal, use entropy estimate
        mi_matrix[i, i] = _ksg_entropy_bits(C_history[:, i], k)
        for j in range(i + 1, n_neurons):
            mi = ksg_mutual_information_bits(C_history[:, i], C_history[:, j], k)
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi

    return mi_matrix


def _ksg_entropy_bits(x: np.ndarray, k: int = 3) -> float:
    """
    Estimate entropy H(X) using k-NN method (Kozachenko-Leonenko estimator).

    H(X) = psi(N) - psi(k) + log(V_d) + (d/N) * sum(log(eps_i))

    For d=1: V_1 = 2 (length of unit ball in 1D with Chebyshev norm)

    Args:
        x: 1D array
        k: Number of nearest neighbors
    Returns:
        Entropy in bits
    """
    N = len(x)
    x_2d = x.reshape(-1, 1)
    tree = KDTree(x_2d)

    dists, _ = tree.query(x_2d, k=k + 1, p=np.inf)
    eps_array = dists[:, -1]

    # Avoid log(0)
    eps_array = np.maximum(eps_array, 1e-15)

    # KL estimator for 1D
    h_nats = digamma(N) - digamma(k) + np.log(2.0) + np.mean(np.log(eps_array))
    return max(0.0, h_nats / np.log(2))


# =============================================================================
# HISTOGRAM MI (for comparison)
# =============================================================================

def histogram_mutual_information(x: np.ndarray, y: np.ndarray,
                                  n_bins: int = 20) -> float:
    """Standard histogram-based MI in bits (for comparison with KSG)."""
    counts_x, _ = np.histogram(x, bins=n_bins)
    counts_y, _ = np.histogram(y, bins=n_bins)
    counts_xy, _, _ = np.histogram2d(x, y, bins=n_bins)

    px = counts_x / counts_x.sum()
    py = counts_y / counts_y.sum()
    pxy = counts_xy / counts_xy.sum()

    hx = -np.sum(px[px > 0] * np.log2(px[px > 0]))
    hy = -np.sum(py[py > 0] * np.log2(py[py > 0]))
    hxy = -np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0]))

    return max(0.0, hx + hy - hxy)


# =============================================================================
# VALIDATION: GAUSSIAN MI (analytically known)
# =============================================================================

def validate_ksg_gaussian(N: int = 5000, rho: float = 0.7, k: int = 3,
                           n_trials: int = 10) -> dict:
    """
    Validate KSG estimator against analytical MI for bivariate Gaussian.

    For bivariate normal with correlation rho:
    I(X;Y) = -0.5 * log(1 - rho^2) nats = -0.5 * log2(1 - rho^2) bits

    Args:
        N: Number of samples per trial
        rho: Correlation coefficient
        k: KSG k parameter
        n_trials: Number of independent trials for error bars
    Returns:
        Dict with analytical, ksg_mean, ksg_std, hist_mean, hist_std
    """
    mi_analytical = -0.5 * np.log2(1 - rho ** 2)

    ksg_estimates = []
    hist_estimates = []

    for trial in range(n_trials):
        rng = np.random.RandomState(trial)
        # Generate correlated Gaussian
        cov = np.array([[1.0, rho], [rho, 1.0]])
        data = rng.multivariate_normal([0, 0], cov, size=N)
        x, y = data[:, 0], data[:, 1]

        ksg_estimates.append(ksg_mutual_information_bits(x, y, k))
        hist_estimates.append(histogram_mutual_information(x, y, n_bins=20))

    return {
        'analytical': mi_analytical,
        'ksg_mean': np.mean(ksg_estimates),
        'ksg_std': np.std(ksg_estimates),
        'hist_mean': np.mean(hist_estimates),
        'hist_std': np.std(hist_estimates),
        'ksg_values': np.array(ksg_estimates),
        'hist_values': np.array(hist_estimates),
    }


def validate_ksg_independent(N: int = 3000, k: int = 3,
                              n_trials: int = 10) -> dict:
    """
    Validate that KSG returns ~0 for independent signals.

    Returns:
        Dict with ksg_mean, ksg_std, hist_mean, hist_std (should all be ~0)
    """
    ksg_estimates = []
    hist_estimates = []

    for trial in range(n_trials):
        rng = np.random.RandomState(trial + 100)
        x = rng.randn(N)
        y = rng.randn(N)

        ksg_estimates.append(ksg_mutual_information_bits(x, y, k))
        hist_estimates.append(histogram_mutual_information(x, y, n_bins=20))

    return {
        'ksg_mean': np.mean(ksg_estimates),
        'ksg_std': np.std(ksg_estimates),
        'hist_mean': np.mean(hist_estimates),
        'hist_std': np.std(hist_estimates),
    }


# =============================================================================
# COMPARISON PLOT
# =============================================================================

def compare_mi_estimators(C_history: np.ndarray, k: int = 3,
                           n_bins_list: list = None) -> dict:
    """
    Compare KSG vs histogram MI across bin widths.

    Args:
        C_history: (n_steps, n_neurons) state array
        k: KSG k parameter
        n_bins_list: List of bin counts for histogram method
    Returns:
        Dict with ksg_matrix, hist_matrices, bin_counts
    """
    if n_bins_list is None:
        n_bins_list = [10, 15, 20, 30, 50]

    n_neurons = C_history.shape[1]

    # KSG (bin-free)
    print("  Computing KSG MI matrix...")
    ksg_mat = ksg_mutual_information_matrix(C_history, k)

    # Histogram at different bin widths
    hist_mats = {}
    for nb in n_bins_list:
        print(f"  Computing histogram MI (bins={nb})...")
        mat = np.zeros((n_neurons, n_neurons))
        for i in range(n_neurons):
            for j in range(i + 1, n_neurons):
                mi = histogram_mutual_information(
                    C_history[:, i], C_history[:, j], n_bins=nb)
                mat[i, j] = mi
                mat[j, i] = mi
        hist_mats[nb] = mat

    return {
        'ksg_matrix': ksg_mat,
        'hist_matrices': hist_mats,
        'n_bins_list': n_bins_list,
    }


def plot_ksg_comparison(comparison: dict, validation_gauss: dict,
                         validation_indep: dict,
                         save_path: str = None):
    """
    Publication-quality comparison: KSG vs Histogram MI.

    Panel A: Gaussian validation (KSG vs Hist vs analytical)
    Panel B: Independent signals validation
    Panel C: Model MI - KSG vs best Histogram
    Panel D: Histogram MI sensitivity to bin count
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # --- Panel A: Gaussian validation ---
    ax = axes[0, 0]
    vg = validation_gauss
    methods = ['Analytical', 'KSG (k=3)', 'Histogram (20 bins)']
    means = [vg['analytical'], vg['ksg_mean'], vg['hist_mean']]
    stds = [0, vg['ksg_std'], vg['hist_std']]
    colors = ['#2ca02c', '#1f77b4', '#ff7f0e']
    bars = ax.bar(methods, means, yerr=stds, color=colors, capsize=5, alpha=0.8)
    ax.set_ylabel('MI (bits)', fontsize=11)
    ax.set_title('(A) Gaussian Validation (rho=0.7)', fontsize=12, fontweight='bold')
    ax.axhline(y=vg['analytical'], color='green', linestyle='--', alpha=0.5,
               label=f'True MI = {vg["analytical"]:.4f} bits')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    # Annotate errors
    ksg_err = abs(vg['ksg_mean'] - vg['analytical'])
    hist_err = abs(vg['hist_mean'] - vg['analytical'])
    ax.text(1, vg['ksg_mean'] + vg['ksg_std'] + 0.02,
            f'err={ksg_err:.4f}', ha='center', fontsize=8)
    ax.text(2, vg['hist_mean'] + vg['hist_std'] + 0.02,
            f'err={hist_err:.4f}', ha='center', fontsize=8)

    # --- Panel B: Independent validation ---
    ax = axes[0, 1]
    vi = validation_indep
    methods_i = ['KSG (k=3)', 'Histogram (20 bins)']
    means_i = [vi['ksg_mean'], vi['hist_mean']]
    stds_i = [vi['ksg_std'], vi['hist_std']]
    colors_i = ['#1f77b4', '#ff7f0e']
    ax.bar(methods_i, means_i, yerr=stds_i, color=colors_i, capsize=5, alpha=0.8)
    ax.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='True MI = 0')
    ax.set_ylabel('MI (bits)', fontsize=11)
    ax.set_title('(B) Independent Signals (MI should be 0)', fontsize=12,
                 fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # --- Panel C: Model data comparison ---
    ax = axes[1, 0]
    ksg_mat = comparison['ksg_matrix']
    # Use 20-bin histogram as reference
    hist_mat = comparison['hist_matrices'].get(20, list(comparison['hist_matrices'].values())[0])
    n = ksg_mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    ksg_vals = ksg_mat[mask]
    hist_vals = hist_mat[mask]

    ax.scatter(hist_vals, ksg_vals, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    lim = max(np.max(ksg_vals), np.max(hist_vals)) * 1.1
    ax.plot([0, lim], [0, lim], 'r--', alpha=0.5, label='y = x')
    ax.set_xlabel('Histogram MI (20 bins) [bits]', fontsize=11)
    ax.set_ylabel('KSG MI (k=3) [bits]', fontsize=11)
    ax.set_title('(C) Model Data: KSG vs Histogram', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Panel D: Bin sensitivity ---
    ax = axes[1, 1]
    n_bins_list = comparison['n_bins_list']
    mean_mis = []
    for nb in n_bins_list:
        mat = comparison['hist_matrices'][nb]
        mean_mis.append(np.mean(mat[mask]))
    ksg_mean = np.mean(ksg_vals)

    ax.plot(n_bins_list, mean_mis, 'o-', color='#ff7f0e', linewidth=2,
            markersize=8, label='Histogram MI')
    ax.axhline(y=ksg_mean, color='#1f77b4', linewidth=2, linestyle='--',
               label=f'KSG MI = {ksg_mean:.4f}')
    ax.set_xlabel('Number of bins', fontsize=11)
    ax.set_ylabel('Mean pairwise MI (bits)', fontsize=11)
    ax.set_title('(D) Histogram MI vs Bin Count', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle('KSG vs Histogram Mutual Information Estimation',
                 fontsize=14, fontweight='bold', y=1.01)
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
    print("KSG MUTUAL INFORMATION ESTIMATOR")
    print("=" * 70)

    # --- Validation 1: Gaussian (known MI) ---
    print("\n[1] Gaussian Validation (rho=0.7, N=5000)")
    print("-" * 40)
    val_gauss = validate_ksg_gaussian(N=5000, rho=0.7, k=3, n_trials=10)
    print(f"  Analytical MI:  {val_gauss['analytical']:.4f} bits")
    print(f"  KSG MI:         {val_gauss['ksg_mean']:.4f} +/- {val_gauss['ksg_std']:.4f} bits")
    print(f"  Histogram MI:   {val_gauss['hist_mean']:.4f} +/- {val_gauss['hist_std']:.4f} bits")
    ksg_err = abs(val_gauss['ksg_mean'] - val_gauss['analytical'])
    hist_err = abs(val_gauss['hist_mean'] - val_gauss['analytical'])
    print(f"  KSG error:      {ksg_err:.4f} bits")
    print(f"  Histogram error: {hist_err:.4f} bits")

    # --- Validation 2: Independent (MI should be 0) ---
    print("\n[2] Independent Signals Validation (N=3000)")
    print("-" * 40)
    val_indep = validate_ksg_independent(N=3000, k=3, n_trials=10)
    print(f"  KSG MI:         {val_indep['ksg_mean']:.4f} +/- {val_indep['ksg_std']:.4f} bits")
    print(f"  Histogram MI:   {val_indep['hist_mean']:.4f} +/- {val_indep['hist_std']:.4f} bits")

    # --- Model data comparison ---
    print("\n[3] Model Data Comparison (n=5, seed=42, 3000 steps)")
    print("-" * 40)
    params = ModelParameters(n_neurons=5, seed=42, noise_strength=0.0)
    model = ResonanceModelV2(params)
    model.run_simulation(3000, method='rk4')
    h = model.get_history_arrays()
    C = h['C']

    comparison = compare_mi_estimators(C, k=3, n_bins_list=[10, 15, 20, 30, 50])

    # Print KSG matrix
    ksg_mat = comparison['ksg_matrix']
    n = ksg_mat.shape[0]
    mask = ~np.eye(n, dtype=bool)
    print(f"\n  KSG MI matrix (off-diagonal mean = {np.mean(ksg_mat[mask]):.4f} bits):")
    for i in range(n):
        row = "    " + " ".join(f"{ksg_mat[i, j]:.3f}" for j in range(n))
        print(row)

    # Print histogram matrix (20 bins)
    hist_mat = comparison['hist_matrices'][20]
    print(f"\n  Histogram MI (20 bins, off-diagonal mean = {np.mean(hist_mat[mask]):.4f} bits):")
    for i in range(n):
        row = "    " + " ".join(f"{hist_mat[i, j]:.3f}" for j in range(n))
        print(row)

    # --- Generate comparison figure ---
    print("\n[4] Generating comparison figure...")
    plot_ksg_comparison(
        comparison, val_gauss, val_indep,
        save_path=os.path.join(OUTPUT_DIR, 'V2_ksg_mi_comparison.png')
    )

    print("\n" + "=" * 70)
    print("[DONE] KSG estimator validation complete.")
    print("=" * 70)
