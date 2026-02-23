"""
Ensemble Analysis for the Time-Symmetric Resonance Model v2.

Multi-seed runs with error bars, box plots, and bootstrap confidence
intervals for publication-quality statistical rigor.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Optional
from dataclasses import dataclass

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints
from stability_analysis import lyapunov_benettin


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# ENSEMBLE RUN: Multi-Seed Simulation
# =============================================================================

@dataclass
class EnsembleResult:
    """Results from a single seed run."""
    seed: int
    mean_coherence: float
    std_coherence: float
    max_C_norm: float
    final_C_norm: float
    n_fixpoints: int
    lyapunov: float
    lyapunov_ci: tuple


def run_ensemble(base_params: ModelParameters,
                 n_seeds: int = 30,
                 n_simulation_steps: int = 500,
                 compute_lyapunov: bool = True,
                 lyapunov_steps: int = 10000) -> List[EnsembleResult]:
    """
    Run simulation across multiple random seeds.

    Args:
        base_params: Base model parameters (seed will be overridden)
        n_seeds: Number of different seeds to run
        n_simulation_steps: Steps per simulation
        compute_lyapunov: Whether to compute Lyapunov exponents
        lyapunov_steps: Steps for Benettin algorithm
    Returns:
        List of EnsembleResult
    """
    results = []
    seeds = list(range(1, n_seeds + 1))

    for i, seed in enumerate(seeds):
        params = ModelParameters(
            n_neurons=base_params.n_neurons,
            memory_window=base_params.memory_window,
            future_window=base_params.future_window,
            dt=base_params.dt,
            lambda_1=base_params.lambda_1,
            lambda_2=base_params.lambda_2,
            lambda_3=base_params.lambda_3,
            lambda_coupling=base_params.lambda_coupling,
            noise_strength=base_params.noise_strength,
            sigma_g=base_params.sigma_g,
            sigma_f=base_params.sigma_f,
            seed=seed,
        )

        model = ResonanceModelV2(params)
        model.run_simulation(n_simulation_steps, method='rk4')
        h = model.get_history_arrays()

        # Coherence statistics
        coh = h['coherence']
        mean_coh = float(np.mean(coh))
        std_coh = float(np.std(coh))

        # State norm
        C_norms = np.linalg.norm(h['C'], axis=1)
        max_norm = float(np.max(C_norms))
        final_norm = float(C_norms[-1])

        # Fixpoints
        model_fp = ResonanceModelV2(params)
        fps = find_fixpoints(model_fp, n_initial_guesses=30)
        n_fp = len(fps)

        # Lyapunov
        lyap = 0.0
        lyap_ci = (0.0, 0.0)
        if compute_lyapunov:
            model_lyap = ResonanceModelV2(ModelParameters(
                n_neurons=base_params.n_neurons,
                memory_window=base_params.memory_window,
                future_window=base_params.future_window,
                dt=base_params.dt,
                lambda_1=base_params.lambda_1,
                lambda_2=base_params.lambda_2,
                lambda_3=base_params.lambda_3,
                lambda_coupling=base_params.lambda_coupling,
                noise_strength=0.0,
                sigma_g=base_params.sigma_g,
                sigma_f=base_params.sigma_f,
                seed=seed,
            ))
            lr = lyapunov_benettin(model_lyap, n_steps=lyapunov_steps,
                                   settle_steps=1000, seed=seed)
            lyap = lr['lyapunov']
            lyap_ci = (lr['ci_low'], lr['ci_high'])

        results.append(EnsembleResult(
            seed=seed,
            mean_coherence=mean_coh,
            std_coherence=std_coh,
            max_C_norm=max_norm,
            final_C_norm=final_norm,
            n_fixpoints=n_fp,
            lyapunov=lyap,
            lyapunov_ci=lyap_ci,
        ))

        if (i + 1) % 5 == 0 or i == 0:
            print(f"  Seed {seed:3d}: A={mean_coh:.4f}+/-{std_coh:.4f}, "
                  f"FPs={n_fp}, lyap={lyap:.4f}")

    return results


# =============================================================================
# ENSEMBLE STATISTICS
# =============================================================================

def ensemble_statistics(results: List[EnsembleResult]) -> Dict:
    """Compute summary statistics from ensemble results."""
    coherences = np.array([r.mean_coherence for r in results])
    lyapunovs = np.array([r.lyapunov for r in results])
    n_fps = np.array([r.n_fixpoints for r in results])
    max_norms = np.array([r.max_C_norm for r in results])

    stats = {
        'coherence': {
            'mean': float(np.mean(coherences)),
            'std': float(np.std(coherences)),
            'median': float(np.median(coherences)),
            'min': float(np.min(coherences)),
            'max': float(np.max(coherences)),
        },
        'lyapunov': {
            'mean': float(np.mean(lyapunovs)),
            'std': float(np.std(lyapunovs)),
            'median': float(np.median(lyapunovs)),
            'min': float(np.min(lyapunovs)),
            'max': float(np.max(lyapunovs)),
        },
        'n_fixpoints': {
            'mean': float(np.mean(n_fps)),
            'std': float(np.std(n_fps)),
            'unique': list(np.unique(n_fps)),
            'counts': {int(k): int(v) for k, v in
                       zip(*np.unique(n_fps, return_counts=True))},
        },
        'max_norm': {
            'mean': float(np.mean(max_norms)),
            'std': float(np.std(max_norms)),
            'max': float(np.max(max_norms)),
        },
        'n_seeds': len(results),
    }
    return stats


# =============================================================================
# PARAMETER SWEEP WITH ENSEMBLE
# =============================================================================

def parameter_sweep_ensemble(base_params: ModelParameters,
                             param_name: str,
                             param_values: np.ndarray,
                             n_seeds: int = 10,
                             n_simulation_steps: int = 500) -> Dict:
    """
    Sweep a parameter with ensemble runs at each value.

    Returns:
        Dict with param_values, mean/std arrays for coherence, lyapunov, etc.
    """
    all_coherence_mean = []
    all_coherence_std = []
    all_lyapunov_mean = []
    all_lyapunov_std = []
    all_n_fp = []

    for val in param_values:
        params_dict = {
            'n_neurons': base_params.n_neurons,
            'memory_window': base_params.memory_window,
            'future_window': base_params.future_window,
            'dt': base_params.dt,
            'lambda_1': base_params.lambda_1,
            'lambda_2': base_params.lambda_2,
            'lambda_3': base_params.lambda_3,
            'lambda_coupling': base_params.lambda_coupling,
            'noise_strength': base_params.noise_strength,
            'sigma_g': base_params.sigma_g,
            'sigma_f': base_params.sigma_f,
            'seed': base_params.seed,
        }
        params_dict[param_name] = val
        p = ModelParameters(**params_dict)

        # Quick ensemble (no Lyapunov for speed)
        results = run_ensemble(p, n_seeds=n_seeds,
                               n_simulation_steps=n_simulation_steps,
                               compute_lyapunov=False)

        coherences = [r.mean_coherence for r in results]
        n_fps = [r.n_fixpoints for r in results]

        all_coherence_mean.append(np.mean(coherences))
        all_coherence_std.append(np.std(coherences))
        all_n_fp.append(np.mean(n_fps))

        print(f"  {param_name}={val:.3f}: A={np.mean(coherences):.4f}"
              f"+/-{np.std(coherences):.4f}, FPs={np.mean(n_fps):.1f}")

    return {
        'param_name': param_name,
        'param_values': param_values,
        'coherence_mean': np.array(all_coherence_mean),
        'coherence_std': np.array(all_coherence_std),
        'n_fixpoints_mean': np.array(all_n_fp),
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_ensemble_boxplots(results: List[EnsembleResult],
                           save_path: str = None):
    """Box plots for key observables across ensemble."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    coherences = [r.mean_coherence for r in results]
    lyapunovs = [r.lyapunov for r in results]
    n_fps = [r.n_fixpoints for r in results]

    # Coherence
    bp1 = axes[0].boxplot(coherences, patch_artist=True)
    bp1['boxes'][0].set_facecolor('#4C72B0')
    axes[0].set_title('Mean Coherence A(t)', fontsize=12)
    axes[0].set_ylabel('Coherence', fontsize=11)
    axes[0].tick_params(labelbottom=False)

    # Lyapunov
    bp2 = axes[1].boxplot(lyapunovs, patch_artist=True)
    bp2['boxes'][0].set_facecolor('#DD8452')
    axes[1].set_title('Lyapunov Exponent', fontsize=12)
    axes[1].set_ylabel('Lambda_max', fontsize=11)
    axes[1].tick_params(labelbottom=False)
    axes[1].axhline(0, color='k', linestyle='--', alpha=0.5)

    # Fixpoint count
    unique_fps, counts = np.unique(n_fps, return_counts=True)
    axes[2].bar(unique_fps, counts, color='#55A868', edgecolor='black')
    axes[2].set_title('Fixpoint Count Distribution', fontsize=12)
    axes[2].set_xlabel('Number of Fixpoints', fontsize=11)
    axes[2].set_ylabel('Count', fontsize=11)

    fig.suptitle(f'Ensemble Statistics (n={len(results)} seeds)', fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


def plot_parameter_sweep(sweep_result: Dict, save_path: str = None):
    """Plot parameter sweep with error bars."""
    fig, ax1 = plt.subplots(figsize=(10, 6))

    pv = sweep_result['param_values']
    cm = sweep_result['coherence_mean']
    cs = sweep_result['coherence_std']

    # Coherence with error band
    ax1.plot(pv, cm, 'b-o', linewidth=2, markersize=6, label='Mean Coherence')
    ax1.fill_between(pv, cm - cs, cm + cs, alpha=0.3, color='blue')
    ax1.set_xlabel(sweep_result['param_name'], fontsize=13)
    ax1.set_ylabel('Mean Coherence A(t)', fontsize=13, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')

    # Fixpoint count on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(pv, sweep_result['n_fixpoints_mean'], 'r-s',
             linewidth=2, markersize=6, label='Mean #FPs')
    ax2.set_ylabel('Mean Fixpoint Count', fontsize=13, color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    fig.suptitle('Parameter Sweep with Ensemble Error Bars', fontsize=14)
    fig.legend(loc='upper right', bbox_to_anchor=(0.95, 0.9))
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
    print("ENSEMBLE ANALYSIS")
    print("=" * 70)

    base_params = ModelParameters(n_neurons=5, noise_strength=0.0)

    # 1. Full ensemble with Lyapunov
    print("\n[1] Ensemble Run (20 seeds)")
    print("-" * 40)
    results = run_ensemble(base_params, n_seeds=20,
                           n_simulation_steps=500,
                           compute_lyapunov=True,
                           lyapunov_steps=10000)

    stats = ensemble_statistics(results)

    print(f"\n  Summary Statistics:")
    print(f"    Coherence: {stats['coherence']['mean']:.4f} "
          f"+/- {stats['coherence']['std']:.4f}")
    print(f"    Lyapunov:  {stats['lyapunov']['mean']:.4f} "
          f"+/- {stats['lyapunov']['std']:.4f}")
    print(f"    Fixpoints: {stats['n_fixpoints']['counts']}")
    print(f"    Max ||C||: {stats['max_norm']['mean']:.4f} "
          f"+/- {stats['max_norm']['std']:.4f}")

    plot_ensemble_boxplots(results,
                           save_path=os.path.join(OUTPUT_DIR, 'V2_ensemble_boxplots.png'))

    # 2. Parameter sweep with error bars
    print("\n[2] Parameter Sweep: lambda_1 (10 seeds per point)")
    print("-" * 40)
    sweep = parameter_sweep_ensemble(
        base_params,
        param_name='lambda_1',
        param_values=np.linspace(0.1, 2.0, 10),
        n_seeds=10,
        n_simulation_steps=300,
    )
    plot_parameter_sweep(sweep,
                         save_path=os.path.join(OUTPUT_DIR, 'V2_ensemble_sweep.png'))

    print("\n" + "=" * 70)
    print("[DONE] Ensemble analysis complete.")
    print("=" * 70)
