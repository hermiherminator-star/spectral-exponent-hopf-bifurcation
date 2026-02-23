"""
Parameter Sensitivity Analysis for the Time-Symmetric Resonance Model v2.

One-at-a-time (OAT) sensitivity, Morris method for screening,
and optional Sobol indices for interaction effects.
Generates tornado plots and sensitivity heatmaps.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Tuple, Callable
from dataclasses import dataclass

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# OBSERVABLE FUNCTIONS
# =============================================================================

def compute_observables(params: ModelParameters,
                        n_steps: int = 500) -> Dict[str, float]:
    """
    Run simulation and compute key observables.

    Returns:
        Dict with 'mean_coherence', 'std_coherence', 'max_norm',
        'n_fixpoints', 'mean_M_mag'
    """
    model = ResonanceModelV2(params)
    model.run_simulation(n_steps, method='rk4')
    h = model.get_history_arrays()

    coh = h['coherence']
    C_norms = np.linalg.norm(h['C'], axis=1)
    M_mag = h['M_mag']

    # Fixpoints
    model_fp = ResonanceModelV2(params)
    fps = find_fixpoints(model_fp, n_initial_guesses=30)

    return {
        'mean_coherence': float(np.mean(coh)),
        'std_coherence': float(np.std(coh)),
        'max_norm': float(np.max(C_norms)),
        'mean_M_mag': float(np.mean(M_mag)),
        'n_fixpoints': len(fps),
    }


# =============================================================================
# OAT SENSITIVITY ANALYSIS
# =============================================================================

# Parameters to analyze with their baseline values and ranges
PARAM_SPECS = {
    'lambda_1': {'baseline': 1.0, 'range': (0.1, 3.0), 'label': 'lambda_1 (memory)'},
    'lambda_2': {'baseline': 0.8, 'range': (0.1, 3.0), 'label': 'lambda_2 (intuition)'},
    'lambda_3': {'baseline': 0.1, 'range': (0.01, 1.0), 'label': 'lambda_3 (restoring)'},
    'lambda_coupling': {'baseline': 0.1, 'range': (0.0, 1.0), 'label': 'lambda_coupling'},
    'sigma_g': {'baseline': 1.0, 'range': (0.1, 5.0), 'label': 'sigma_g (memory kernel)'},
    'sigma_f': {'baseline': 1.0, 'range': (0.1, 5.0), 'label': 'sigma_f (intuition kernel)'},
    'n_neurons': {'baseline': 5, 'range': (3, 15), 'label': 'n_neurons'},
}


def make_params(overrides: Dict, seed: int = 42) -> ModelParameters:
    """Create ModelParameters with specific overrides."""
    defaults = {
        'n_neurons': 5,
        'lambda_1': 1.0,
        'lambda_2': 0.8,
        'lambda_3': 0.1,
        'lambda_coupling': 0.1,
        'sigma_g': 1.0,
        'sigma_f': 1.0,
        'noise_strength': 0.0,
        'seed': seed,
    }
    defaults.update(overrides)
    # n_neurons must be int
    defaults['n_neurons'] = int(defaults['n_neurons'])
    return ModelParameters(**defaults)


def oat_sensitivity(param_name: str,
                    perturbations: List[float] = None,
                    observable: str = 'mean_coherence',
                    n_steps: int = 500,
                    seed: int = 42) -> Dict:
    """
    One-at-a-time sensitivity: perturb one parameter, measure change.

    Args:
        param_name: Parameter to perturb
        perturbations: Relative perturbations (e.g., [-0.5, -0.2, 0, 0.2, 0.5])
        observable: Which observable to track
        n_steps: Simulation steps
        seed: Random seed
    Returns:
        Dict with param_values, observable_values, sensitivity_index
    """
    if perturbations is None:
        perturbations = [-0.5, -0.2, -0.1, 0, 0.1, 0.2, 0.5]

    spec = PARAM_SPECS[param_name]
    baseline = spec['baseline']

    param_values = []
    obs_values = []

    for delta in perturbations:
        val = baseline * (1 + delta)
        # Clamp to valid range
        val = max(spec['range'][0], min(spec['range'][1], val))
        if param_name == 'n_neurons':
            val = int(round(val))

        params = make_params({param_name: val}, seed=seed)
        obs = compute_observables(params, n_steps=n_steps)
        param_values.append(val)
        obs_values.append(obs[observable])

    param_values = np.array(param_values)
    obs_values = np.array(obs_values)

    # Sensitivity index: (dY/Y_baseline) / (dX/X_baseline)
    baseline_obs = obs_values[perturbations.index(0)] if 0 in perturbations else np.mean(obs_values)
    if abs(baseline_obs) > 1e-10:
        max_change = np.max(np.abs(obs_values - baseline_obs)) / abs(baseline_obs)
    else:
        max_change = 0.0

    return {
        'param_name': param_name,
        'param_values': param_values,
        'obs_values': obs_values,
        'baseline_value': baseline,
        'baseline_obs': baseline_obs,
        'max_relative_change': max_change,
    }


def full_oat_sensitivity(observable: str = 'mean_coherence',
                         n_steps: int = 500) -> Dict[str, Dict]:
    """Run OAT sensitivity for all parameters."""
    results = {}
    for param_name in PARAM_SPECS:
        print(f"  Analyzing {param_name}...")
        results[param_name] = oat_sensitivity(
            param_name, observable=observable, n_steps=n_steps)
    return results


# =============================================================================
# MORRIS METHOD (Elementary Effects)
# =============================================================================

def morris_screening(n_trajectories: int = 20,
                     n_levels: int = 4,
                     observable: str = 'mean_coherence',
                     n_steps: int = 300,
                     seed: int = 42) -> Dict:
    """
    Morris method for global sensitivity screening.
    Estimates mean (mu*) and standard deviation (sigma) of elementary effects.

    mu* large: parameter is important
    sigma large: parameter has interactions or nonlinear effects

    Args:
        n_trajectories: Number of Morris trajectories
        n_levels: Number of levels in parameter grid
        observable: Observable to analyze
        n_steps: Simulation steps per evaluation
        seed: Random seed
    Returns:
        Dict with mu_star, sigma for each parameter
    """
    rng = np.random.RandomState(seed)

    # Continuous parameters only (exclude n_neurons for Morris)
    param_names = ['lambda_1', 'lambda_2', 'lambda_3',
                   'lambda_coupling', 'sigma_g', 'sigma_f']
    k = len(param_names)
    delta = 1.0 / (n_levels - 1)

    elementary_effects = {p: [] for p in param_names}

    for traj in range(n_trajectories):
        # Random starting point in [0,1]^k, snapped to grid
        x0 = rng.randint(0, n_levels, size=k) / (n_levels - 1)

        # Random permutation of parameters
        perm = rng.permutation(k)

        x_current = x0.copy()
        # Map to physical parameters and compute observable
        phys = _unit_to_physical(x_current, param_names)
        obs_current = compute_observables(
            make_params(phys, seed=seed + traj), n_steps=n_steps
        )[observable]

        for idx in perm:
            x_next = x_current.copy()
            # Step up or down by delta
            if x_current[idx] + delta <= 1.0:
                x_next[idx] = x_current[idx] + delta
            else:
                x_next[idx] = x_current[idx] - delta

            phys_next = _unit_to_physical(x_next, param_names)
            obs_next = compute_observables(
                make_params(phys_next, seed=seed + traj), n_steps=n_steps
            )[observable]

            ee = (obs_next - obs_current) / delta
            elementary_effects[param_names[idx]].append(ee)

            x_current = x_next
            obs_current = obs_next

    # Compute mu* and sigma
    results = {}
    for p in param_names:
        ees = np.array(elementary_effects[p])
        results[p] = {
            'mu_star': float(np.mean(np.abs(ees))),
            'sigma': float(np.std(ees)),
            'mu': float(np.mean(ees)),
            'n_effects': len(ees),
        }

    return results


def _unit_to_physical(x_unit: np.ndarray,
                      param_names: List[str]) -> Dict:
    """Map unit hypercube [0,1]^k to physical parameter space."""
    phys = {}
    for i, p in enumerate(param_names):
        lo, hi = PARAM_SPECS[p]['range']
        phys[p] = lo + x_unit[i] * (hi - lo)
    return phys


# =============================================================================
# PLOTTING
# =============================================================================

def plot_tornado(oat_results: Dict[str, Dict],
                 observable_name: str = 'mean_coherence',
                 save_path: str = None):
    """Tornado plot showing relative sensitivity of each parameter."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort by sensitivity
    params = sorted(oat_results.keys(),
                    key=lambda p: oat_results[p]['max_relative_change'])
    sensitivities = [oat_results[p]['max_relative_change'] for p in params]
    labels = [PARAM_SPECS[p]['label'] for p in params]

    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(params)))

    bars = ax.barh(range(len(params)), sensitivities, color=colors,
                   edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel('Max Relative Change in Observable', fontsize=12)
    ax.set_title(f'Parameter Sensitivity: {observable_name}', fontsize=14)
    ax.grid(axis='x', alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, sensitivities):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=10)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


def plot_morris(morris_results: Dict, save_path: str = None):
    """Morris mu*-sigma plot."""
    fig, ax = plt.subplots(figsize=(8, 8))

    for p, data in morris_results.items():
        ax.scatter(data['mu_star'], data['sigma'], s=100, zorder=5)
        ax.annotate(PARAM_SPECS[p]['label'], (data['mu_star'], data['sigma']),
                    fontsize=10, xytext=(5, 5), textcoords='offset points')

    # Reference line: sigma = mu* (nonlinear/interaction boundary)
    max_val = max(max(d['mu_star'] for d in morris_results.values()),
                  max(d['sigma'] for d in morris_results.values()))
    ax.plot([0, max_val * 1.1], [0, max_val * 1.1], 'k--', alpha=0.3,
            label='sigma = mu* (interaction line)')

    ax.set_xlabel('mu* (mean absolute elementary effect)', fontsize=12)
    ax.set_ylabel('sigma (std of elementary effects)', fontsize=12)
    ax.set_title('Morris Screening: Parameter Importance & Interactions', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


def plot_oat_curves(oat_results: Dict[str, Dict], save_path: str = None):
    """Plot observable vs parameter for each OAT analysis."""
    n_params = len(oat_results)
    n_cols = 3
    n_rows = (n_params + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.atleast_2d(axes).flatten()

    for i, (param_name, data) in enumerate(sorted(oat_results.items())):
        ax = axes[i]
        ax.plot(data['param_values'], data['obs_values'], 'bo-',
                linewidth=2, markersize=6)
        ax.axhline(data['baseline_obs'], color='r', linestyle='--', alpha=0.5,
                    label='baseline')
        ax.axvline(data['baseline_value'], color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel(PARAM_SPECS[param_name]['label'], fontsize=10)
        ax.set_ylabel('Observable', fontsize=10)
        ax.set_title(f'Sensitivity to {param_name}', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('One-at-a-Time Sensitivity Analysis', fontsize=14)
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
    print("SENSITIVITY ANALYSIS")
    print("=" * 70)

    # 1. OAT Sensitivity
    print("\n[1] OAT Sensitivity Analysis")
    print("-" * 40)
    oat_results = full_oat_sensitivity(observable='mean_coherence', n_steps=300)

    print("\n  Sensitivity Ranking (max relative change):")
    ranked = sorted(oat_results.items(),
                    key=lambda x: x[1]['max_relative_change'], reverse=True)
    for param, data in ranked:
        print(f"    {PARAM_SPECS[param]['label']:30s}: "
              f"{data['max_relative_change']:.4f}")

    plot_tornado(oat_results,
                 save_path=os.path.join(OUTPUT_DIR, 'V2_sensitivity_tornado.png'))
    plot_oat_curves(oat_results,
                    save_path=os.path.join(OUTPUT_DIR, 'V2_sensitivity_curves.png'))

    # 2. Morris Screening
    print("\n[2] Morris Screening (20 trajectories)")
    print("-" * 40)
    morris = morris_screening(n_trajectories=20, n_levels=4, n_steps=300)

    print("\n  Morris Results (mu* = importance, sigma = interaction):")
    for p, data in sorted(morris.items(), key=lambda x: x[1]['mu_star'], reverse=True):
        print(f"    {PARAM_SPECS[p]['label']:30s}: "
              f"mu*={data['mu_star']:.6f}, sigma={data['sigma']:.6f}")

    plot_morris(morris,
                save_path=os.path.join(OUTPUT_DIR, 'V2_morris_screening.png'))

    print("\n" + "=" * 70)
    print("[DONE] Sensitivity analysis complete.")
    print("=" * 70)
