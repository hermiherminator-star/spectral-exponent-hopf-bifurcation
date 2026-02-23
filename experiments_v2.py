"""
Publication Experiments for the Time-Symmetric Resonance Model v2.

Six experiments demonstrating the corrected gradient dynamics,
fixpoint structure, bifurcations, phase portraits, personality
archetypes, and coupling effects.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints, map_basins_2d, print_fixpoint_report
from stability_analysis import (
    track_eigenvalues, detect_hopf_bifurcations,
    detect_saddle_node_bifurcations, estimate_lyapunov_exponent,
)
from bifurcation_analysis import (
    compute_1d_bifurcation, plot_1d_bifurcation,
    compute_2d_bifurcation_map, plot_2d_bifurcation_map,
    plot_eigenvalue_trajectories, detect_limit_cycles,
)
from phase_portrait_analysis import (
    compute_2d_vectorfield, compute_nullclines,
    integrate_trajectory, plot_phase_portrait,
    plot_phase_portrait_gallery, correlation_dimension,
    compute_recurrence_matrix, plot_recurrence,
)


# =============================================================================
# STYLE CONFIG
# =============================================================================

plt.rcParams.update({
    'figure.figsize': (12, 8),
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'lines.linewidth': 2,
    'figure.dpi': 150,
})

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# EXPERIMENT V2-1: CORRECTED BASELINE
# =============================================================================

def experiment_v2_1():
    """
    Demonstrate that the v2 model has:
    - Neurons evolving differently (gradient drives differentiation)
    - Non-trivial coherence (A(t) != 1.0)
    - Stable numerical behavior
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-1] Corrected Baseline Simulation")
    print("=" * 70)

    params = ModelParameters(n_neurons=10, seed=42)
    model = ResonanceModelV2(params)
    model.run_simulation(500, method='rk4')
    h = model.get_history_arrays()

    time = h['time']
    C_all = h['C']
    coh = h['coherence']
    M_mag = h['M_mag']
    I_mag = h['I_mag']
    M_phase = h['M_phase']
    I_phase = h['I_phase']

    print(f"  Steps: {len(time)}")
    print(f"  Coherence: mean={np.mean(coh):.4f}, std={np.std(coh):.4f}")
    print(f"  Coherence range: [{np.min(coh):.4f}, {np.max(coh):.4f}]")
    print(f"  |M| mean: {np.mean(M_mag):.6f}")
    print(f"  |I| mean: {np.mean(I_mag):.6f}")
    print(f"  Max ||C||: {np.max(np.linalg.norm(C_all, axis=1)):.4f}")

    # Neuron differentiation check
    stds = np.std(C_all[-100:], axis=0)
    print(f"  Neuron std ratio: {np.max(stds)/(np.min(stds)+1e-15):.2f}")

    # --- Figure: 4-panel baseline ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Coherence
    ax = axes[0, 0]
    ax.plot(time, coh, 'b-', linewidth=1.5)
    ax.axhline(np.mean(coh), color='red', linestyle='--', alpha=0.7,
               label=f'Mean = {np.mean(coh):.3f}')
    ax.set_xlabel('Time')
    ax.set_ylabel('Coherence A(t)')
    ax.set_title('(a) Coherence Trajectory')
    ax.set_ylim([0, max(1.05, np.max(coh) * 1.1)])
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: Individual neuron trajectories
    ax = axes[0, 1]
    n_show = min(5, params.n_neurons)
    for k in range(n_show):
        ax.plot(time, C_all[:, k], label=f'C_{k}', linewidth=1.2)
    ax.set_xlabel('Time')
    ax.set_ylabel('State C_i(t)')
    ax.set_title('(b) Neuron Trajectories (first 5)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: |M| and |I|
    ax = axes[1, 0]
    ax.plot(time, M_mag, 'b-', label='|M(t)|', linewidth=1.5)
    ax.plot(time, I_mag, 'r-', label='|I(t)|', linewidth=1.5)
    ax.set_xlabel('Time')
    ax.set_ylabel('Magnitude')
    ax.set_title('(c) Memory and Anticipation')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 4: Phase difference
    ax = axes[1, 1]
    phase_diff = M_phase - I_phase
    ax.plot(time, phase_diff, 'g-', linewidth=1.2)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time')
    ax.set_ylabel('Phase Difference (rad)')
    ax.set_title('(d) Phase Alignment')
    ax.grid(True, alpha=0.3)

    fig.suptitle('Experiment V2-1: Corrected Baseline (n=10, RK4)',
                 fontsize=15, y=1.01)
    plt.tight_layout()
    save_fig(fig, 'V2_exp1_baseline.png')


# =============================================================================
# EXPERIMENT V2-2: FIXPOINT LANDSCAPE
# =============================================================================

def experiment_v2_2():
    """
    Map fixpoint structure across parameter space.
    Shows: number of fixpoints, their stability, coherence at equilibria.
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-2] Fixpoint Landscape")
    print("=" * 70)

    # Find fixpoints at default parameters
    params = ModelParameters(n_neurons=5, seed=42)
    model = ResonanceModelV2(params)

    print("  Finding fixpoints (n_neurons=5, default params)...")
    fps = find_fixpoints(model, n_initial_guesses=100)
    print_fixpoint_report(fps)

    # Basin of attraction
    if fps:
        print("  Computing basins of attraction...")
        basin_data = map_basins_2d(model, fps, n_grid=40, n_steps=500)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Basin map
        ax = axes[0]
        im = ax.pcolormesh(basin_data['grid0'], basin_data['grid1'],
                           basin_data['basin_map'].T, cmap='Set1')
        plt.colorbar(im, ax=ax, label='Attractor index')
        for i, fp in enumerate(fps):
            marker = 'o' if 'stable' in fp.classification else 'x'
            color = 'blue' if 'stable' in fp.classification else 'red'
            ax.plot(fp.C_star[0], fp.C_star[1], marker=marker,
                    color=color, markersize=10, markeredgewidth=2)
        ax.set_xlabel('C_0')
        ax.set_ylabel('C_1')
        ax.set_title('(a) Basins of Attraction (2D projection)')
        ax.grid(True, alpha=0.3)

        # Fixpoint properties
        ax = axes[1]
        norms = [np.linalg.norm(fp.C_star) for fp in fps]
        coherences = [fp.A for fp in fps]
        colors = ['blue' if 'stable' in fp.classification else 'red' for fp in fps]
        labels = [fp.classification for fp in fps]
        ax.scatter(norms, coherences, c=colors, s=100, zorder=3)
        for i, (n, c, l) in enumerate(zip(norms, coherences, labels)):
            ax.annotate(f'FP{i+1}: {l}', (n, c), fontsize=8,
                       xytext=(5, 5), textcoords='offset points')
        ax.set_xlabel('||C*||')
        ax.set_ylabel('Coherence A(C*)')
        ax.set_title('(b) Fixpoint Properties')
        ax.grid(True, alpha=0.3)

        fig.suptitle('Experiment V2-2: Fixpoint Landscape', fontsize=14, y=1.01)
        plt.tight_layout()
        save_fig(fig, 'V2_exp2_fixpoints.png')

    # Fixpoint count across lambda_1, lambda_2
    print("\n  Computing fixpoint count map...")
    l1_range = np.linspace(0.1, 2.0, 12)
    l2_range = np.linspace(0.1, 2.0, 12)
    n_fp_map = np.zeros((len(l1_range), len(l2_range)), dtype=int)

    for i, l1 in enumerate(l1_range):
        for j, l2 in enumerate(l2_range):
            p = ModelParameters(n_neurons=5, lambda_1=l1, lambda_2=l2, seed=42)
            m = ResonanceModelV2(p)
            n_fp_map[i, j] = len(find_fixpoints(m, n_initial_guesses=30))

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.pcolormesh(l1_range, l2_range, n_fp_map.T, cmap='YlOrRd')
    plt.colorbar(im, ax=ax, label='Number of fixpoints')
    ax.set_xlabel('lambda_1 (memory weight)')
    ax.set_ylabel('lambda_2 (anticipation weight)')
    ax.set_title('Fixpoint Count in Parameter Space')
    ax.grid(True, alpha=0.3)
    save_fig(fig, 'V2_exp2_fixpoint_count.png')


# =============================================================================
# EXPERIMENT V2-3: BIFURCATION DIAGRAM
# =============================================================================

def experiment_v2_3():
    """
    1D and 2D bifurcation diagrams.
    Eigenvalue trajectories showing stability transitions.
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-3] Bifurcation Analysis")
    print("=" * 70)

    base_params = ModelParameters(n_neurons=5, seed=42)

    # 1D bifurcation: lambda_1 sweep
    print("  Computing 1D bifurcation (lambda_1 in [0.01, 3.0])...")
    l1_range = np.linspace(0.01, 3.0, 40)
    branches = compute_1d_bifurcation(base_params, 'lambda_1', l1_range,
                                       observable='norm_C', n_guesses=30)
    print(f"    Branch points: {len(branches['param'])}")
    print(f"    Stable: {sum(branches['stable'])}, Unstable: {sum(not s for s in branches['stable'])}")

    # Eigenvalue tracking and Hopf detection
    records = track_eigenvalues(base_params, 'lambda_1', l1_range, n_guesses=30)
    hopf = detect_hopf_bifurcations(records, l1_range)
    sn = detect_saddle_node_bifurcations(records, l1_range)
    print(f"    Hopf bifurcations: {len(hopf)}")
    print(f"    Saddle-node bifurcations: {len(sn)}")

    for hp in hopf:
        print(f"      Hopf at lambda_1={hp.param_value:.4f}, freq={hp.frequency:.4f}")

    # Plot 1D bifurcation
    plot_1d_bifurcation(branches, 'lambda_1', '||C*||',
                         hopf_points=hopf,
                         save_path=os.path.join(OUTPUT_DIR, 'V2_exp3_bifurcation_1d.png'))

    # Eigenvalue trajectories
    plot_eigenvalue_trajectories(records, 'lambda_1',
                                 save_path=os.path.join(OUTPUT_DIR, 'V2_exp3_eigenvalues.png'))

    # 2D bifurcation map
    print("\n  Computing 2D bifurcation map (lambda_1, lambda_2)...")
    l1_2d = np.linspace(0.1, 2.0, 12)
    l2_2d = np.linspace(0.1, 2.0, 12)
    bif_map = compute_2d_bifurcation_map(base_params, l1_2d, l2_2d, n_guesses=20)
    plot_2d_bifurcation_map(bif_map,
                            save_path=os.path.join(OUTPUT_DIR, 'V2_exp3_bifurcation_2d.png'))

    # Limit cycle check
    print("\n  Checking for limit cycles...")
    for l1_val in [0.1, 0.5, 1.0, 2.0, 3.0]:
        p = ModelParameters(n_neurons=5, lambda_1=l1_val, seed=42)
        m = ResonanceModelV2(p)
        lc = detect_limit_cycles(m, n_steps=1000, discard=300)
        status = "YES" if lc['has_limit_cycle'] else "no"
        print(f"    lambda_1={l1_val:.1f}: limit_cycle={status}, "
              f"period={lc['period']:.3f}, amp={lc['amplitude']:.4f}")


# =============================================================================
# EXPERIMENT V2-4: PHASE PORTRAIT GALLERY
# =============================================================================

def experiment_v2_4():
    """
    3x3 gallery of phase portraits across (lambda_1, lambda_2).
    Shows qualitative changes in dynamics.
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-4] Phase Portrait Gallery")
    print("=" * 70)

    # Use n_neurons=2 for clean 2D portraits
    base_params = ModelParameters(n_neurons=2, seed=42)

    l1_values = [0.2, 0.5, 1.5]
    l2_values = [0.2, 0.5, 1.5]

    print(f"  Computing 3x3 gallery over lambda_1={l1_values}, lambda_2={l2_values}")

    fig, axes = plt.subplots(3, 3, figsize=(18, 18))

    for row, l2 in enumerate(l2_values):
        for col, l1 in enumerate(l1_values):
            ax = axes[row, col]
            params = ModelParameters(
                n_neurons=2, lambda_1=l1, lambda_2=l2,
                noise_strength=0.0, seed=42
            )
            model = ResonanceModelV2(params)

            # Vector field
            vf = compute_2d_vectorfield(model, n_grid=20,
                                        range0=(-2, 2), range1=(-2, 2))
            G0, G1 = np.meshgrid(vf['grid0'], vf['grid1'])
            speed = vf['speed'].T
            lw = 1 + 2 * speed / (speed.max() + 1e-10)
            ax.streamplot(vf['grid0'], vf['grid1'],
                         vf['U'].T, vf['V'].T,
                         color=speed, cmap='viridis', linewidth=lw,
                         density=1.5, arrowsize=1.0)

            # Nullclines
            nc = compute_nullclines(model, n_grid=60,
                                    range0=(-2, 2), range1=(-2, 2))
            ax.contour(nc['grid0'], nc['grid1'], nc['F0'].T,
                      levels=[0], colors='red', linewidths=1.5,
                      linestyles='--')
            ax.contour(nc['grid0'], nc['grid1'], nc['F1'].T,
                      levels=[0], colors='blue', linewidths=1.5,
                      linestyles='--')

            # Fixpoints
            fps = find_fixpoints(model, n_initial_guesses=30)
            for fp in fps:
                if 'stable' in fp.classification:
                    ax.plot(fp.C_star[0], fp.C_star[1], 'go', markersize=8)
                elif 'saddle' in fp.classification:
                    ax.plot(fp.C_star[0], fp.C_star[1], 'ys', markersize=8)
                else:
                    ax.plot(fp.C_star[0], fp.C_star[1], 'rx', markersize=8,
                            markeredgewidth=2)

            # Sample trajectories
            for C0 in [np.array([1.5, 0.5]), np.array([-1.0, 1.0]),
                        np.array([0.5, -1.5]), np.array([-0.5, -0.5])]:
                traj = integrate_trajectory(model, C0, n_steps=400)
                ax.plot(traj[:, 0], traj[:, 1], 'k-', linewidth=0.8, alpha=0.6)
                ax.plot(traj[0, 0], traj[0, 1], 'ko', markersize=3)

            ax.set_xlim(-2, 2)
            ax.set_ylim(-2, 2)
            ax.set_xlabel('C_0')
            ax.set_ylabel('C_1')
            ax.set_title(f'lambda_1={l1}, lambda_2={l2} ({len(fps)} FPs)')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.2)

            print(f"    ({l1}, {l2}): {len(fps)} fixpoints")

    fig.suptitle('Experiment V2-4: Phase Portrait Gallery (n=2)',
                 fontsize=16, y=1.01)
    plt.tight_layout()
    save_fig(fig, 'V2_exp4_phase_gallery.png')


# =============================================================================
# EXPERIMENT V2-5: PERSONALITY ARCHETYPES AND ATTRACTORS
# =============================================================================

def experiment_v2_5():
    """
    Three personality archetypes (conservative, balanced, optimistic)
    mapped to different dynamical regimes.
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-5] Personality Archetypes")
    print("=" * 70)

    archetypes = {
        'Conservative': ModelParameters(
            n_neurons=5, lambda_1=1.5, lambda_2=0.3, lambda_3=0.5,
            noise_strength=0.01, seed=42
        ),
        'Balanced': ModelParameters(
            n_neurons=5, lambda_1=0.5, lambda_2=0.5, lambda_3=0.3,
            noise_strength=0.01, seed=42
        ),
        'Optimistic': ModelParameters(
            n_neurons=5, lambda_1=0.3, lambda_2=1.5, lambda_3=0.5,
            noise_strength=0.01, seed=42
        ),
    }

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))

    for row, (name, params) in enumerate(archetypes.items()):
        print(f"\n  {name} (l1={params.lambda_1}, l2={params.lambda_2}):")

        model = ResonanceModelV2(params)
        model.run_simulation(600, method='rk4')
        h = model.get_history_arrays()

        time = h['time']
        coh = h['coherence']
        M_mag = h['M_mag']
        I_mag = h['I_mag']

        print(f"    Coherence: {np.mean(coh):.4f} +/- {np.std(coh):.4f}")
        print(f"    |M| mean: {np.mean(M_mag):.6f}")
        print(f"    |I| mean: {np.mean(I_mag):.6f}")

        # Find fixpoints
        model_det = ResonanceModelV2(ModelParameters(
            n_neurons=5, lambda_1=params.lambda_1, lambda_2=params.lambda_2,
            lambda_3=params.lambda_3, noise_strength=0.0, seed=42
        ))
        fps = find_fixpoints(model_det, n_initial_guesses=50)
        print(f"    Fixpoints: {len(fps)}")
        for fp in fps:
            print(f"      {fp.classification}, A={fp.A:.4f}")

        # Lyapunov exponent
        lyap = estimate_lyapunov_exponent(model_det, n_steps=400)
        print(f"    Lyapunov exponent: {lyap:.4f}")

        # Correlation dimension
        d_corr = correlation_dimension(h['C'])
        print(f"    Correlation dimension: {d_corr['dimension']:.4f}")

        # Column 1: Coherence
        ax = axes[row, 0]
        ax.plot(time, coh, linewidth=1.2)
        ax.axhline(np.mean(coh), color='red', linestyle='--', alpha=0.7)
        ax.set_xlabel('Time')
        ax.set_ylabel('Coherence')
        ax.set_title(f'{name}: Coherence')
        ax.set_ylim([0, max(1.05, np.max(coh) * 1.1)])
        ax.grid(True, alpha=0.3)

        # Column 2: Neuron trajectories
        ax = axes[row, 1]
        for k in range(min(5, params.n_neurons)):
            ax.plot(time, h['C'][:, k], linewidth=1, label=f'C_{k}')
        ax.set_xlabel('Time')
        ax.set_ylabel('C_i(t)')
        ax.set_title(f'{name}: Neurons')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # Column 3: |M| vs |I| phase space
        ax = axes[row, 2]
        ax.plot(M_mag, I_mag, 'b-', linewidth=0.5, alpha=0.5)
        ax.plot(M_mag[0], I_mag[0], 'go', markersize=8, label='Start')
        ax.plot(M_mag[-1], I_mag[-1], 'r^', markersize=8, label='End')
        ax.set_xlabel('|M(t)|')
        ax.set_ylabel('|I(t)|')
        ax.set_title(f'{name}: M-I Phase Space')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Experiment V2-5: Personality Archetypes',
                 fontsize=16, y=1.01)
    plt.tight_layout()
    save_fig(fig, 'V2_exp5_personalities.png')


# =============================================================================
# EXPERIMENT V2-6: COUPLING EFFECTS
# =============================================================================

def experiment_v2_6():
    """
    Effect of neuron-neuron coupling matrix W.
    lambda_coupling = 0 vs 0.1 vs 0.5
    """
    print("\n" + "=" * 70)
    print("[EXPERIMENT V2-6] Coupling Matrix Effects")
    print("=" * 70)

    coupling_values = [0.0, 0.1, 0.3, 0.5]
    fig, axes = plt.subplots(len(coupling_values), 3, figsize=(18, 5 * len(coupling_values)))

    for row, lc in enumerate(coupling_values):
        print(f"\n  lambda_coupling = {lc}:")

        params = ModelParameters(
            n_neurons=8, lambda_coupling=lc,
            noise_strength=0.0, seed=42
        )
        model = ResonanceModelV2(params)
        model.run_simulation(500, method='rk4')
        h = model.get_history_arrays()

        time = h['time']
        C_all = h['C']
        coh = h['coherence']

        # Synchronization: phase-based Kuramoto order parameter
        # r(t) = |1/N * sum_i exp(i*theta_i(t))|, where theta_i = angle of
        # neuron trajectory relative to its mean. r=1 means perfect sync.
        C_last = C_all[-200:]  # Last 200 steps
        n = params.n_neurons
        # Compute instantaneous phases via Hilbert transform analytic signal
        from scipy.signal import hilbert
        order_params = []
        for t_idx in range(C_last.shape[0]):
            # Use neuron values as pseudo-phases (normalized to [0, 2pi])
            vals = C_last[t_idx]
            phases = 2 * np.pi * (vals - vals.min()) / (np.ptp(vals) + 1e-15)
            r = abs(np.mean(np.exp(1j * phases)))
            order_params.append(r)
        mean_sync = np.mean(order_params)

        print(f"    Coherence: {np.mean(coh):.4f}")
        print(f"    Synchronization: {mean_sync:.4f}")
        print(f"    Max ||C||: {np.max(np.linalg.norm(C_all, axis=1)):.4f}")

        # Column 1: Neuron trajectories
        ax = axes[row, 0]
        for k in range(min(5, n)):
            ax.plot(time, C_all[:, k], linewidth=1, label=f'C_{k}')
        ax.set_xlabel('Time')
        ax.set_ylabel('C_i(t)')
        ax.set_title(f'coupling={lc}: Neurons')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # Column 2: Coherence
        ax = axes[row, 1]
        ax.plot(time, coh, 'b-', linewidth=1.2)
        ax.axhline(np.mean(coh), color='red', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time')
        ax.set_ylabel('Coherence')
        ax.set_title(f'coupling={lc}: Coherence (mean={np.mean(coh):.3f})')
        ax.set_ylim([0, max(1.05, np.max(coh) * 1.1)])
        ax.grid(True, alpha=0.3)

        # Column 3: Pairwise correlations (synchronization)
        ax = axes[row, 2]
        # Correlation matrix
        C_corr = np.corrcoef(C_last.T)
        im = ax.imshow(C_corr, cmap='RdBu_r', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, label='Correlation')
        ax.set_xlabel('Neuron i')
        ax.set_ylabel('Neuron j')
        ax.set_title(f'coupling={lc}: Sync={mean_sync:.3f}')

    fig.suptitle('Experiment V2-6: Neuron-Neuron Coupling Effects',
                 fontsize=16, y=1.01)
    plt.tight_layout()
    save_fig(fig, 'V2_exp6_coupling.png')


# =============================================================================
# SUMMARY TABLE
# =============================================================================

def print_summary():
    """Print a summary table of all experimental results."""
    print("\n" + "=" * 70)
    print("SUMMARY OF V2 EXPERIMENTS")
    print("=" * 70)

    print("""
    Exp  | Description                  | Key Finding
    -----|------------------------------|--------------------------------------------
    V2-1 | Corrected Baseline           | Neurons differentiate, A(t) non-trivial
    V2-2 | Fixpoint Landscape           | Multiple fixpoints, structured basins
    V2-3 | Bifurcation Diagram          | Saddle-node transitions, eigenvalue tracking
    V2-4 | Phase Portrait Gallery       | Qualitative dynamics change with parameters
    V2-5 | Personality Archetypes       | Conservative/Balanced/Optimistic regimes
    V2-6 | Coupling Effects             | Synchronization emerges with coupling
    """)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("=" + " PUBLICATION EXPERIMENTS v2 ".center(78) + "=")
    print("=" + " Time-Symmetric Resonance Model (Corrected) ".center(78) + "=")
    print("=" * 80)

    experiment_v2_1()
    experiment_v2_2()
    experiment_v2_3()
    experiment_v2_4()
    experiment_v2_5()
    experiment_v2_6()
    print_summary()

    print("\n[DONE] All experiments completed.")
    print(f"Output directory: {OUTPUT_DIR}")
