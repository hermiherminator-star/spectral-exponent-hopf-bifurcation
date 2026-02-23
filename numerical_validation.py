"""
Numerical Validation for the Time-Symmetric Resonance Model v2.

Convergence studies, stiffness analysis, and solver comparison
to ensure numerical results are not artifacts.

Author: Hermann Bauer
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, List, Tuple
from scipy.integrate import solve_ivp

from model_v2 import ResonanceModelV2, ModelParameters
from fixpoint_analysis import find_fixpoints, compute_jacobian


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def save_fig(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {name}")


# =============================================================================
# CONVERGENCE STUDY: dt -> 0
# =============================================================================

def convergence_study(base_params: ModelParameters,
                      dt_values: List[float] = None,
                      T_final: float = 2.0) -> Dict:
    """
    Compare Euler and RK4 against high-accuracy scipy reference solution.

    Args:
        base_params: Model parameters (dt will be overridden)
        dt_values: List of timestep sizes to test
        T_final: Total simulation time
    Returns:
        Dict with errors for each method and dt
    """
    if dt_values is None:
        dt_values = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]

    # Reference solution with scipy RK45, tight tolerances
    ref_params = ModelParameters(
        n_neurons=base_params.n_neurons,
        memory_window=base_params.memory_window,
        future_window=base_params.future_window,
        dt=0.001,  # not used for scipy
        lambda_1=base_params.lambda_1,
        lambda_2=base_params.lambda_2,
        lambda_3=base_params.lambda_3,
        lambda_coupling=base_params.lambda_coupling,
        noise_strength=0.0,
        sigma_g=base_params.sigma_g,
        sigma_f=base_params.sigma_f,
        seed=base_params.seed,
    )
    ref_model = ResonanceModelV2(ref_params)
    C0 = ref_model.C.copy()

    ref_sol = solve_ivp(
        ref_model.vectorfield,
        [0, T_final],
        C0,
        method='RK45',
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    C_ref_final = ref_sol.sol(T_final)
    print(f"  Reference solution computed (scipy RK45, rtol=1e-12)")
    print(f"  C_ref at T={T_final}: ||C|| = {np.linalg.norm(C_ref_final):.8f}")

    euler_errors = []
    rk4_errors = []

    for dt in dt_values:
        n_steps = int(T_final / dt)

        # Euler integration
        p_euler = ModelParameters(
            n_neurons=base_params.n_neurons,
            memory_window=base_params.memory_window,
            future_window=base_params.future_window,
            dt=dt,
            lambda_1=base_params.lambda_1,
            lambda_2=base_params.lambda_2,
            lambda_3=base_params.lambda_3,
            lambda_coupling=base_params.lambda_coupling,
            noise_strength=0.0,
            sigma_g=base_params.sigma_g,
            sigma_f=base_params.sigma_f,
            seed=base_params.seed,
        )
        model_euler = ResonanceModelV2(p_euler)
        C_euler = model_euler.C.copy()
        for _ in range(n_steps):
            dC = model_euler.compute_dC_dt(C_euler, deterministic=True)
            C_euler = C_euler + dC * dt
        err_euler = np.linalg.norm(C_euler - C_ref_final)
        euler_errors.append(err_euler)

        # RK4 integration
        model_rk4 = ResonanceModelV2(p_euler)  # Same init
        C_rk4 = model_rk4.C.copy()
        for _ in range(n_steps):
            k1 = model_rk4.compute_dC_dt(C_rk4, deterministic=True)
            k2 = model_rk4.compute_dC_dt(C_rk4 + 0.5 * dt * k1, deterministic=True)
            k3 = model_rk4.compute_dC_dt(C_rk4 + 0.5 * dt * k2, deterministic=True)
            k4 = model_rk4.compute_dC_dt(C_rk4 + dt * k3, deterministic=True)
            C_rk4 = C_rk4 + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        err_rk4 = np.linalg.norm(C_rk4 - C_ref_final)
        rk4_errors.append(err_rk4)

        print(f"  dt={dt:.4f}: Euler err={err_euler:.2e}, RK4 err={err_rk4:.2e}")

    return {
        'dt_values': np.array(dt_values),
        'euler_errors': np.array(euler_errors),
        'rk4_errors': np.array(rk4_errors),
        'C_ref_final': C_ref_final,
    }


def plot_convergence(result: Dict, save_path: str = None):
    """Plot convergence rates for Euler and RK4."""
    dt = result['dt_values']
    euler_err = result['euler_errors']
    rk4_err = result['rk4_errors']

    fig, ax = plt.subplots(figsize=(10, 7))

    # Data
    ax.loglog(dt, euler_err, 'bo-', markersize=8, linewidth=2, label='Euler')
    ax.loglog(dt, rk4_err, 'rs-', markersize=8, linewidth=2, label='RK4')

    # Reference slopes
    dt_ref = np.array([dt.min(), dt.max()])
    # O(dt) reference
    scale1 = euler_err[-1] / dt[-1]
    ax.loglog(dt_ref, scale1 * dt_ref, 'b--', alpha=0.4, linewidth=1.5,
              label='O(dt) reference')
    # O(dt^4) reference
    if rk4_err[-1] > 0:
        scale4 = rk4_err[-1] / dt[-1] ** 4
        ax.loglog(dt_ref, scale4 * dt_ref ** 4, 'r--', alpha=0.4, linewidth=1.5,
                  label='O(dt^4) reference')

    # Compute actual convergence rates
    if len(dt) >= 2:
        euler_rate = np.polyfit(np.log(dt), np.log(euler_err + 1e-20), 1)[0]
        rk4_rate = np.polyfit(np.log(dt[rk4_err > 1e-15]),
                              np.log(rk4_err[rk4_err > 1e-15] + 1e-20), 1)[0]
        ax.set_title(f'Convergence Study: Euler (rate={euler_rate:.2f}), '
                     f'RK4 (rate={rk4_rate:.2f})', fontsize=14)
    else:
        ax.set_title('Convergence Study', fontsize=14)

    ax.set_xlabel('Timestep dt', fontsize=13)
    ax.set_ylabel('Error ||C(T) - C_ref(T)||', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {os.path.basename(save_path)}")
    else:
        plt.show()

    return fig


# =============================================================================
# STIFFNESS ANALYSIS
# =============================================================================

def stiffness_analysis(base_params: ModelParameters, n_guesses: int = 50) -> Dict:
    """
    Analyze eigenvalue stiffness at all fixpoints.

    Returns:
        Dict with stiffness ratios and eigenvalue spectra per fixpoint
    """
    model = ResonanceModelV2(base_params)
    fps = find_fixpoints(model, n_initial_guesses=n_guesses)

    results = []
    for i, fp in enumerate(fps):
        eigs = fp.eigenvalues
        real_parts = np.real(eigs)
        max_re = np.max(np.abs(real_parts))
        min_re_nonzero = np.min(np.abs(real_parts[np.abs(real_parts) > 1e-10]))
        stiffness_ratio = max_re / min_re_nonzero if min_re_nonzero > 0 else np.inf

        results.append({
            'fixpoint_idx': i,
            'classification': fp.classification,
            'eigenvalues': eigs,
            'max_abs_re': max_re,
            'min_abs_re_nonzero': min_re_nonzero,
            'stiffness_ratio': stiffness_ratio,
            'C_star_norm': np.linalg.norm(fp.C_star),
        })

        print(f"  FP{i+1} ({fp.classification}): "
              f"max|Re(eig)|={max_re:.1f}, min|Re(eig)|={min_re_nonzero:.4f}, "
              f"stiffness={stiffness_ratio:.0f}")

    return {'fixpoints': results, 'n_fixpoints': len(fps)}


# =============================================================================
# SOLVER COMPARISON (Explicit vs Implicit)
# =============================================================================

def solver_comparison(base_params: ModelParameters,
                      T_final: float = 2.0) -> Dict:
    """
    Compare explicit (RK45) vs implicit (BDF) solvers.
    BDF is appropriate for stiff systems.
    """
    model = ResonanceModelV2(ModelParameters(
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
        seed=base_params.seed,
    ))
    C0 = model.C.copy()

    results = {}
    for method_name in ['RK45', 'RK23', 'BDF', 'Radau']:
        try:
            sol = solve_ivp(
                model.vectorfield,
                [0, T_final],
                C0,
                method=method_name,
                rtol=1e-8,
                atol=1e-10,
            )
            results[method_name] = {
                'success': sol.success,
                'n_steps': sol.t.size,
                'n_evals': sol.nfev,
                'C_final': sol.y[:, -1],
            }
            print(f"  {method_name}: steps={sol.t.size}, "
                  f"func_evals={sol.nfev}, success={sol.success}")
        except Exception as e:
            results[method_name] = {'success': False, 'error': str(e)}
            print(f"  {method_name}: FAILED - {e}")

    # Compare final states
    if 'RK45' in results and results['RK45']['success']:
        ref = results['RK45']['C_final']
        print(f"\n  Comparison vs RK45 reference:")
        for name, data in results.items():
            if name != 'RK45' and data.get('success', False):
                diff = np.linalg.norm(data['C_final'] - ref)
                print(f"    {name}: ||C - C_RK45|| = {diff:.2e}")

    return results


# =============================================================================
# FIXPOINT CONVERGENCE CHECK
# =============================================================================

def fixpoint_convergence(base_params: ModelParameters,
                         dt_values: List[float] = None) -> Dict:
    """
    Verify that fixpoint locations and eigenvalues converge as dt -> 0.
    (Since fixpoints are properties of the ODE, not the discretization,
    they should be dt-independent. This verifies the root-finding.)
    """
    if dt_values is None:
        dt_values = [0.1, 0.01, 0.001]

    results = {}
    for dt in dt_values:
        params = ModelParameters(
            n_neurons=base_params.n_neurons,
            memory_window=base_params.memory_window,
            future_window=base_params.future_window,
            dt=dt,
            lambda_1=base_params.lambda_1,
            lambda_2=base_params.lambda_2,
            lambda_3=base_params.lambda_3,
            lambda_coupling=base_params.lambda_coupling,
            noise_strength=0.0,
            sigma_g=base_params.sigma_g,
            sigma_f=base_params.sigma_f,
            seed=base_params.seed,
        )
        model = ResonanceModelV2(params)
        fps = find_fixpoints(model, n_initial_guesses=50)
        results[dt] = {
            'n_fixpoints': len(fps),
            'norms': sorted([np.linalg.norm(fp.C_star) for fp in fps]),
            'max_re_eigs': sorted([np.max(np.real(fp.eigenvalues)) for fp in fps]),
        }
        print(f"  dt={dt:.4f}: {len(fps)} fixpoints, "
              f"norms={[f'{n:.4f}' for n in results[dt]['norms']]}")

    return results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("NUMERICAL VALIDATION")
    print("=" * 70)

    base_params = ModelParameters(n_neurons=5, seed=42, noise_strength=0.0)

    # 1. Convergence study
    print("\n[1] Convergence Study (dt -> 0)")
    print("-" * 40)
    conv = convergence_study(base_params, T_final=1.0)
    plot_convergence(conv,
                     save_path=os.path.join(OUTPUT_DIR, 'V2_convergence.png'))

    # 2. Stiffness analysis
    print("\n[2] Stiffness Analysis")
    print("-" * 40)
    stiff = stiffness_analysis(base_params)

    # 3. Solver comparison
    print("\n[3] Solver Comparison (Explicit vs Implicit)")
    print("-" * 40)
    solvers = solver_comparison(base_params, T_final=1.0)

    # 4. Fixpoint convergence
    print("\n[4] Fixpoint Convergence Check")
    print("-" * 40)
    fp_conv = fixpoint_convergence(base_params)

    print("\n" + "=" * 70)
    print("[DONE] Numerical validation complete.")
    print("=" * 70)
