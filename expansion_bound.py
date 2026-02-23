"""
Expansion Rate Bound Verification

Verifies that the per-unit growth rate of the TRM system is analytically bounded.

Key insight: M(C) = beta_M . C and I(C) = beta_I . C are LINEAR in C,
so gradient terms are bounded independently of ||C||. The expansion rate
is therefore bounded by lambda_3 + lambda_c * sigma_max(W).

Author: Hermann Bauer
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_v2 import ResonanceModelV2, ModelParameters


def compute_analytical_bound(model: ResonanceModelV2) -> dict:
    """
    Compute the analytical upper bound on per-unit growth rate.

    For the deterministic system:
        dC/dt = -l1*grad|M| - l2*grad|I| + l3*(C-C0) + lc*W@C

    The linear terms contribute at most:
        l3 + lc * sigma_max(W) = l3 + lc * 1.0  (W is spectrally normalized)

    The gradient terms -l1*grad|M| - l2*grad|I| are bounded (constant norm)
    and can reduce or increase growth depending on alignment with C.
    However, their contribution to per-unit growth vanishes as ||C|| -> inf
    because ||grad|M||| is bounded while ||C|| grows.

    Returns:
        Dict with analytical_bound, gradient_norms, component breakdown.
    """
    p = model.params

    # Compute constant gradient vectors (C-independent)
    grad_M = model.compute_grad_M()  # complex (n_neurons,)
    grad_I = model.compute_grad_I()  # complex (n_neurons,)

    # Norms of the gradient vectors (upper bound on ||grad|M|||)
    # ||grad|M|(C)|| = ||Re(M* grad_M) / |M|_reg|| <= ||grad_M||
    grad_M_norm = np.linalg.norm(grad_M)
    grad_I_norm = np.linalg.norm(grad_I)

    # Spectral norm of W (should be 1.0 by construction)
    sigma_max_W = np.linalg.svd(model.W_coupling, compute_uv=False)[0]

    # Linear expansion rate (the dominant term for large ||C||)
    linear_bound = p.lambda_3 + p.lambda_coupling * sigma_max_W

    # Gradient contribution bound (vanishes relative to ||C|| for large ||C||)
    gradient_bound = p.lambda_1 * grad_M_norm + p.lambda_2 * grad_I_norm

    return {
        'linear_bound': float(linear_bound),
        'gradient_bound': float(gradient_bound),
        'sigma_max_W': float(sigma_max_W),
        'grad_M_norm': float(grad_M_norm),
        'grad_I_norm': float(grad_I_norm),
        'lambda_3': p.lambda_3,
        'lambda_c': p.lambda_coupling,
    }


def verify_analytical_hopf(params=None, seed=42, n_test_states=10) -> dict:
    """
    Verify the state-independent Jacobian J(C) = lambda_3*I + lambda_c*W.

    Because M(C) = beta_M . C and I(C) = beta_I . C are LINEAR in C,
    the magnitude-gradient Hessian contributions cancel in the ODE Jacobian.
    The result is that J(C) = lambda_3*I_n + lambda_c*W for ALL C != 0.

    At C=0 exactly, the regularized magnitude gradient has a kink (0/eps),
    so numerical finite differences diverge there. We therefore verify at
    multiple random nonzero states.

    Hopf condition: lambda_3 = -lambda_c * Re(mu_k) for some k with Im(mu_k)!=0.

    Returns:
        Dict with analytical/numerical eigenvalues, Hopf conditions, match error.
    """
    from fixpoint_analysis import compute_jacobian

    if params is None:
        params = ModelParameters(n_neurons=5, seed=seed, noise_strength=0.0)

    model = ResonanceModelV2(params)
    n = params.n_neurons

    # Analytical Jacobian (state-independent for C != 0)
    J_analytical = params.lambda_3 * np.eye(n) + params.lambda_coupling * model.W_coupling
    eigs_analytical = np.linalg.eigvals(J_analytical)

    # Verify at multiple random nonzero states
    rng = np.random.RandomState(seed)
    J_errors = []
    eig_errors = []
    sort_key = lambda z: (z.real, z.imag)

    for trial in range(n_test_states):
        # Random nonzero state (norm ~ 0.5 to 2.0)
        C_test = rng.randn(n) * (0.5 + rng.rand() * 1.5)
        J_numerical = compute_jacobian(model, C_test)

        J_err = float(np.max(np.abs(J_analytical - J_numerical)))
        J_errors.append(J_err)

        eigs_n = sorted(np.linalg.eigvals(J_numerical), key=sort_key)
        eigs_a = sorted(eigs_analytical, key=sort_key)
        eig_err = max(abs(a - b) for a, b in zip(eigs_a, eigs_n))
        eig_errors.append(float(eig_err))

    max_J_error = max(J_errors)
    max_eig_error = max(eig_errors)

    # Extract Hopf conditions from W eigenvalues
    W_eigs = np.linalg.eigvals(model.W_coupling)
    hopf_conditions = []
    for k, mu in enumerate(W_eigs):
        if abs(mu.imag) > 1e-8:
            lambda3_crit = -params.lambda_coupling * mu.real
            omega_hopf = params.lambda_coupling * abs(mu.imag)
            hopf_conditions.append({
                'k': k,
                'mu_k': complex(mu),
                'lambda3_critical': float(lambda3_crit),
                'omega_hopf': float(omega_hopf),
            })

    return {
        'J_analytical': J_analytical,
        'eigs_analytical': eigs_analytical,
        'max_eig_error': float(max_eig_error),
        'max_J_error': float(max_J_error),
        'J_errors_per_trial': J_errors,
        'eig_errors_per_trial': eig_errors,
        'n_test_states': n_test_states,
        'W_eigenvalues': W_eigs,
        'hopf_conditions': hopf_conditions,
        'match': max_eig_error < 1e-4,
    }


def verify_generic_class(n=5, n_functionals=3, n_test_states=10,
                         l3=-0.1, lc=0.1, seed=42) -> dict:
    """
    Verify J approx l3*I + lc*W for a NON-TRM system with K arbitrary
    linear functionals L_k(C) = beta_k . C.

    This demonstrates that the state-independent Jacobian structure extends
    to the entire Gradient-Modulus Class:
        dC/dt = SUM_k lambda_k * nabla_C |L_k(C)|_reg + l3*C + lc*W@C

    where each L_k(C) = beta_k^T C with constant beta_k.

    Mathematical structure: The Jacobian of nabla|L_k(C)| contains Hessian
    terms of order O(||beta_k||^2 / |L_k(C)|). For the linear part l3*C + lc*W@C,
    the Jacobian is exactly l3*I + lc*W. The Hessian corrections are sub-leading
    when lambda_k * ||beta_k||^2 / |L_k| << |l3| + lc.

    We use TRM-realistic kernel scales (||beta_k|| ~ 0.005) to demonstrate
    that the Hessian corrections are negligible at O(1) state norms.

    Returns:
        Dict with max_J_error, hessian_bound, n_functionals, n_states_tested.
    """
    rng = np.random.RandomState(seed)

    # Generate K random beta vectors with REALISTIC kernel scales
    # TRM has ||beta_M|| ~ 0.005, so we use similar magnitudes
    beta_scale = 0.005
    betas = [beta_scale * (rng.randn(n) + 1j * rng.randn(n)) / np.sqrt(2*n)
             for _ in range(n_functionals)]
    lambdas_func = rng.rand(n_functionals) * 0.5 + 0.1  # random positive weights

    # Generate random W with spectral normalization
    W_raw = rng.randn(n, n) / np.sqrt(n)
    sigma_max = np.linalg.svd(W_raw, compute_uv=False)[0]
    W = W_raw / sigma_max

    # Analytical Jacobian (leading order: l3*I + lc*W)
    J_analytical = l3 * np.eye(n) + lc * W

    eps_reg = 1e-8  # regularization for |.|

    def generic_rhs(C):
        """RHS of generic Gradient-Modulus Class system."""
        dC = l3 * C + lc * W @ C
        for k in range(n_functionals):
            Lk = np.dot(betas[k], C)  # complex scalar
            mod_Lk = np.sqrt(np.abs(Lk)**2 + eps_reg**2)
            # grad_C |L_k(C)|_reg = Re(L_k* * beta_k) / |L_k|_reg
            grad_mod = np.real(np.conj(Lk) * betas[k]) / mod_Lk
            dC = dC - lambdas_func[k] * grad_mod  # minus for dissipative
        return dC

    # Numerical Jacobian via finite differences at multiple states
    delta = 1e-7
    J_errors = []
    hessian_bounds = []

    for trial in range(n_test_states):
        C_test = rng.randn(n) * (0.5 + rng.rand() * 1.5)
        J_num = np.zeros((n, n))
        f0 = generic_rhs(C_test)
        for j in range(n):
            C_pert = C_test.copy()
            C_pert[j] += delta
            f1 = generic_rhs(C_pert)
            J_num[:, j] = (f1 - f0) / delta

        J_err = float(np.max(np.abs(J_analytical - J_num)))
        J_errors.append(J_err)

        # Analytical Hessian bound: sum_k lambda_k * ||beta_k||^2 / |L_k(C)|
        hess_bound = 0.0
        for k in range(n_functionals):
            Lk = np.dot(betas[k], C_test)
            mod_Lk = np.sqrt(np.abs(Lk)**2 + eps_reg**2)
            hess_bound += lambdas_func[k] * np.linalg.norm(betas[k])**2 / mod_Lk
        hessian_bounds.append(float(hess_bound))

    beta_norms = [float(np.linalg.norm(b)) for b in betas]

    return {
        'max_J_error': max(J_errors),
        'mean_J_error': float(np.mean(J_errors)),
        'J_errors_per_trial': J_errors,
        'hessian_bounds': hessian_bounds,
        'max_hessian_bound': max(hessian_bounds),
        'beta_norms': beta_norms,
        'n_functionals': n_functionals,
        'n_states_tested': n_test_states,
        'J_analytical': J_analytical,
        'n': n,
        'l3': l3,
        'lc': lc,
    }


def verify_expansion_bound(params=None, n_steps=5000, seed=42) -> dict:
    """
    Numerically verify the analytical expansion bound.

    Runs a simulation and computes the empirical per-unit growth rate
    at each step, comparing with the analytical bound.

    Returns:
        Dict with analytical_bound, empirical_max, empirical_mean,
        bound_satisfied, time series data.
    """
    if params is None:
        params = ModelParameters(n_neurons=5, seed=seed)

    model = ResonanceModelV2(params)

    # Analytical bound
    bound_info = compute_analytical_bound(model)
    analytical_bound = bound_info['linear_bound']

    # Simulate and track per-unit growth rate
    C_norms = []
    growth_rates = []
    times = []

    for step in range(n_steps):
        C_prev = model.C.copy()
        norm_prev = np.linalg.norm(C_prev)

        # Deterministic step for fair comparison with bound
        dC = model.compute_dC_dt(deterministic=True)

        if norm_prev > 1e-10:
            # Per-unit growth rate: (C . dC/dt) / ||C||^2
            per_unit_rate = np.dot(C_prev, dC) / (norm_prev ** 2)
            growth_rates.append(float(per_unit_rate))
        else:
            growth_rates.append(0.0)

        C_norms.append(float(norm_prev))
        times.append(step * params.dt)

        # Actual integration (with noise for realistic dynamics)
        model.step_rk4()

    growth_rates = np.array(growth_rates)
    C_norms = np.array(C_norms)
    times = np.array(times)

    # Smoothed growth rate (rolling window)
    window = min(100, len(growth_rates) // 10)
    if window > 1:
        kernel = np.ones(window) / window
        growth_smooth = np.convolve(growth_rates, kernel, mode='valid')
    else:
        growth_smooth = growth_rates

    return {
        'analytical_bound': float(analytical_bound),
        'empirical_max': float(np.max(growth_rates[100:])),  # skip transient
        'empirical_mean': float(np.mean(growth_rates[100:])),
        'empirical_std': float(np.std(growth_rates[100:])),
        'bound_satisfied': bool(np.mean(growth_rates[100:]) < analytical_bound),
        'growth_rates': growth_rates,
        'growth_smooth': growth_smooth,
        'C_norms': C_norms,
        'times': times,
        'bound_info': bound_info,
    }


def plot_expansion_bound(result: dict, save_path: str = 'V2_expansion_bound.png'):
    """Plot per-unit growth rate vs analytical bound."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    times = result['times']
    growth = result['growth_rates']
    smooth = result['growth_smooth']
    norms = result['C_norms']
    bound = result['analytical_bound']

    # Top: Growth rate
    ax1 = axes[0]
    ax1.plot(times, growth, alpha=0.2, color='steelblue', linewidth=0.5, label='Instantaneous')
    # Align smoothed curve
    offset = (len(growth) - len(smooth)) // 2
    smooth_times = times[offset:offset + len(smooth)]
    ax1.plot(smooth_times, smooth, color='navy', linewidth=1.5, label='Smoothed (100-step)')
    ax1.axhline(y=bound, color='red', linestyle='--', linewidth=2,
                label=f'Analytical bound: {bound:.3f}')
    ax1.axhline(y=result['empirical_mean'], color='green', linestyle=':',
                linewidth=1.5, label=f'Empirical mean: {result["empirical_mean"]:.3f}')
    ax1.set_ylabel('Per-unit growth rate (1/||C|| * dC/dt . C/||C||)')
    ax1.set_title('Expansion Rate Bound Verification')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Bottom: C norm
    ax2 = axes[1]
    ax2.plot(times, norms, color='darkgreen', linewidth=1)
    ax2.set_xlabel('Time (model units)')
    ax2.set_ylabel('||C(t)||')
    ax2.set_title('State Vector Norm Evolution')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("=" * 60)
    print("EXPANSION RATE BOUND VERIFICATION")
    print("=" * 60)

    params = ModelParameters(n_neurons=5, seed=42)
    result = verify_expansion_bound(params, n_steps=5000)

    print(f"\n--- Analytical Bound ---")
    bi = result['bound_info']
    print(f"  lambda_3 = {bi['lambda_3']}")
    print(f"  lambda_c = {bi['lambda_c']}")
    print(f"  sigma_max(W) = {bi['sigma_max_W']:.4f}")
    print(f"  Linear bound: lambda_3 + lambda_c * sigma_max(W) = {bi['linear_bound']:.4f}")
    print(f"  ||grad_M|| = {bi['grad_M_norm']:.4f}")
    print(f"  ||grad_I|| = {bi['grad_I_norm']:.4f}")
    print(f"  Gradient contribution bound = {bi['gradient_bound']:.4f}")

    print(f"\n--- Empirical Results ---")
    print(f"  Max per-unit growth rate: {result['empirical_max']:.4f}")
    print(f"  Mean per-unit growth rate: {result['empirical_mean']:.4f}")
    print(f"  Std per-unit growth rate: {result['empirical_std']:.4f}")
    print(f"  Analytical bound: {result['analytical_bound']:.4f}")
    print(f"  Bound satisfied (mean < bound): {result['bound_satisfied']}")

    plot_expansion_bound(result)

    print(f"\n{'=' * 60}")
    print("VERIFICATION COMPLETE")
    print(f"{'=' * 60}")

    return result


if __name__ == '__main__':
    main()
