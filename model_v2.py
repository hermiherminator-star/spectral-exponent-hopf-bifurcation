"""
Time-Symmetric Resonance Model v2 - Corrected Gradient Dynamics

Key fixes over v1:
1. Proper analytical gradients ∇_C|M| and ∇_C|I| (not scalar broadcast)
2. Neuron-neuron coupling matrix W for lateral interactions
3. Clean separation of state variables vs. observables
4. Flexible integrator (Euler / RK4 / scipy)
5. scipy-compatible vectorfield API for external solvers

Author: Hermann Bauer
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from scipy.integrate import solve_ivp
from scipy.optimize import root


# =============================================================================
# PARAMETER CONFIGURATION
# =============================================================================

@dataclass
class ModelParameters:
    """All model parameters in one place."""
    n_neurons: int = 10
    memory_window: int = 50
    future_window: int = 50
    dt: float = 0.01

    # Coupling constants
    lambda_1: float = 0.5       # Memory coupling strength
    lambda_2: float = 0.5       # Future coupling strength
    lambda_3: float = 0.3       # Homeostatic restoring force
    lambda_coupling: float = 0.1  # Neuron-neuron lateral coupling

    # Noise
    noise_strength: float = 0.01

    # Kernel decay timescales
    sigma_g: float = 10.0       # Memory kernel Gaussian width
    sigma_f: float = 10.0       # Future kernel Gaussian width

    # Random seed for reproducibility
    seed: Optional[int] = None


# =============================================================================
# STATE CONTAINER
# =============================================================================

@dataclass
class ResonanceState:
    """Snapshot of the system at one point in time."""
    C: np.ndarray               # State vector (n_neurons,)
    M: complex = 0.0            # Memory resonance (complex)
    I: complex = 0.0            # Intuitive anticipation (complex)
    A: float = 0.0              # Coherence metric [0, 1] (normalized)
    time: float = 0.0


# =============================================================================
# CORE MODEL
# =============================================================================

class ResonanceModelV2:
    """
    Time-Symmetric Resonance Model with correct gradient dynamics.

    State variables:
        C(t) in R^n  - conscious state vector

    Derived quantities:
        M(C) in C    - memory resonance (complex amplitude)
        I(C) in C    - intuitive anticipation (complex amplitude)

    Observables:
        A(t) in [0,1] - coherence (phase alignment between M and I)
        |M(t)|, |I(t)| - magnitudes
        Delta_phi(t)   - phase difference

    Dynamics:
        dC/dt = -lambda_1 * grad_C|M| - lambda_2 * grad_C|I|
                + lambda_3 * (C - C_0) + lambda_coupling * W @ C + epsilon(t)

    Note on sign convention: The homeostatic term +lambda_3*(C - C_0) is
    anti-restoring (pushes away from baseline), producing unstable foci and
    positive Lyapunov exponents. See Appendix C for the restoring variant.
    """

    def __init__(self, params: Optional[ModelParameters] = None):
        if params is None:
            params = ModelParameters()
        self.params = params
        p = self.params

        if p.seed is not None:
            self.rng = np.random.RandomState(p.seed)
        else:
            self.rng = np.random.RandomState()

        # State variables
        self.C = self.rng.randn(p.n_neurons) * 0.1
        self.C_0 = np.zeros(p.n_neurons)  # Baseline equilibrium

        # Memory and future banks
        self.memory_bank = np.zeros((p.memory_window, p.n_neurons))
        self.future_bank = np.zeros((p.future_window, p.n_neurons))

        # Coupling kernels (learnable weights)
        self.g_kernel = self.rng.randn(p.memory_window, p.n_neurons) * 0.1
        self.f_kernel = self.rng.randn(p.future_window, p.n_neurons) * 0.1

        # Neuron-neuron coupling matrix (new in v2)
        # Spectral normalization: W -> W / sigma_max(W) so that
        # the coupling strength is controlled solely by lambda_coupling.
        W_raw = self.rng.randn(p.n_neurons, p.n_neurons) * 0.05
        np.fill_diagonal(W_raw, 0.0)  # No self-coupling
        sigma_max = np.linalg.svd(W_raw, compute_uv=False)[0]
        if sigma_max > 1e-10:
            self.W_coupling = W_raw / sigma_max
        else:
            self.W_coupling = W_raw

        # Wavefunction parameters
        self.psi_past_amplitude = np.ones(p.memory_window)
        self.psi_past_phase = np.zeros(p.memory_window)
        self.psi_future_amplitude = np.ones(p.future_window)
        self.psi_future_phase = np.zeros(p.future_window)

        # History
        self.history: List[ResonanceState] = []

    # =========================================================================
    # WAVEFUNCTIONS
    # =========================================================================

    def psi_past(self, tau_idx: int) -> complex:
        """Past wavefunction with Gaussian envelope at index tau_idx."""
        p = self.params
        gaussian = np.exp(-((tau_idx - p.memory_window) ** 2) / (2 * p.sigma_g ** 2))
        amplitude = self.psi_past_amplitude[tau_idx] * gaussian
        phase = self.psi_past_phase[tau_idx]
        return amplitude * np.exp(1j * phase)

    def psi_future(self, sigma_idx: int) -> complex:
        """Future wavefunction with Gaussian envelope at index sigma_idx."""
        p = self.params
        gaussian = np.exp(-(sigma_idx ** 2) / (2 * p.sigma_f ** 2))
        amplitude = self.psi_future_amplitude[sigma_idx] * gaussian
        phase = self.psi_future_phase[sigma_idx]
        return amplitude * np.exp(1j * phase)

    def _precompute_psi_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute all psi values for efficiency."""
        psi_past_vec = np.array([self.psi_past(i) for i in range(self.params.memory_window)])
        psi_future_vec = np.array([self.psi_future(i) for i in range(self.params.future_window)])
        return psi_past_vec, psi_future_vec

    # =========================================================================
    # RESONANCE COMPUTATION
    # =========================================================================

    def compute_memory_resonance(self, C: Optional[np.ndarray] = None) -> complex:
        """
        M(C) = sum_tau dot(g_kernel[tau], C) * psi_past(tau) * dt

        Args:
            C: State vector. If None, uses self.C
        Returns:
            Complex memory resonance amplitude
        """
        if C is None:
            C = self.C
        p = self.params

        # g_factor[tau] = dot(g_kernel[tau], C) -> scalar per tau
        g_factors = self.g_kernel @ C  # shape: (memory_window,)

        # psi values
        psi_past_vec = np.array([self.psi_past(i) for i in range(p.memory_window)])

        # M = sum_tau g_factor[tau] * psi_past[tau] * dt
        M = np.sum(g_factors * psi_past_vec) * p.dt
        return complex(M)

    def compute_intuitive_anticipation(self, C: Optional[np.ndarray] = None) -> complex:
        """
        I(C) = sum_sigma dot(f_kernel[sigma], C) * psi_future(sigma) * dt

        Args:
            C: State vector. If None, uses self.C
        Returns:
            Complex anticipation amplitude
        """
        if C is None:
            C = self.C
        p = self.params

        f_factors = self.f_kernel @ C  # shape: (future_window,)
        psi_future_vec = np.array([self.psi_future(i) for i in range(p.future_window)])

        I = np.sum(f_factors * psi_future_vec) * p.dt
        return complex(I)

    # =========================================================================
    # ANALYTICAL GRADIENTS (THE CRITICAL FIX)
    # =========================================================================

    def compute_grad_M(self, C: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute dM/dC as an n_neurons-dimensional complex vector.

        Since M(C) = sum_tau dot(g_kernel[tau], C) * psi_past(tau) * dt,
        and dot(g_kernel[tau], C) = sum_j g_kernel[tau,j] * C_j,

        dM/dC_j = sum_tau g_kernel[tau, j] * psi_past(tau) * dt

        This is INDEPENDENT of C (linear dependence), giving a constant
        complex gradient vector.

        Returns:
            Complex gradient vector, shape (n_neurons,)
        """
        p = self.params
        psi_past_vec = np.array([self.psi_past(i) for i in range(p.memory_window)])

        # grad[j] = sum_tau g_kernel[tau, j] * psi_past[tau] * dt
        # = (g_kernel.T @ psi_past_vec) * dt
        grad = (self.g_kernel.T @ psi_past_vec) * p.dt  # shape: (n_neurons,)
        return grad

    def compute_grad_I(self, C: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute dI/dC as an n_neurons-dimensional complex vector.

        Returns:
            Complex gradient vector, shape (n_neurons,)
        """
        p = self.params
        psi_future_vec = np.array([self.psi_future(i) for i in range(p.future_window)])
        grad = (self.f_kernel.T @ psi_future_vec) * p.dt
        return grad

    def compute_grad_M_magnitude(self, C: Optional[np.ndarray] = None,
                                   eps_reg: float = 1e-8) -> np.ndarray:
        """
        Compute gradient of |M(C)| with respect to C.

        Uses smooth regularization to avoid division by zero:
            grad_C |M|_reg = Re(conj(M) * grad_C M) / |M|_reg
        where |M|_reg = sqrt(|M|^2 + eps^2).

        Args:
            C: State vector. If None, uses self.C.
            eps_reg: Regularization parameter (default 1e-8).
        Returns:
            Real gradient vector, shape (n_neurons,)
        """
        if C is None:
            C = self.C
        M = self.compute_memory_resonance(C)
        M_mag_reg = np.sqrt(abs(M) ** 2 + eps_reg ** 2)
        grad_M = self.compute_grad_M(C)
        return np.real(np.conj(M) * grad_M) / M_mag_reg

    def compute_grad_I_magnitude(self, C: Optional[np.ndarray] = None,
                                   eps_reg: float = 1e-8) -> np.ndarray:
        """
        Compute gradient of |I(C)| with respect to C.

        Uses smooth regularization to avoid division by zero:
            grad_C |I|_reg = Re(conj(I) * grad_C I) / |I|_reg
        where |I|_reg = sqrt(|I|^2 + eps^2).

        Args:
            C: State vector. If None, uses self.C.
            eps_reg: Regularization parameter (default 1e-8).
        Returns:
            Real gradient vector, shape (n_neurons,)
        """
        if C is None:
            C = self.C
        I = self.compute_intuitive_anticipation(C)
        I_mag_reg = np.sqrt(abs(I) ** 2 + eps_reg ** 2)
        grad_I = self.compute_grad_I(C)
        return np.real(np.conj(I) * grad_I) / I_mag_reg

    # =========================================================================
    # COHERENCE METRIC
    # =========================================================================

    def compute_coherence(self, M: complex, I: complex) -> float:
        """
        A(t) = |M + I|^2 / (2 * (|M|^2 + |I|^2))

        Normalized coherence metric measuring phase alignment between
        memory resonance M and intuitive anticipation I.

        Returns:
            Coherence in [0, 1].
            A = 1: perfect constructive interference (M and I in phase)
            A = 0.5: independent/uncorrelated amplitudes
            A = 0: perfect destructive interference (M and I anti-phase)
        """
        numerator = abs(M + I) ** 2
        denominator = abs(M) ** 2 + abs(I) ** 2
        if denominator < 1e-15:
            return 0.0
        return float(numerator / (2.0 * denominator))

    # =========================================================================
    # DYNAMICS - THE CORRECTED EVOLUTION EQUATION
    # =========================================================================

    def compute_dC_dt(self, C: Optional[np.ndarray] = None,
                      deterministic: bool = False) -> np.ndarray:
        """
        dC/dt = -lambda_1 * grad_C|M(C)| - lambda_2 * grad_C|I(C)|
                + lambda_3 * (C - C_0) + lambda_coupling * W @ C + epsilon(t)

        This is gradient descent on the energy landscape
        E[C] = -(lambda_1 * |M(C)| + lambda_2 * |I(C)|),
        plus homeostatic restoring force and lateral coupling.

        Each neuron dimension receives a DIFFERENT driving force based on
        its coupling weights in g_kernel[:, j] and f_kernel[:, j].

        Args:
            C: State vector. If None, uses self.C.
            deterministic: If True, omit noise term.
        Returns:
            dC/dt vector, shape (n_neurons,)
        """
        if C is None:
            C = self.C
        p = self.params

        # Gradient terms (each neuron gets a different force!)
        grad_M_mag = self.compute_grad_M_magnitude(C)
        grad_I_mag = self.compute_grad_I_magnitude(C)

        # Energy minimization: descend to maximize |M| and |I|
        dC = -p.lambda_1 * grad_M_mag - p.lambda_2 * grad_I_mag

        # Anti-restoring / expansion term (pushes away from baseline C_0)
        # Convention: +lambda_3*(C - C_0) drives exploration away from rest state.
        # See Appendix C for comparison with restoring variant +lambda_3*(C_0 - C).
        dC += p.lambda_3 * (C - self.C_0)

        # Neuron-neuron lateral coupling
        dC += p.lambda_coupling * (self.W_coupling @ C)

        # Stochastic noise
        if not deterministic:
            dC += p.noise_strength * self.rng.randn(p.n_neurons)

        return dC

    def vectorfield(self, t: float, C: np.ndarray) -> np.ndarray:
        """
        Scipy-compatible vectorfield: dC/dt = f(t, C).
        Deterministic (no noise) for use with ODE solvers.
        """
        return self.compute_dC_dt(C, deterministic=True)

    # =========================================================================
    # INTEGRATION
    # =========================================================================

    def step_euler(self) -> ResonanceState:
        """Single forward Euler step."""
        p = self.params
        dC = self.compute_dC_dt()
        self.C = self.C + dC * p.dt

        # Update banks
        self.memory_bank = np.roll(self.memory_bank, 1, axis=0)
        self.memory_bank[0] = self.C.copy()
        self.future_bank = np.roll(self.future_bank, -1, axis=0)
        if len(self.history) > 0:
            trend = self.C - self.history[-1].C
            self.future_bank[-1] = self.C + trend
        else:
            self.future_bank[-1] = self.C.copy()

        # Update wavefunction phases
        phase_base = np.angle(self.C.sum()) if abs(self.C.sum()) > 1e-15 else 0.0
        self.psi_past_phase = phase_base + np.linspace(0, 2 * np.pi, p.memory_window)
        self.psi_future_phase = phase_base + np.linspace(0, 2 * np.pi, p.future_window)

        # Compute observables
        M = self.compute_memory_resonance()
        I = self.compute_intuitive_anticipation()
        A = self.compute_coherence(M, I)
        t = (len(self.history) + 1) * p.dt

        state = ResonanceState(C=self.C.copy(), M=M, I=I, A=A, time=t)
        self.history.append(state)
        return state

    def step_rk4(self) -> ResonanceState:
        """Single RK4 step for higher accuracy."""
        p = self.params
        C0 = self.C.copy()

        k1 = self.compute_dC_dt(C0, deterministic=True)
        k2 = self.compute_dC_dt(C0 + 0.5 * p.dt * k1, deterministic=True)
        k3 = self.compute_dC_dt(C0 + 0.5 * p.dt * k2, deterministic=True)
        k4 = self.compute_dC_dt(C0 + p.dt * k3, deterministic=True)

        self.C = C0 + (p.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # Add noise separately (not part of RK4 deterministic stages)
        self.C += p.noise_strength * self.rng.randn(p.n_neurons) * np.sqrt(p.dt)

        # Update banks
        self.memory_bank = np.roll(self.memory_bank, 1, axis=0)
        self.memory_bank[0] = self.C.copy()
        self.future_bank = np.roll(self.future_bank, -1, axis=0)
        if len(self.history) > 0:
            trend = self.C - self.history[-1].C
            self.future_bank[-1] = self.C + trend
        else:
            self.future_bank[-1] = self.C.copy()

        # Update wavefunction phases
        phase_base = np.angle(self.C.sum()) if abs(self.C.sum()) > 1e-15 else 0.0
        self.psi_past_phase = phase_base + np.linspace(0, 2 * np.pi, p.memory_window)
        self.psi_future_phase = phase_base + np.linspace(0, 2 * np.pi, p.future_window)

        M = self.compute_memory_resonance()
        I = self.compute_intuitive_anticipation()
        A = self.compute_coherence(M, I)
        t = (len(self.history) + 1) * p.dt

        state = ResonanceState(C=self.C.copy(), M=M, I=I, A=A, time=t)
        self.history.append(state)
        return state

    def run_simulation(self, n_steps: int, method: str = 'rk4') -> List[ResonanceState]:
        """
        Run n_steps of the simulation.

        Args:
            n_steps: Number of integration steps
            method: 'euler' or 'rk4'
        Returns:
            List of ResonanceState snapshots
        """
        step_fn = self.step_rk4 if method == 'rk4' else self.step_euler
        states = []
        for _ in range(n_steps):
            state = step_fn()
            states.append(state)
        return states

    def run_scipy(self, t_span: Tuple[float, float],
                  t_eval: Optional[np.ndarray] = None,
                  **kwargs) -> 'OdeResult':
        """
        Run simulation using scipy.integrate.solve_ivp.
        Deterministic only (no stochastic noise).

        Args:
            t_span: (t_start, t_end)
            t_eval: Time points for output
            **kwargs: Passed to solve_ivp (e.g., method='RK45', rtol, atol)
        Returns:
            scipy OdeResult object
        """
        result = solve_ivp(
            self.vectorfield,
            t_span,
            self.C,
            t_eval=t_eval,
            **kwargs
        )
        return result

    # =========================================================================
    # UTILITY
    # =========================================================================

    def reset(self, seed: Optional[int] = None):
        """Reset model to initial state."""
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        p = self.params
        self.C = self.rng.randn(p.n_neurons) * 0.1
        self.memory_bank = np.zeros((p.memory_window, p.n_neurons))
        self.future_bank = np.zeros((p.future_window, p.n_neurons))
        self.psi_past_phase = np.zeros(p.memory_window)
        self.psi_future_phase = np.zeros(p.future_window)
        self.history = []

    def get_history_arrays(self) -> Dict[str, np.ndarray]:
        """Extract history as numpy arrays for analysis."""
        if not self.history:
            return {}
        return {
            'C': np.array([s.C for s in self.history]),
            'M_mag': np.array([abs(s.M) for s in self.history]),
            'I_mag': np.array([abs(s.I) for s in self.history]),
            'M_phase': np.array([np.angle(s.M) for s in self.history]),
            'I_phase': np.array([np.angle(s.I) for s in self.history]),
            'coherence': np.array([s.A for s in self.history]),
            'time': np.array([s.time for s in self.history]),
        }

    def compute_state_at(self, C: np.ndarray) -> dict:
        """Compute all observables at a given state C (without modifying model)."""
        M = self.compute_memory_resonance(C)
        I = self.compute_intuitive_anticipation(C)
        A = self.compute_coherence(M, I)
        dC = self.compute_dC_dt(C, deterministic=True)
        return {
            'C': C.copy(),
            'M': M,
            'I': I,
            'A': A,
            '|M|': abs(M),
            '|I|': abs(I),
            'dC_dt': dC,
            '||dC_dt||': np.linalg.norm(dC),
        }

    def print_summary(self):
        """Print simulation summary."""
        if not self.history:
            print("No simulation data.")
            return

        h = self.get_history_arrays()
        p = self.params

        print("\n" + "=" * 70)
        print("TIME-SYMMETRIC RESONANCE MODEL v2 - SUMMARY")
        print("=" * 70)
        print(f"\nConfiguration:")
        print(f"  n_neurons:       {p.n_neurons}")
        print(f"  memory_window:   {p.memory_window}")
        print(f"  future_window:   {p.future_window}")
        print(f"  dt:              {p.dt}")
        print(f"  lambda_1:        {p.lambda_1}")
        print(f"  lambda_2:        {p.lambda_2}")
        print(f"  lambda_3:        {p.lambda_3}")
        print(f"  lambda_coupling: {p.lambda_coupling}")
        print(f"  noise_strength:  {p.noise_strength}")
        print(f"  Steps:           {len(self.history)}")

        print(f"\nCoherence A(t):")
        print(f"  Mean:  {np.mean(h['coherence']):.6f}")
        print(f"  Std:   {np.std(h['coherence']):.6f}")
        print(f"  Min:   {np.min(h['coherence']):.6f}")
        print(f"  Max:   {np.max(h['coherence']):.6f}")

        print(f"\n|M(t)|:")
        print(f"  Mean:  {np.mean(h['M_mag']):.6f}")
        print(f"  Std:   {np.std(h['M_mag']):.6f}")

        print(f"\n|I(t)|:")
        print(f"  Mean:  {np.mean(h['I_mag']):.6f}")
        print(f"  Std:   {np.std(h['I_mag']):.6f}")

        # Check for numerical issues
        C_all = h['C']
        has_nan = np.any(np.isnan(C_all))
        has_inf = np.any(np.isinf(C_all))
        max_norm = np.max(np.linalg.norm(C_all, axis=1))
        print(f"\nNumerical Health:")
        print(f"  NaN detected:    {has_nan}")
        print(f"  Inf detected:    {has_inf}")
        print(f"  Max ||C||:       {max_norm:.6f}")

        # Check neuron differentiation (key v2 feature)
        C_stds = np.std(C_all, axis=0)  # std of each neuron over time
        print(f"\nNeuron Differentiation (std per neuron):")
        print(f"  Min:   {np.min(C_stds):.6f}")
        print(f"  Max:   {np.max(C_stds):.6f}")
        print(f"  Ratio: {np.max(C_stds) / (np.min(C_stds) + 1e-15):.2f}")
        print("=" * 70)


# =============================================================================
# QUICK TEST
# =============================================================================

if __name__ == "__main__":
    print("Time-Symmetric Resonance Model v2")
    print("=" * 50)

    params = ModelParameters(n_neurons=10, seed=42)
    model = ResonanceModelV2(params)

    print("\nRunning 500 steps (RK4)...")
    model.run_simulation(500, method='rk4')
    model.print_summary()

    # Verify gradient correctness
    print("\nGradient Verification:")
    C_test = model.rng.randn(params.n_neurons) * 0.5
    analytic_grad = model.compute_grad_M_magnitude(C_test)

    # Numerical gradient via finite differences
    eps = 1e-7
    numerical_grad = np.zeros(params.n_neurons)
    M0 = abs(model.compute_memory_resonance(C_test))
    for j in range(params.n_neurons):
        C_pert = C_test.copy()
        C_pert[j] += eps
        M1 = abs(model.compute_memory_resonance(C_pert))
        numerical_grad[j] = (M1 - M0) / eps

    error = np.max(np.abs(analytic_grad - numerical_grad))
    print(f"  Max gradient error: {error:.2e}")
    print(f"  Gradient correct:   {error < 1e-4}")
