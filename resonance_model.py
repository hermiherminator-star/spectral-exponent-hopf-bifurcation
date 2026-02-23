"""
Time-Symmetric Resonance Model (v1 Reference Implementation)
Discretization, Gaussian wavefunctions, visualization, and learning
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Callable, Optional

try:
    from scipy.integrate import odeint
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import seaborn as sns
    sns.set_style("darkgrid")
except ImportError:
    plt.style.use('default')
plt.rcParams['figure.figsize'] = (14, 10)


@dataclass
class ResonanceState:
    """State container for the resonance model"""
    C: np.ndarray  # System state (n-dimensional vector)
    M: complex = 0.0  # Memory resonance
    I: complex = 0.0  # Intuitive anticipation
    time: float = 0.0


class TimeSymmetricResonanceModel:
    """
    Complete implementation of the Time-Symmetric Resonance Model
    """
    
    def __init__(self, n_neurons: int = 10, memory_window: int = 50, 
                 future_window: int = 50, dt: float = 0.01):
        """
        Initialize the resonance model.
        
        Args:
            n_neurons: Dimension of state vector C
            memory_window: Number of past time steps to consider
            future_window: Number of future time steps to consider
            dt: Time discretization step
        """
        self.n_neurons = n_neurons
        self.memory_window = memory_window
        self.future_window = future_window
        self.dt = dt
        
        # Initialize state vector
        self.C = np.random.randn(n_neurons) * 0.1
        
        # Memory and future banks (store past and predicted states)
        self.memory_bank = np.zeros((memory_window, n_neurons))
        self.future_bank = np.zeros((future_window, n_neurons))
        
        # Coupling kernels g and f (trainable parameters)
        self.g_kernel = np.random.randn(memory_window, n_neurons) * 0.1  # Memory kernel
        self.f_kernel = np.random.randn(future_window, n_neurons) * 0.1  # Future kernel
        
        # Coupling constants
        self.lambda_1 = 0.5   # Memory coupling strength
        self.lambda_2 = 0.5   # Future coupling strength
        self.lambda_3 = 0.3   # Homeostatic restoring force
        self.C_0 = np.zeros(n_neurons)  # Baseline state
        
        # Wavefunction parameters for past and future
        self.psi_past_amplitude = np.ones(memory_window)
        self.psi_past_phase = np.zeros(memory_window)
        self.psi_future_amplitude = np.ones(future_window)
        self.psi_future_phase = np.zeros(future_window)
        
        # History for analysis
        self.history_C = []
        self.history_M = []
        self.history_I = []
        self.history_coherence = []
        self.history_time = []
        
    # ============================================================================
    # SECTION 1: WAVEFUNCTION DEFINITIONS (Gaussian basis)
    # ============================================================================
    
    def psi_past(self, tau_idx: int) -> complex:
        """
        Complex wavefunction for past at time index tau_idx.
        Uses Gaussian amplitude envelope.
        
        Returns: A_past * exp(i * phi_past)
        """
        # Gaussian envelope centered at end of memory window
        gaussian = np.exp(-((tau_idx - self.memory_window) ** 2) / (2 * 10 ** 2))
        amplitude = self.psi_past_amplitude[tau_idx] * gaussian
        phase = self.psi_past_phase[tau_idx]
        return amplitude * np.exp(1j * phase)
    
    def psi_future(self, sigma_idx: int) -> complex:
        """
        Complex wavefunction for future at time index sigma_idx.
        Uses Gaussian amplitude envelope.
        
        Returns: A_future * exp(i * phi_future)
        """
        # Gaussian envelope centered at beginning of future window
        gaussian = np.exp(-((sigma_idx) ** 2) / (2 * 10 ** 2))
        amplitude = self.psi_future_amplitude[sigma_idx] * gaussian
        phase = self.psi_future_phase[sigma_idx]
        return amplitude * np.exp(1j * phase)
    
    # ============================================================================
    # SECTION 2: COUPLING KERNELS AND RESONANCE COMPUTATION
    # ============================================================================
    
    def compute_memory_resonance(self) -> complex:
        """
        Compute M(t0) = ∫ g(C(t0), τ) * Ψ_past(τ) dτ
        Discretized as sum over memory window.
        
        Returns: Complex memory resonance
        """
        M = 0.0
        for tau_idx in range(self.memory_window):
            # Coupling kernel weighted by current state
            g_factor = np.dot(self.g_kernel[tau_idx], self.C)
            
            # Wavefunction at this time step
            psi_val = self.psi_past(tau_idx)
            
            # Integrate (as sum)
            M += g_factor * psi_val * self.dt
        
        return M
    
    def compute_intuitive_anticipation(self) -> complex:
        """
        Compute I(t0) = ∫ f(C(t0), σ) * Ψ_future(σ) dσ
        Discretized as sum over future window.
        
        Returns: Complex intuitive anticipation
        """
        I = 0.0
        for sigma_idx in range(self.future_window):
            # Coupling kernel weighted by current state
            f_factor = np.dot(self.f_kernel[sigma_idx], self.C)
            
            # Wavefunction at this time step
            psi_val = self.psi_future(sigma_idx)
            
            # Integrate (as sum)
            I += f_factor * psi_val * self.dt
        
        return I
    
    # ============================================================================
    # SECTION 3: COHERENCE METRICS
    # ============================================================================
    
    def compute_coherence(self, M: complex, I: complex) -> float:
        """
        Compute intention strength / coherence:
        A(t0) = |M + I|² / (|M|² + |I|²)
        
        Returns: Coherence value between 0 and 1
        """
        numerator = np.abs(M + I) ** 2
        denominator = np.abs(M) ** 2 + np.abs(I) ** 2
        
        if denominator < 1e-10:
            return 0.0
        
        return float(numerator / denominator)
    
    def compute_memory_strength(self, M: complex) -> float:
        """Magnitude of memory resonance"""
        return float(np.abs(M))
    
    def compute_anticipation_clarity(self, I: complex) -> float:
        """Magnitude of intuitive anticipation"""
        return float(np.abs(I))
    
    # ============================================================================
    # SECTION 4: DYNAMICS - EVOLUTION EQUATION
    # ============================================================================
    
    def compute_dC_dt(self, M: complex, I: complex) -> np.ndarray:
        """
        Compute dC/dt = λ1 * Re(M * exp(-i*θ_M)) + λ2 * Re(I * exp(-i*θ_I)) 
                        + λ3 * (C - C_0)
        
        This represents the interference dynamics between memory and future,
        with homeostatic restoring force.
        """
        # Extract phases
        theta_M = np.angle(M) if M != 0 else 0
        theta_I = np.angle(I) if I != 0 else 0
        
        # Compute real-valued driving forces
        memory_force = np.real(M * np.exp(-1j * theta_M))
        future_force = np.real(I * np.exp(-1j * theta_I))
        
        # Evolution with homeostatic component
        dC_dt = (self.lambda_1 * memory_force + 
                 self.lambda_2 * future_force + 
                 self.lambda_3 * (self.C - self.C_0))
        
        # Ensure output is broadcast to all neurons
        if np.isscalar(dC_dt):
            dC_dt = np.full(self.n_neurons, dC_dt)
        
        return dC_dt
    
    def step(self) -> ResonanceState:
        """
        Perform one integration step using Euler method.
        Updates C, memory_bank, future_bank, and computes M, I.
        """
        # Compute current resonances
        M = self.compute_memory_resonance()
        I = self.compute_intuitive_anticipation()
        
        # Compute coherence
        coherence = self.compute_coherence(M, I)
        
        # Compute derivative
        dC_dt = self.compute_dC_dt(M, I)
        
        # Euler integration step
        self.C = self.C + dC_dt * self.dt
        
        # Update memory bank (shift and add new state)
        self.memory_bank = np.roll(self.memory_bank, 1, axis=0)
        self.memory_bank[0] = self.C
        
        # Update future bank (shift and predict)
        self.future_bank = np.roll(self.future_bank, -1, axis=0)
        # Simple prediction: extrapolate from recent trends
        if len(self.history_C) > 1:
            trend = self.history_C[-1] - self.history_C[-2]
            self.future_bank[-1] = self.C + trend
        else:
            self.future_bank[-1] = self.C
        
        # Update wavefunction phases (learning from activity)
        self.psi_past_phase = np.angle(self.C.sum()) + np.linspace(0, 2*np.pi, self.memory_window)
        self.psi_future_phase = np.angle(self.C.sum()) + np.linspace(0, 2*np.pi, self.future_window)
        
        # Record history
        self.history_C.append(self.C.copy())
        self.history_M.append(M)
        self.history_I.append(I)
        self.history_coherence.append(coherence)
        self.history_time.append(len(self.history_C) * self.dt)
        
        return ResonanceState(
            C=self.C.copy(),
            M=M,
            I=I,
            time=len(self.history_C) * self.dt
        )
    
    def run_simulation(self, n_steps: int) -> None:
        """Run n_steps of the simulation"""
        for _ in range(n_steps):
            self.step()
    
    # ============================================================================
    # SECTION 5: LEARNING - KERNEL ADAPTATION
    # ============================================================================
    
    def objective_function(self, kernels_flat: np.ndarray, target_coherence: float = 0.8) -> float:
        """
        Loss function for training kernels.
        Goal: maximize coherence towards target value while maintaining stability.
        """
        # Unfold kernels
        g_kernel_new = kernels_flat[:self.memory_window * self.n_neurons].reshape(
            self.memory_window, self.n_neurons)
        f_kernel_new = kernels_flat[self.memory_window * self.n_neurons:].reshape(
            self.future_window, self.n_neurons)
        
        # Temporarily replace kernels
        g_orig = self.g_kernel.copy()
        f_orig = self.f_kernel.copy()
        self.g_kernel = g_kernel_new
        self.f_kernel = f_kernel_new
        
        # Run short simulation
        coherences = []
        for _ in range(20):
            state = self.step()
            coherences.append(self.history_coherence[-1])
        
        # Restore original kernels
        self.g_kernel = g_orig
        self.f_kernel = f_orig
        
        # Loss: deviation from target coherence + stability penalty
        mean_coherence = np.mean(coherences)
        coherence_loss = (mean_coherence - target_coherence) ** 2
        stability_loss = np.std(coherences) * 0.1  # Penalize oscillations
        
        return coherence_loss + stability_loss
    
    def train_kernels(self, target_coherence: float = 0.8, n_iterations: int = 5) -> None:
        """
        Train coupling kernels to achieve target coherence.
        Uses gradient-free optimization.
        """
        print(f"Training kernels for target coherence: {target_coherence}")
        
        # Flatten kernels for optimization
        initial_kernels = np.concatenate([
            self.g_kernel.flatten(),
            self.f_kernel.flatten()
        ])
        
        # Optimize
        result = minimize(
            lambda x: self.objective_function(x, target_coherence),
            initial_kernels,
            method='Nelder-Mead',
            options={'maxiter': n_iterations, 'xatol': 1e-3}
        )
        
        # Update kernels with optimized values
        g_kernel_new = result.x[:self.memory_window * self.n_neurons].reshape(
            self.memory_window, self.n_neurons)
        f_kernel_new = result.x[self.memory_window * self.n_neurons:].reshape(
            self.future_window, self.n_neurons)
        
        self.g_kernel = g_kernel_new
        self.f_kernel = f_kernel_new
        
        print(f"Training completed. Final loss: {result.fun:.6f}")
    
    # ============================================================================
    # SECTION 6: VISUALIZATION
    # ============================================================================
    
    def plot_state_evolution(self) -> None:
        """Plot evolution of state dimensions"""
        if not self.history_C:
            print("No simulation history. Run simulation first.")
            return
        
        C_history = np.array(self.history_C)
        time = self.history_time
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        
        # Plot first 4 neurons
        for idx in range(min(4, self.n_neurons)):
            ax = axes[idx // 2, idx % 2]
            ax.plot(time, C_history[:, idx], linewidth=2, label=f'Neuron {idx}')
            ax.set_xlabel('Time')
            ax.set_ylabel(f'C_{idx}')
            ax.set_title(f'State Dimension {idx}')
            ax.grid(True, alpha=0.3)
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(
            r'plot_state_evolution.png',
            dpi=150, bbox_inches='tight'
        )
        print("✓ Saved: plot_state_evolution.png")
        plt.close()
    
    def plot_resonance_dynamics(self) -> None:
        """Plot memory and intuitive resonances"""
        if not self.history_M:
            print("No simulation history. Run simulation first.")
            return
        
        M_mag = [np.abs(m) for m in self.history_M]
        I_mag = [np.abs(i) for i in self.history_I]
        M_phase = [np.angle(m) for m in self.history_M]
        I_phase = [np.angle(i) for i in self.history_I]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        
        # Magnitude of memory resonance
        axes[0, 0].plot(self.history_time, M_mag, 'b-', linewidth=2, label='|M(t)|')
        axes[0, 0].set_ylabel('Magnitude')
        axes[0, 0].set_title('Memory Resonance Magnitude')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Phase of memory resonance
        axes[0, 1].plot(self.history_time, M_phase, 'b-', linewidth=2, label='∠M(t)')
        axes[0, 1].set_ylabel('Phase (rad)')
        axes[0, 1].set_title('Memory Resonance Phase')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Magnitude of intuitive anticipation
        axes[1, 0].plot(self.history_time, I_mag, 'r-', linewidth=2, label='|I(t)|')
        axes[1, 0].set_ylabel('Magnitude')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_title('Intuitive Anticipation Magnitude')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # Phase of intuitive anticipation
        axes[1, 1].plot(self.history_time, I_phase, 'r-', linewidth=2, label='∠I(t)')
        axes[1, 1].set_ylabel('Phase (rad)')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_title('Intuitive Anticipation Phase')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(
            r'plot_resonance_dynamics.png',
            dpi=150, bbox_inches='tight'
        )
        print("✓ Saved: plot_resonance_dynamics.png")
        plt.close()
    
    def plot_coherence_metrics(self) -> None:
        """Plot coherence metrics: coherence, memory strength, anticipation clarity"""
        if not self.history_coherence:
            print("No simulation history. Run simulation first.")
            return
        
        M_strength = [np.abs(m) for m in self.history_M]
        I_clarity = [np.abs(i) for i in self.history_I]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(self.history_time, self.history_coherence, 'g-', linewidth=2.5, 
                label='Coherence A(t)')
        ax.plot(self.history_time, M_strength, 'b--', linewidth=2, alpha=0.7,
                label='Memory Strength |M(t)|')
        ax.plot(self.history_time, I_clarity, 'r--', linewidth=2, alpha=0.7,
                label='Anticipation Clarity |I(t)|')
        
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Magnitude / Coherence', fontsize=12)
        ax.set_title('Coherence Metrics: Memory and Anticipation Alignment', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(
            r'plot_coherence_metrics.png',
            dpi=150, bbox_inches='tight'
        )
        print("✓ Saved: plot_coherence_metrics.png")
        plt.close()
    
    def plot_phase_space(self) -> None:
        """Plot phase space projection of system state"""
        if len(self.history_C) < 2:
            print("Not enough simulation history. Run simulation first.")
            return
        
        C_history = np.array(self.history_C)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 2D projection: C_0 vs C_1
        axes[0].plot(C_history[:, 0], C_history[:, 1], 'b-', alpha=0.6, linewidth=1)
        axes[0].scatter(C_history[0, 0], C_history[0, 1], c='green', s=100, label='Start', zorder=5)
        axes[0].scatter(C_history[-1, 0], C_history[-1, 1], c='red', s=100, label='End', zorder=5)
        axes[0].set_xlabel('C_0')
        axes[0].set_ylabel('C_1')
        axes[0].set_title('Phase Space: C_0 vs C_1')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # 3D-like: C_0 vs C_1 colored by coherence
        scatter = axes[1].scatter(C_history[:, 0], C_history[:, 1], 
                                   c=self.history_coherence, cmap='viridis', s=30)
        axes[1].set_xlabel('C_0')
        axes[1].set_ylabel('C_1')
        axes[1].set_title('Phase Space colored by Coherence')
        cbar = plt.colorbar(scatter, ax=axes[1])
        cbar.set_label('Coherence A(t)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(
            r'plot_phase_space.png',
            dpi=150, bbox_inches='tight'
        )
        print("✓ Saved: plot_phase_space.png")
        plt.close()
    
    def plot_all_visualizations(self) -> None:
        """Generate all visualization plots"""
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        self.plot_state_evolution()
        self.plot_resonance_dynamics()
        self.plot_coherence_metrics()
        self.plot_phase_space()
        print("="*60)
    
    # ============================================================================
    # SECTION 7: ANALYSIS AND REPORTING
    # ============================================================================
    
    def print_summary(self) -> None:
        """Print summary statistics of the simulation"""
        if not self.history_coherence:
            print("No simulation data available.")
            return
        
        print("\n" + "="*70)
        print("TIME-SYMMETRIC RESONANCE MODEL - SIMULATION SUMMARY")
        print("="*70)
        
        print(f"\nModel Configuration:")
        print(f"  • State dimension: {self.n_neurons}")
        print(f"  • Memory window: {self.memory_window} steps")
        print(f"  • Future window: {self.future_window} steps")
        print(f"  • Time step (dt): {self.dt}")
        print(f"  • Total simulation time: {self.history_time[-1]:.2f}")
        print(f"  • Total steps: {len(self.history_C)}")
        
        print(f"\nCoupling Constants:")
        print(f"  • λ₁ (Memory): {self.lambda_1}")
        print(f"  • λ₂ (Future): {self.lambda_2}")
        print(f"  • λ₃ (Homeostatic): {self.lambda_3}")
        
        M_strengths = [np.abs(m) for m in self.history_M]
        I_clarities = [np.abs(i) for i in self.history_I]
        
        print(f"\nMemory Resonance Statistics:")
        print(f"  • Mean magnitude: {np.mean(M_strengths):.4f}")
        print(f"  • Max magnitude: {np.max(M_strengths):.4f}")
        print(f"  • Std deviation: {np.std(M_strengths):.4f}")
        
        print(f"\nIntuitive Anticipation Statistics:")
        print(f"  • Mean magnitude: {np.mean(I_clarities):.4f}")
        print(f"  • Max magnitude: {np.max(I_clarities):.4f}")
        print(f"  • Std deviation: {np.std(I_clarities):.4f}")
        
        print(f"\nCoherence Statistics:")
        print(f"  • Mean coherence: {np.mean(self.history_coherence):.4f}")
        print(f"  • Max coherence: {np.max(self.history_coherence):.4f}")
        print(f"  • Min coherence: {np.min(self.history_coherence):.4f}")
        print(f"  • Final coherence: {self.history_coherence[-1]:.4f}")
        
        # Interpret coherence states
        high_coherence = sum(1 for c in self.history_coherence if c > 0.7)
        low_coherence = sum(1 for c in self.history_coherence if c < 0.3)
        
        print(f"\nCoherence Distribution:")
        print(f"  • High coherence (>0.7): {high_coherence} steps ({100*high_coherence/len(self.history_coherence):.1f}%)")
        print(f"  • Low coherence (<0.3): {low_coherence} steps ({100*low_coherence/len(self.history_coherence):.1f}%)")
        
        print(f"\nPhysical Interpretation:")
        print(f"  ✓ High coherence = Aligned memory & anticipation → Clear decisions")
        print(f"  ✓ Low coherence = Conflicting memory & anticipation → Indecision")
        
        print("="*70 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + "  TIME-SYMMETRIC RESONANCE MODEL (V1 REFERENCE)".center(68) + "█")
    print("█" + "  Implementation with Learning & Visualization".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    # ========================================================================
    # PHASE 1: Initialize model
    # ========================================================================
    print("\n[PHASE 1] Initializing model...")
    model = TimeSymmetricResonanceModel(
        n_neurons=10,
        memory_window=50,
        future_window=50,
        dt=0.01
    )
    print("✓ Model initialized")
    
    # ========================================================================
    # PHASE 2: Run baseline simulation
    # ========================================================================
    print("\n[PHASE 2] Running baseline simulation (500 steps)...")
    model.run_simulation(500)
    model.print_summary()
    
    # ========================================================================
    # PHASE 3: Train kernels for higher coherence
    # ========================================================================
    print("\n[PHASE 3] Training coupling kernels...")
    print("-" * 70)
    model.train_kernels(target_coherence=0.75, n_iterations=10)
    print("-" * 70)
    
    # Reset history and run with trained kernels
    model.history_C = []
    model.history_M = []
    model.history_I = []
    model.history_coherence = []
    model.history_time = []
    
    print("\nRunning simulation with trained kernels (500 steps)...")
    model.run_simulation(500)
    model.print_summary()
    
    # ========================================================================
    # PHASE 4: Generate visualizations
    # ========================================================================
    print("\n[PHASE 4] Generating visualizations...")
    model.plot_all_visualizations()
    
    print("\n" + "█"*70)
    print("█" + "SIMULATION COMPLETED SUCCESSFULLY".center(68) + "█")
    print("█"*70)
    print("\nOutput files generated:")
    print("  • plot_state_evolution.png")
    print("  • plot_resonance_dynamics.png")
    print("  • plot_coherence_metrics.png")
    print("  • plot_phase_space.png")
    print("\n" + "█"*70 + "\n")
