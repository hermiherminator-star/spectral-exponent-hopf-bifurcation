"""
Fixpoint Analysis for the Time-Symmetric Resonance Model v2.

Finds equilibria (dC/dt = 0), classifies their stability via
Jacobian eigenvalue analysis, and maps basins of attraction.

Author: Hermann Bauer
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from scipy.optimize import root
from dataclasses import dataclass

from model_v2 import ResonanceModelV2, ModelParameters


# =============================================================================
# FIXPOINT DATA STRUCTURE
# =============================================================================

@dataclass
class Fixpoint:
    """A fixed point C* with its properties."""
    C_star: np.ndarray          # Equilibrium state
    M: complex                  # Memory resonance at C*
    I: complex                  # Anticipation at C*
    A: float                    # Coherence at C*
    jacobian: np.ndarray        # Jacobian matrix at C*
    eigenvalues: np.ndarray     # Eigenvalues of Jacobian
    classification: str         # 'stable_node', 'unstable_node', 'saddle', etc.
    residual_norm: float        # ||dC/dt(C*)|| - should be ~0


# =============================================================================
# JACOBIAN COMPUTATION
# =============================================================================

def compute_jacobian(model: ResonanceModelV2, C: np.ndarray,
                     eps: float = 1e-7) -> np.ndarray:
    """
    Compute the Jacobian matrix J_ij = d(dC_i/dt) / dC_j
    at state C using central finite differences.

    Args:
        model: The resonance model
        C: State vector at which to compute Jacobian
        eps: Finite difference step size
    Returns:
        Jacobian matrix, shape (n_neurons, n_neurons)
    """
    n = model.params.n_neurons
    J = np.zeros((n, n))
    for j in range(n):
        C_plus = C.copy()
        C_minus = C.copy()
        C_plus[j] += eps
        C_minus[j] -= eps
        f_plus = model.compute_dC_dt(C_plus, deterministic=True)
        f_minus = model.compute_dC_dt(C_minus, deterministic=True)
        J[:, j] = (f_plus - f_minus) / (2 * eps)
    return J


# =============================================================================
# FIXPOINT CLASSIFICATION
# =============================================================================

def classify_fixpoint(eigenvalues: np.ndarray) -> str:
    """
    Classify a fixpoint based on its Jacobian eigenvalues.

    Returns one of:
        'stable_node'     - all Re(lambda) < 0, no imaginary parts
        'stable_focus'    - all Re(lambda) < 0, has imaginary parts (spiral-in)
        'unstable_node'   - all Re(lambda) > 0, no imaginary parts
        'unstable_focus'  - all Re(lambda) > 0, has imaginary parts (spiral-out)
        'saddle'          - mixed Re(lambda) signs
        'center'          - all Re(lambda) ~ 0 with imaginary parts
        'degenerate'      - has zero eigenvalue(s)
    """
    real_parts = np.real(eigenvalues)
    imag_parts = np.imag(eigenvalues)
    has_imaginary = np.any(np.abs(imag_parts) > 1e-8)
    has_zero = np.any(np.abs(real_parts) < 1e-8)

    if has_zero:
        if has_imaginary and np.all(np.abs(real_parts) < 1e-6):
            return 'center'
        return 'degenerate'

    all_negative = np.all(real_parts < 0)
    all_positive = np.all(real_parts > 0)

    if all_negative:
        return 'stable_focus' if has_imaginary else 'stable_node'
    elif all_positive:
        return 'unstable_focus' if has_imaginary else 'unstable_node'
    else:
        return 'saddle'


# =============================================================================
# FIXPOINT FINDER
# =============================================================================

def find_fixpoints(model: ResonanceModelV2,
                   n_initial_guesses: int = 100,
                   tol: float = 1e-10,
                   dedup_tol: float = 1e-5) -> List[Fixpoint]:
    """
    Find fixed points where dC/dt = 0 using multiple initial guesses.

    Args:
        model: The resonance model
        n_initial_guesses: Number of random starting points
        tol: Tolerance for root finding
        dedup_tol: Distance below which two fixpoints are considered identical
    Returns:
        List of unique Fixpoint objects
    """
    def vectorfield(C):
        return model.compute_dC_dt(C, deterministic=True)

    fixpoints = []
    n = model.params.n_neurons

    # Try from origin and small perturbations
    initial_guesses = [np.zeros(n)]
    initial_guesses.append(model.C_0.copy())
    for _ in range(n_initial_guesses - 2):
        initial_guesses.append(np.random.randn(n) * 1.0)

    for C0 in initial_guesses:
        try:
            result = root(vectorfield, C0, method='hybr', tol=tol)
            if not result.success:
                continue

            C_star = result.x
            residual = np.linalg.norm(vectorfield(C_star))

            if residual > 1e-6:
                continue

            # Deduplication
            is_duplicate = any(
                np.linalg.norm(fp.C_star - C_star) < dedup_tol
                for fp in fixpoints
            )
            if is_duplicate:
                continue

            # Compute properties
            M = model.compute_memory_resonance(C_star)
            I = model.compute_intuitive_anticipation(C_star)
            A = model.compute_coherence(M, I)
            J = compute_jacobian(model, C_star)
            eigs = np.linalg.eigvals(J)
            classification = classify_fixpoint(eigs)

            fixpoints.append(Fixpoint(
                C_star=C_star,
                M=M, I=I, A=A,
                jacobian=J,
                eigenvalues=eigs,
                classification=classification,
                residual_norm=residual,
            ))
        except Exception:
            continue

    return fixpoints


# =============================================================================
# BASIN OF ATTRACTION MAPPING (2D projection)
# =============================================================================

def map_basins_2d(model: ResonanceModelV2,
                  fixpoints: List[Fixpoint],
                  dim0: int = 0, dim1: int = 1,
                  range0: Tuple[float, float] = (-2, 2),
                  range1: Tuple[float, float] = (-2, 2),
                  n_grid: int = 50,
                  n_steps: int = 500) -> Dict:
    """
    Map basins of attraction by integrating from a grid of initial conditions.

    Only varies dimensions dim0 and dim1, keeping others at C_0.

    Args:
        model: The resonance model
        fixpoints: List of known fixpoints
        dim0, dim1: Which dimensions to vary
        range0, range1: Value ranges for each dimension
        n_grid: Grid resolution per dimension
        n_steps: Integration steps per initial condition
    Returns:
        Dict with 'basin_map', 'grid0', 'grid1', 'fixpoints'
    """
    grid0 = np.linspace(*range0, n_grid)
    grid1 = np.linspace(*range1, n_grid)
    basin_map = np.full((n_grid, n_grid), -1, dtype=int)
    final_states = np.zeros((n_grid, n_grid, model.params.n_neurons))

    fp_positions = [fp.C_star for fp in fixpoints]

    for i, c0 in enumerate(grid0):
        for j, c1 in enumerate(grid1):
            # Initial condition: C_0 with dim0 and dim1 varied
            C_init = model.C_0.copy()
            C_init[dim0] = c0
            C_init[dim1] = c1

            # Integrate forward (Euler, deterministic)
            C = C_init.copy()
            for _ in range(n_steps):
                dC = model.compute_dC_dt(C, deterministic=True)
                C = C + dC * model.params.dt

            final_states[i, j] = C

            # Assign to nearest fixpoint
            if fp_positions:
                dists = [np.linalg.norm(C - fp) for fp in fp_positions]
                basin_map[i, j] = np.argmin(dists)

    return {
        'basin_map': basin_map,
        'final_states': final_states,
        'grid0': grid0,
        'grid1': grid1,
        'fixpoints': fixpoints,
    }


# =============================================================================
# REPORTING
# =============================================================================

def print_fixpoint_report(fixpoints: List[Fixpoint]):
    """Print a summary of all found fixpoints."""
    print("\n" + "=" * 70)
    print(f"FIXPOINT ANALYSIS REPORT - {len(fixpoints)} fixpoint(s) found")
    print("=" * 70)

    for idx, fp in enumerate(fixpoints):
        print(f"\n--- Fixpoint {idx + 1} ---")
        print(f"  Classification:  {fp.classification}")
        print(f"  ||C*||:          {np.linalg.norm(fp.C_star):.6f}")
        print(f"  ||dC/dt||:       {fp.residual_norm:.2e}")
        print(f"  |M(C*)|:         {abs(fp.M):.6f}")
        print(f"  |I(C*)|:         {abs(fp.I):.6f}")
        print(f"  A(C*):           {fp.A:.6f}")

        eigs = fp.eigenvalues
        max_re = np.max(np.real(eigs))
        min_re = np.min(np.real(eigs))
        has_imag = np.any(np.abs(np.imag(eigs)) > 1e-8)

        print(f"  Eigenvalues:")
        print(f"    Max Re(lambda): {max_re:.6f}")
        print(f"    Min Re(lambda): {min_re:.6f}")
        print(f"    Has imaginary:  {has_imag}")

        if has_imag:
            # Find conjugate pairs
            for e in eigs:
                if abs(np.imag(e)) > 1e-8:
                    freq = abs(np.imag(e)) / (2 * np.pi)
                    period = 1.0 / freq if freq > 1e-10 else float('inf')
                    print(f"    Oscillation: freq={freq:.4f}, period={period:.2f}")
                    break

        print(f"  C* (first 5):    {fp.C_star[:5]}")

    print("\n" + "=" * 70)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("Fixpoint Analysis for Resonance Model v2")
    print("=" * 50)

    params = ModelParameters(n_neurons=5, seed=42)
    model = ResonanceModelV2(params)

    print("\nSearching for fixpoints (100 initial guesses)...")
    fixpoints = find_fixpoints(model, n_initial_guesses=100)
    print_fixpoint_report(fixpoints)

    if fixpoints:
        print("\nMapping basins of attraction (2D projection)...")
        basin_data = map_basins_2d(model, fixpoints, n_grid=30, n_steps=300)
        print(f"  Basin map computed: {basin_data['basin_map'].shape}")

        # Count basin sizes
        for idx, fp in enumerate(fixpoints):
            count = np.sum(basin_data['basin_map'] == idx)
            total = basin_data['basin_map'].size
            print(f"  Fixpoint {idx + 1} ({fp.classification}): "
                  f"{count}/{total} = {100 * count / total:.1f}%")
