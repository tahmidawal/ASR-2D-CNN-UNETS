"""
Diagnose the FEM convergence issue
"""

import numpy as np
from utils.fem_solver import solve_poisson_fem_2d
from utils.poisson2d_solver import analytical_solution_2d_poisson_sine, create_2d_grid

print("=" * 80)
print("DIAGNOSING FEM BUG")
print("=" * 80)

# Test simple case
k, l = 2, 3
resolution = 64

# Create grid
x, y = create_2d_grid(resolution)

# Source term: f(x,y) = sin(2πkx)sin(2πly)
source = np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y)

# Analytical solution for -∇²u = f
analytical = analytical_solution_2d_poisson_sine(x, y, k, l)

# FEM solution
fem = solve_poisson_fem_2d(source, resolution)

print(f"\nTest case: k={k}, l={l}, resolution={resolution}×{resolution}")
print(f"\nSource statistics:")
print(f"  min: {source.min():.6f}")
print(f"  max: {source.max():.6f}")
print(f"  mean: {source.mean():.6f}")

print(f"\nAnalytical solution statistics:")
print(f"  min: {analytical.min():.6f}")
print(f"  max: {analytical.max():.6f}")
print(f"  mean: {analytical.mean():.6f}")

print(f"\nFEM solution statistics:")
print(f"  min: {fem.min():.6f}")
print(f"  max: {fem.max():.6f}")
print(f"  mean: {fem.mean():.6f}")

# Check sign
print(f"\n" + "=" * 80)
print("SIGN CHECK")
print("=" * 80)

# Correlation
correlation = np.corrcoef(fem.ravel(), analytical.ravel())[0, 1]
print(f"\nCorrelation(FEM, Analytical): {correlation:.6f}")

# Check if negated
correlation_neg = np.corrcoef(fem.ravel(), -analytical.ravel())[0, 1]
print(f"Correlation(FEM, -Analytical): {correlation_neg:.6f}")

# Error metrics
error = fem - analytical
error_neg = fem - (-analytical)

mse = np.mean(error**2)
mse_neg = np.mean(error_neg**2)

print(f"\nMSE(FEM, Analytical): {mse:.4e}")
print(f"MSE(FEM, -Analytical): {mse_neg:.4e}")

if correlation < -0.9:
    print("\n" + "!" * 80)
    print("BUG CONFIRMED: FEM solution has OPPOSITE SIGN to analytical solution!")
    print("!" * 80)
    print("\nThe FEM solver is solving: ∇²u = f")
    print("But analytical solution is for: -∇²u = f")
    print("\nFix: Need to either:")
    print("  1. Negate the stiffness matrix K → -K")
    print("  2. OR negate the source term F → -F")
    print("  3. OR negate the solution u → -u")
elif correlation > 0.9:
    print("\n✓ Sign is correct")

    # Check scaling
    ratio = np.mean(fem[fem != 0] / analytical[analytical != 0])
    print(f"\nScaling ratio: {ratio:.6f}")

    if abs(ratio - 1.0) > 0.01:
        print(f"\n⚠ Warning: Solutions differ by scaling factor {ratio:.3f}")
else:
    print(f"\n⚠ Unclear relationship (correlation={correlation:.3f})")

# Check at a specific point (should be max)
max_idx = np.unravel_index(np.argmax(np.abs(analytical)), analytical.shape)
print(f"\nAt maximum point {max_idx}:")
print(f"  Source: {source[max_idx]:.6f}")
print(f"  Analytical: {analytical[max_idx]:.6f}")
print(f"  FEM: {fem[max_idx]:.6f}")
print(f"  Ratio: {fem[max_idx] / analytical[max_idx]:.6f}")

print("\n" + "=" * 80)