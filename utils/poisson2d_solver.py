"""
2D Poisson Problem Analytical Solutions for Super-Resolution

Solves the 2D Poisson equation with Dirichlet boundary conditions:
    -∇²u = -∂²u/∂x² - ∂²u/∂y² = f(x,y)  on (x,y) ∈ [0, 1]×[0, 1]
    u(x,y) = 0 on the boundary

For sinusoidal source terms, analytical solutions exist.
"""

import numpy as np
import torch


def analytical_solution_2d_poisson_sine(x, y, k, l):
    """
    Analytical solution to -∇²u = sin(2πkx)sin(2πly) with u=0 on boundary

    Args:
        x: (H, W) or (N,) array of x positions in [0, 1]
        y: (H, W) or (N,) array of y positions in [0, 1]
        k: frequency parameter in x direction (integer >= 1)
        l: frequency parameter in y direction (integer >= 1)

    Returns:
        u: solution values at (x, y)
    """
    # Solution: u(x,y) = sin(2πkx)sin(2πly) / (4π²(k² + l²))
    return np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y) / (4 * np.pi**2 * (k**2 + l**2))


def generate_single_mode_2d(x, y, k, l):
    """
    Generate single sine mode source term and solution

    Args:
        x: (H, W) meshgrid of x positions
        y: (H, W) meshgrid of y positions
        k: frequency in x direction
        l: frequency in y direction

    Returns:
        f: (H, W) source term
        u: (H, W) solution
    """
    f = np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y)
    u = analytical_solution_2d_poisson_sine(x, y, k, l)
    return f, u


def generate_superposition_2d(x, y, frequencies, coefficients):
    """
    Generate superposition of multiple 2D sine modes

    Args:
        x: (H, W) meshgrid of x positions
        y: (H, W) meshgrid of y positions
        frequencies: list of (k, l) tuples
        coefficients: list of coefficients for each mode

    Returns:
        f: (H, W) source term (sum of weighted sines)
        u: (H, W) solution (sum of weighted analytical solutions)
    """
    f = np.zeros_like(x)
    u = np.zeros_like(x)

    for (k, l), coeff in zip(frequencies, coefficients):
        f += coeff * np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y)
        u += coeff * analytical_solution_2d_poisson_sine(x, y, k, l)

    return f, u


def create_2d_grid(resolution):
    """
    Create 2D spatial grid for given resolution

    Args:
        resolution: int or (H, W) tuple

    Returns:
        x: (H, W) meshgrid of x positions
        y: (H, W) meshgrid of y positions
    """
    if isinstance(resolution, int):
        H = W = resolution
    else:
        H, W = resolution

    # Create 1D coordinate arrays
    x_1d = np.linspace(0, 1, W, dtype=np.float32)
    y_1d = np.linspace(0, 1, H, dtype=np.float32)

    # Create 2D meshgrid
    x, y = np.meshgrid(x_1d, y_1d, indexing='xy')

    return x, y


def generate_random_sample_2d(resolution, freq_range=(1, 10), sample_type='random', seed=None):
    """
    Generate a random 2D Poisson problem sample

    Args:
        resolution: int or (H, W) tuple for grid resolution
        freq_range: (min_freq, max_freq) for frequency sampling
        sample_type: 'single', 'pair', 'superposition', or 'random'
        seed: random seed for reproducibility

    Returns:
        source: (1, H, W) source term
        solution: (1, H, W) analytical solution
        metadata: dict with generation details
    """
    if seed is not None:
        np.random.seed(seed)

    x, y = create_2d_grid(resolution)
    min_freq, max_freq = freq_range

    # Choose sample type
    if sample_type == 'random':
        sample_type = np.random.choice(['single', 'pair', 'superposition'])

    if sample_type == 'single':
        # Single 2D sine mode
        k = np.random.randint(min_freq, max_freq + 1)
        l = np.random.randint(min_freq, max_freq + 1)
        f, u = generate_single_mode_2d(x, y, k, l)
        metadata = {
            'type': 'single',
            'frequencies': [(int(k), int(l))],
            'coefficients': [1.0]
        }

    elif sample_type == 'pair':
        # Two 2D sine modes
        k1 = np.random.randint(min_freq, max_freq + 1)
        l1 = np.random.randint(min_freq, max_freq + 1)
        k2 = np.random.randint(min_freq, max_freq + 1)
        l2 = np.random.randint(min_freq, max_freq + 1)

        # Ensure different modes
        while (k2, l2) == (k1, l1):
            k2 = np.random.randint(min_freq, max_freq + 1)
            l2 = np.random.randint(min_freq, max_freq + 1)

        # Random coefficients
        c1 = np.random.uniform(-1, 1)
        c2 = np.random.uniform(-1, 1)

        frequencies = [(k1, l1), (k2, l2)]
        coefficients = [c1, c2]
        f, u = generate_superposition_2d(x, y, frequencies, coefficients)

        metadata = {
            'type': 'pair',
            'frequencies': [(int(k), int(l)) for k, l in frequencies],
            'coefficients': [float(c) for c in coefficients]
        }

    elif sample_type == 'superposition':
        # 3-5 modes
        num_modes = np.random.randint(3, 6)
        frequencies = []
        coefficients = []

        for _ in range(num_modes):
            k = np.random.randint(min_freq, max_freq + 1)
            l = np.random.randint(min_freq, max_freq + 1)
            c = np.random.uniform(-1, 1)
            frequencies.append((k, l))
            coefficients.append(c)

        f, u = generate_superposition_2d(x, y, frequencies, coefficients)

        metadata = {
            'type': 'superposition',
            'num_modes': num_modes,
            'frequencies': [(int(k), int(l)) for k, l in frequencies],
            'coefficients': [float(c) for c in coefficients]
        }

    # Add channel dimension (1, H, W)
    source = f[np.newaxis, :, :].astype(np.float32)
    solution = u[np.newaxis, :, :].astype(np.float32)

    metadata['resolution'] = resolution if isinstance(resolution, tuple) else (resolution, resolution)

    return source, solution, metadata


def verify_analytical_solution_2d():
    """
    Verify 2D analytical solution by computing Laplacian numerically
    """
    print("\n=== Verifying 2D Analytical Solution ===")

    # Test case: k=3, l=4, N=128
    N = 128
    k, l = 3, 4
    x, y = create_2d_grid(N)
    dx = dy = 1.0 / (N - 1)

    # Analytical solution and source
    u = analytical_solution_2d_poisson_sine(x, y, k, l)
    f = np.sin(2 * np.pi * k * x) * np.sin(2 * np.pi * l * y)

    # Compute -∇²u using finite differences
    # Laplacian: ∇²u = ∂²u/∂x² + ∂²u/∂y²
    # Central difference: ∂²u/∂x² ≈ (u[i+1,j] - 2*u[i,j] + u[i-1,j]) / dx²
    laplacian = np.zeros_like(u)

    # Interior points
    laplacian[1:-1, 1:-1] = (
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dx**2 +  # ∂²u/∂x²
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dy**2    # ∂²u/∂y²
    )

    # Check boundary conditions
    boundary_max = max(
        np.max(np.abs(u[0, :])), np.max(np.abs(u[-1, :])),
        np.max(np.abs(u[:, 0])), np.max(np.abs(u[:, -1]))
    )

    # Check -∇²u ≈ f (excluding boundaries)
    residual = -laplacian[1:-1, 1:-1] - f[1:-1, 1:-1]
    max_error = np.max(np.abs(residual))
    mean_error = np.mean(np.abs(residual))

    print(f"Mode: k={k}, l={l}, Resolution: {N}×{N}")
    print(f"dx=dy={dx:.6f}")
    print(f"Max |residual|: {max_error:.2e}")
    print(f"Mean |residual|: {mean_error:.2e}")
    print(f"Max boundary value: {boundary_max:.2e}")

    # For dx ~ 8e-3, expect truncation error ~ 1e-4
    threshold = 1e-3

    if max_error < threshold and boundary_max < 1e-10:
        print(f"✓ 2D Analytical solution verified! (error < {threshold:.1e})")
        return True
    else:
        print(f"✗ Warning: Large residual or boundary values detected")
        return False


if __name__ == "__main__":
    # Verify analytical solution
    verify_analytical_solution_2d()

    # Generate and display a sample
    print("\n=== Generating Sample 2D Poisson Problem ===")
    source, solution, metadata = generate_random_sample_2d(
        resolution=64,
        freq_range=(1, 5),
        sample_type='pair',
        seed=42
    )

    print(f"Sample type: {metadata['type']}")
    print(f"Frequencies: {metadata['frequencies']}")
    print(f"Coefficients: {metadata['coefficients']}")
    print(f"Source shape: {source.shape}")
    print(f"Solution shape: {solution.shape}")
    print(f"Source range: [{source.min():.3f}, {source.max():.3f}]")
    print(f"Solution range: [{solution.min():.6f}, {solution.max():.6f}]")