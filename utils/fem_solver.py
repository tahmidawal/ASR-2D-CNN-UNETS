"""
2D Finite Element Method Solver for Poisson Equation

Used for comparing super-resolution results against FEM accuracy.
Implements P1 (linear) finite elements on triangular mesh.
"""

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import torch


def create_2d_fem_mesh(resolution):
    """
    Create a uniform triangular mesh for 2D FEM

    Args:
        resolution: number of points in each direction

    Returns:
        nodes: (N_nodes, 2) array of node coordinates
        elements: (N_elements, 3) array of element connectivity
        boundary_nodes: indices of boundary nodes
    """
    if isinstance(resolution, int):
        nx = ny = resolution
    else:
        ny, nx = resolution

    # Create nodes
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    xx, yy = np.meshgrid(x, y, indexing='xy')

    nodes = np.column_stack([xx.ravel(), yy.ravel()])

    # Create elements (two triangles per square)
    elements = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            # Node indices for this square
            n00 = j * nx + i
            n10 = j * nx + i + 1
            n01 = (j + 1) * nx + i
            n11 = (j + 1) * nx + i + 1

            # Lower triangle
            elements.append([n00, n10, n01])
            # Upper triangle
            elements.append([n10, n11, n01])

    elements = np.array(elements, dtype=int)

    # Identify boundary nodes
    boundary_nodes = []
    for idx, (x, y) in enumerate(nodes):
        if np.abs(x) < 1e-10 or np.abs(x - 1) < 1e-10 or \
           np.abs(y) < 1e-10 or np.abs(y - 1) < 1e-10:
            boundary_nodes.append(idx)

    boundary_nodes = np.array(boundary_nodes, dtype=int)

    return nodes, elements, boundary_nodes


def assemble_fem_2d(nodes, elements):
    """
    Assemble FEM stiffness and mass matrices for 2D Poisson

    Args:
        nodes: (N_nodes, 2) array of node coordinates
        elements: (N_elements, 3) array of element connectivity

    Returns:
        K: stiffness matrix (sparse)
        M: mass matrix (sparse)
    """
    n_nodes = len(nodes)
    n_elements = len(elements)

    # Initialize sparse matrices
    K = lil_matrix((n_nodes, n_nodes))
    M = lil_matrix((n_nodes, n_nodes))

    # Reference element (unit triangle)
    # Quadrature points and weights (3-point rule)
    xi = np.array([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
    w = np.array([1/6, 1/6, 1/6])

    for elem_idx, elem in enumerate(elements):
        # Get element nodes
        x = nodes[elem]

        # Compute Jacobian
        J = np.array([
            [x[1, 0] - x[0, 0], x[2, 0] - x[0, 0]],
            [x[1, 1] - x[0, 1], x[2, 1] - x[0, 1]]
        ])

        detJ = np.linalg.det(J)
        invJ = np.linalg.inv(J)

        # Shape function gradients in physical coordinates
        grad_N_ref = np.array([
            [-1, -1],  # grad N0 in reference coords
            [1, 0],    # grad N1
            [0, 1]     # grad N2
        ])

        grad_N = grad_N_ref @ invJ.T

        # Element stiffness matrix
        K_elem = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                K_elem[i, j] = detJ * np.dot(grad_N[i], grad_N[j])

        # Element mass matrix (using quadrature)
        M_elem = np.zeros((3, 3))
        for q in range(len(w)):
            # Shape functions at quadrature point
            N = np.array([
                1 - xi[q, 0] - xi[q, 1],
                xi[q, 0],
                xi[q, 1]
            ])

            for i in range(3):
                for j in range(3):
                    M_elem[i, j] += w[q] * N[i] * N[j] * detJ

        # Assemble into global matrices
        for i in range(3):
            for j in range(3):
                K[elem[i], elem[j]] += K_elem[i, j]
                M[elem[i], elem[j]] += M_elem[i, j]

    return csr_matrix(K), csr_matrix(M)


def solve_poisson_fem_2d(source, resolution):
    """
    Solve 2D Poisson equation using FEM

    Args:
        source: (H, W) array of source term values
        resolution: grid resolution

    Returns:
        solution: (H, W) FEM solution
    """
    # Create mesh
    nodes, elements, boundary_nodes = create_2d_fem_mesh(resolution)

    # Assemble matrices
    K, M = assemble_fem_2d(nodes, elements)

    # Flatten source to match node ordering
    source_flat = source.ravel()

    # Right-hand side
    F = M @ source_flat

    # Apply boundary conditions (u = 0 on boundary)
    # Create interior node mask
    interior_mask = np.ones(len(nodes), dtype=bool)
    interior_mask[boundary_nodes] = False
    interior_indices = np.where(interior_mask)[0]

    # Extract interior system
    K_int = K[interior_indices][:, interior_indices]
    F_int = F[interior_indices]

    # Solve
    u_int = spsolve(K_int, F_int)

    # Reconstruct full solution
    u_full = np.zeros(len(nodes))
    u_full[interior_indices] = u_int

    # Reshape to grid
    if isinstance(resolution, int):
        H = W = resolution
    else:
        H, W = resolution

    solution = u_full.reshape(H, W)

    return solution


def compute_fem_error(predicted, source, resolution):
    """
    Compute error between predicted solution and FEM solution

    Args:
        predicted: (B, 1, H, W) or (H, W) predicted solution
        source: (B, 1, H, W) or (H, W) source term
        resolution: grid resolution

    Returns:
        fem_errors: dict containing various error metrics
    """
    # Handle tensor inputs
    if torch.is_tensor(predicted):
        predicted = predicted.cpu().numpy()
    if torch.is_tensor(source):
        source = source.cpu().numpy()

    # Handle batch dimension
    if predicted.ndim == 4:
        batch_size = predicted.shape[0]
        errors = {
            'mse': [],
            'mae': [],
            'l_inf': [],
            'relative_l2': []
        }

        for i in range(batch_size):
            pred_i = predicted[i, 0]
            source_i = source[i, 0]

            # Compute FEM solution
            fem_solution = solve_poisson_fem_2d(source_i, resolution)

            # Compute errors
            diff = pred_i - fem_solution
            errors['mse'].append(np.mean(diff**2))
            errors['mae'].append(np.mean(np.abs(diff)))
            errors['l_inf'].append(np.max(np.abs(diff)))

            l2_error = np.linalg.norm(diff.ravel())
            l2_norm = np.linalg.norm(fem_solution.ravel())
            errors['relative_l2'].append(l2_error / (l2_norm + 1e-10))

        # Average over batch
        for key in errors:
            errors[key] = np.mean(errors[key])

    else:
        # Single sample
        if predicted.ndim == 3:
            predicted = predicted[0]
        if source.ndim == 3:
            source = source[0]

        # Compute FEM solution
        fem_solution = solve_poisson_fem_2d(source, resolution)

        # Compute errors
        diff = predicted - fem_solution
        errors = {
            'mse': np.mean(diff**2),
            'mae': np.mean(np.abs(diff)),
            'l_inf': np.max(np.abs(diff)),
            'relative_l2': np.linalg.norm(diff.ravel()) / (np.linalg.norm(fem_solution.ravel()) + 1e-10)
        }

    return errors


def verify_fem_accuracy_2d():
    """
    Verify FEM implementation against analytical solution
    """
    print("\n=== Verifying 2D FEM Accuracy ===")

    # Test parameters
    resolution = 64
    k, l = 2, 3  # Frequency parameters

    # Create grid
    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)
    xx, yy = np.meshgrid(x, y, indexing='xy')

    # Source term
    source = np.sin(2 * np.pi * k * xx) * np.sin(2 * np.pi * l * yy)

    # Analytical solution
    from .poisson2d_solver import analytical_solution_2d_poisson_sine
    analytical = analytical_solution_2d_poisson_sine(xx, yy, k, l)

    # FEM solution
    fem = solve_poisson_fem_2d(source, resolution)

    # Compute errors
    error = fem - analytical
    mse = np.mean(error**2)
    l_inf = np.max(np.abs(error))

    print(f"Resolution: {resolution}x{resolution}")
    print(f"Frequencies: k={k}, l={l}")
    print(f"MSE (FEM vs Analytical): {mse:.2e}")
    print(f"L∞ (FEM vs Analytical): {l_inf:.2e}")

    # Expected accuracy for FEM
    h = 1.0 / (resolution - 1)
    expected_error = h**2  # O(h²) convergence

    print(f"Expected error order: {expected_error:.2e}")

    if l_inf < 10 * expected_error:
        print("✓ FEM implementation verified!")
        return True
    else:
        print("✗ FEM accuracy not as expected")
        return False


if __name__ == "__main__":
    verify_fem_accuracy_2d()