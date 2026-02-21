
# src/poisson_solver.py

import numpy as np
import time


def apply_boundary_conditions(phi):
    # Top boundary = 1
    phi[:, -1] = 1.0

    # Other boundaries = 0
    phi[:, 0] = 0.0
    phi[0, :] = 0.0
    phi[-1, :] = 0.0


def compute_residual(phi, dx, dy):

    nx, ny = phi.shape
    residual = 0.0

    for i in range(1, nx-1):
        for j in range(1, ny-1):

            laplacian = (
                (phi[i+1, j] - 2*phi[i, j] + phi[i-1, j]) / dx**2 +
                (phi[i, j+1] - 2*phi[i, j] + phi[i, j-1]) / dy**2
            )

            residual += laplacian**2

    return np.sqrt(residual)


def solve_poisson(phi, dx, dy,
                  method="jacobi",
                  omega=1.7,
                  max_iter=5000,
                  tol=1e-8):

    nx, ny = phi.shape
    residuals = []

    apply_boundary_conditions(phi)

    start_time = time.time()

    for iteration in range(max_iter):

        phi_old = phi.copy()

        for i in range(1, nx-1):
            for j in range(1, ny-1):

                if method == "jacobi":

                    phi[i, j] = 0.25 * (
                        phi_old[i+1, j] +
                        phi_old[i-1, j] +
                        phi_old[i, j+1] +
                        phi_old[i, j-1]
                    )

                elif method == "gauss-seidel":

                    phi[i, j] = 0.25 * (
                        phi[i+1, j] +
                        phi[i-1, j] +
                        phi[i, j+1] +
                        phi[i, j-1]
                    )

                elif method == "sor":

                    gs_value = 0.25 * (
                        phi[i+1, j] +
                        phi[i-1, j] +
                        phi[i, j+1] +
                        phi[i, j-1]
                    )

                    phi[i, j] = (1 - omega) * phi[i, j] + omega * gs_value

        apply_boundary_conditions(phi)

        residual = compute_residual(phi, dx, dy)
        residuals.append(residual)

        if residual < tol:
            break

    elapsed_time = time.time() - start_time

    return phi, residuals, iteration + 1, elapsed_time