
import numpy as np
import matplotlib.pyplot as plt
import time

# ==========================
# GRID SETTINGS
# ==========================
nx = 50
ny = 50
max_iter = 5000
tol = 1e-6

# ==========================
# INITIAL FIELD
# ==========================
phi = np.zeros((nx, ny))

# Boundary conditions
y = np.linspace(0, 1, ny)
phi[-1, :] = np.sin(np.pi * y)   # x = 1 boundary

# ==========================
# JACOBI (VECTORIZED)
# ==========================
def jacobi(phi, max_iter, tol):
    residuals = []
    phi_new = phi.copy()

    for it in range(max_iter):

        phi_new[1:-1, 1:-1] = 0.25 * (
            phi[2:, 1:-1] +
            phi[:-2, 1:-1] +
            phi[1:-1, 2:] +
            phi[1:-1, :-2]
        )

        res = np.linalg.norm(phi_new - phi)
        residuals.append(res)

        if res < tol:
            break

        phi[:] = phi_new[:]

    return phi, residuals

# ==========================
# RUN SOLVER
# ==========================
start = time.time()
phi_jacobi, residuals = jacobi(phi.copy(), max_iter, tol)
end = time.time()

print("Jacobi (Vectorized)")
print("Iterations:", len(residuals))
print("Time:", round(end - start, 4), "sec")

# ==========================
# VALIDATION WITH ANALYTICAL SOLUTION
# ==========================
x = np.linspace(0, 1, nx)
y = np.linspace(0, 1, ny)
X, Y = np.meshgrid(x, y, indexing='ij')

phi_exact = (np.sinh(np.pi * X) / np.sinh(np.pi)) * np.sin(np.pi * Y)

error = np.abs(phi_jacobi - phi_exact)
L2_error = np.linalg.norm(error)

print("\nValidation Results")
print("L2 Error:", L2_error)

# ==========================
# PLOT RESULTS
# ==========================
plt.figure()
plt.semilogy(residuals)
plt.xlabel("Iteration")
plt.ylabel("Residual")
plt.title("Residual Convergence (Jacobi)")
plt.grid()
plt.show()

plt.figure()
plt.contourf(X, Y, phi_jacobi, 50)
plt.colorbar()
plt.title("Numerical Solution")
plt.show()

plt.figure()
plt.contourf(X, Y, phi_exact, 50)
plt.colorbar()
plt.title("Analytical Solution")
plt.show()

plt.figure()
plt.contourf(X, Y, error, 50)
plt.colorbar()
plt.title("Error Distribution")
plt.show()