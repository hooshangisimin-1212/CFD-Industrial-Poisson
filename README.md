# 2D Laplace Solver with Analytical Validation

## Overview
This project implements a 2D Laplace equation solver using the finite difference method in Python.

The solver uses a fully vectorized Jacobi iteration scheme and is validated against the analytical solution of the Laplace equation in a square domain.

---

## Mathematical Model

We solve:

∇²φ = 0

on a unit square domain with boundary conditions:

φ(x,0) = 0  
φ(x,1) = 0  
φ(0,y) = 0  
φ(1,y) = sin(πy)

The analytical solution is:

φ(x,y) = (sinh(πx)/sinh(π)) sin(πy)

---

## Numerical Method

- Finite Difference Method (Second Order)
- Vectorized Jacobi Iteration
- L2 Norm Error Calculation
- Residual Convergence Monitoring

---

## Validation

For a 50x50 grid:

L2 Error ≈ 2.37e-3

The numerical solution matches the analytical solution with high accuracy.

---

## Performance

Vectorization reduces runtime significantly compared to loop-based implementations.

Typical runtime (50x50 grid):
~0.4 seconds

---

## Technologies Used

- Python
- NumPy
- Matplotlib

---

## Author


Simin Hooshangi
