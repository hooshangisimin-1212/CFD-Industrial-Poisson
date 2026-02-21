
# src/mesh.py

import numpy as np

def create_mesh(nx, ny):

    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)

    dx = x[1] - x[0]
    dy = y[1] - y[0]

    return x, y, dx, dy