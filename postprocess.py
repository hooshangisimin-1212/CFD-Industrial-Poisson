
# src/postprocess.py

import matplotlib.pyplot as plt


def plot_residuals(results):

    plt.figure()

    for r in results:
        plt.semilogy(r["residuals"], label=r["method"])

    plt.xlabel("Iteration")
    plt.ylabel("Residual")
    plt.title("Residual Convergence Comparison")
    plt.legend()
    plt.grid()
    plt.show()
