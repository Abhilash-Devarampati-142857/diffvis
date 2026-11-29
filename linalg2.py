import matplotlib
matplotlib.use("TkAgg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from diffvis.linalg_viz import plot_eigen_2d

# Symmetric matrix: eigenvectors along [1, 1] (lambda = 3) and [1, -1] (lambda = 1)
A = np.array([
    [2.0, 1.0],
    [1.0, 2.0],
])

plt.ioff()
plot_eigen_2d(
    A,
    dim="2d",
    color_mode="Neon",
    toggle_button=True,
    show=True,
)

