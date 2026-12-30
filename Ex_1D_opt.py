"""Run two one-dimensional Bayesian optimization examples."""
import matplotlib.pyplot as plt
import numpy as np

from GP_opt_1D import GP_opt_1D

# Define a nonlinear function with multiple local minima.
def fnc(t):
    return np.sin(2 * t) + 0.1 * t**2

# Run Bayesian optimization on this function using the default beta.
xy, par_est = GP_opt_1D(fnc, [-5, 5], 4, plotF=1)

# Run Bayesian optimization on this function with a larger beta.
xy, par_est = GP_opt_1D(fnc, [-5, 5], 4, beta=10, plotF=1)