# -*- coding: utf-8 -*-
"""Gaussian-process optimization routines for a one-dimensional function."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, optimize, special, spatial, stats
from IPython import display
import time
def make_grid(x_bnd, n_init):
    axes = [np.linspace(x_bnd[0][i], x_bnd[1][i], n_init[i]) for i in range(len(n))] # make linspace in each direction
    grids = np.meshgrid(*axes) # make a big grid
    return np.column_stack([g.ravel() for g in grids]) # ugly way to turn it into coordinate pairs (or tuples i guess)


def GP_opt_nD( #n dimensional version
    fnc,
    x_bnd,
    n_init=10,
    beta=3,
    nu=2.5,
    sigma2_eps=1e-4,
    n_it=50,
    plotF=1,
):
    """Optimize a one-dimensional objective using a Gaussian process.

    At each iteration, a Matérn GP is fitted to the evaluated points, and the
    next point minimizes the lower-confidence-bound acquisition function
    ``y_rec - beta * sqrt(y_var)``. Function values are standardized before
    fitting, so ``sigma2_eps`` should be small relative to their unit variance.

    Parameters        (CHANGES DUE TO N DIMENSIONS IN CAPITALS)
    ----------
    fnc : callable
        Objective function to minimize. It must accept a scalar or a NumPy
        array and return the corresponding function values.
    x_bnd : ARRAY OF arrayS of length 2
        LIST OF Lower and upper limits for the search intervalS.
    n_init : int, default=10
        ARRAY OF [Number of initial evaluation points] IN EACH DIMENSION. They are equally spaced over
        ``x_bnd``.
    beta : float, default=3
        Acquisition parameter. Larger values give more weight to predictive
        uncertainty and encourage exploration.
    nu : float, default=2.5
        Fixed smoothness parameter of the Matérn covariance function.
    sigma2_eps : float, default=1e-4
        Fixed nugget variance. Since the function values are standardized,
        compare this with unit variance.
    n_it : int, default=50
        Number of Bayesian optimization iterations after the initial design.
    plotF : int or bool, default=1
        Plot the optimization progress when nonzero. ``plotF=1`` pauses briefly
        between iterations; other nonzero values wait for a key or mouse click.

    Returns
    -------
    xy : ndarray, shape (n_init + n_it, NUMBER_OF_DIMENSIONS_OF_X + 1)
        Evaluated points and their standardized function values. The first
        column contains x values and the second column contains standardized
        y values.
    par_est : ndarray, shape (4,)
        Final Matérn GP parameter estimates in the order range, variance,
        smoothness ``nu``, and nugget variance.
    """
    #convert to np array?
    x_bnd = np.asarray(x_bnd, dtype=float)

    # n_init initial points on a regular grid.
    x_init = make_grid(x_bnd, n_init)

    # Rough grid for optimization and plotting, about 1000 points in total.
    x_grid = np.linspace(x_bnd[0], x_bnd[1], 1000)
    if plotF:
        # Compute the value of the objective function on the grid for plotting.
        f_grid = np.asarray(fnc(x_grid), dtype=float).reshape(-1)

    # new: find number of coordinates of the data (before was 1, now general)
    number_of_dimensions = x_init.shape[1]

    # Compute objective values for the initial x values.
    xy = np.zeros((n_init + n_it, number_of_dimensions+1))  # Holds pairs of x and y.
    y_org = np.zeros(n_init + n_it)  # Holds original, unscaled function values.
    j = n_init
    y_org[:n_init] = np.asarray(fnc(x_init), dtype=float).reshape(-1)
    xy[:n_init, 0] = x_init
    # Use zscore's default ddof=0 (population standard deviation); the
    # difference from using the sample standard deviation is negligible here.
    xy[:n_init, 1] = stats.zscore(y_org[:n_init])

    # Initial parameter estimate.
    par_est = None

    if plotF:
        fig, ax = plt.subplots()

    for k in range(n_it):
        # Fit a GP with fixed nu and nugget variance.
        par_est = covest_ml(
            xy[:j, :], np.array([0, 0, nu, sigma2_eps]), par_est
        )

        # Reconstruct the function on the grid.
        y_rec, y_var, S_kk, iS_y = reconstruct(xy[:j, :], x_grid, par_est)

        # Find the minimum of the acquisition function on the grid.
        # In practice, one could use a coarser grid and multiple starts for
        # the next optimizer, balancing exploration and exploitation.
        acquisition_grid = y_rec - beta * np.sqrt(y_var)
        i_min = np.argmin(acquisition_grid)
        x_min = x_grid[i_min]

        # Refine the grid minimum using Nelder-Mead (MATLAB fminsearch).
        result = optimize.minimize(
            lambda x: acquisition(
                x, x_bnd, beta, xy[:j, :], par_est, S_kk, iS_y
            ),
            np.array([x_min]),
            method="Nelder-Mead",
        )
        x_min = float(result.x[0])

        # Plot the function, current observations, GP reconstruction,
        # uncertainty band, and acquisition function.
        if plotF:
            # Standardize the plotted objective using the current observations,
            # matching the ddof=0 scaling used for the GP data above.
            mu_f = np.mean(y_org[:j])
            sd_f = np.std(y_org[:j])
            ax.clear()
            ax.plot(x_grid, (f_grid - mu_f) / sd_f, "-c", label="Objective")
            ax.plot(xy[:j, 0], xy[:j, 1], "*r", label="Evaluations")
            ax.plot(x_grid, y_rec, "-k", label="GP mean")
            uncertainty_band = np.column_stack(
                (y_rec - 2 * np.sqrt(y_var), y_rec + 2 * np.sqrt(y_var))
            )
            ax.plot(x_grid, uncertainty_band, ":k")
            ax.plot(x_grid, acquisition_grid, "--r", label="Lower confidence bound")
            ax.axvline(x_min)
            ax.set_title(f"Iteration {k}")
            ax.legend()

            # Notebook-safe plotting sequence
            display.clear_output(wait=True)
            display.display(fig)
            if plotF == 1:
                time.sleep(0.5)
            else:
                input("Press [Enter] in the text box below to proceed to the next iteration...")

        # Evaluate the function at the selected point and re-standardize all
        # observed values for the next GP fit.
        xy[j, 0] = x_min
        y_org[j] = np.asarray(fnc(x_min), dtype=float).reshape(-1)[0]
        j += 1
        xy[:j, 1] = stats.zscore(y_org[:j])

    if plotF:
        plt.close(fig)
    return xy, par_est


def matern_covariance(dist, sigma2, nu):
    """Evaluate a Matérn covariance with variance ``sigma2`` and smoothness ``nu``."""
    dist = np.asarray(dist, dtype=float)
    dist_nu = np.sqrt(2 * nu) * dist

    # At zero distance, the covariance equals the process variance.
    dpos = dist > 0
    r = np.full(dist.shape, sigma2, dtype=float)

    # Special cases of nu = 0.5, 1.5, and 2.5.
    if nu == 0.5:
        d = dist[dpos]
        B = sigma2 * np.exp(-d)
    elif nu == 1.5:
        d = np.sqrt(3) * dist[dpos]
        B = sigma2 * (1 + d) * np.exp(-d)
    elif nu == 2.5:
        d = np.sqrt(5) * dist[dpos]
        B = sigma2 * (1 + d + (d**2) / 3) * np.exp(-d)
    else:
        # kve(z) = exp(z) * kv(z), so log(kv(z)) = log(kve(z)) - z.
        # This avoids underflow of kv for large z.
        z = dist_nu[dpos]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            B = np.exp(
                np.log(sigma2)
                - special.gammaln(nu)
                - (nu - 1) * np.log(2)
                + nu * np.log(z)
                + np.log(special.kve(nu, z))
                - z
            )

    r[dpos] = B
    return r


def covest_ml(xy, par_fixed=None, par_start=None):
    """Estimate Matérn covariance parameters by maximum likelihood.

    Parameters are represented as ``[range, variance, nu, nugget]``. Entries
    in ``par_fixed`` that are nonzero are held fixed; zero entries are
    estimated. Positive free parameters are optimized on the log scale.
    """
    xy = np.asarray(xy)

    # Initial parameters.
    if par_start is None or np.size(par_start) == 0:
        par_start = np.zeros(4)
        # Rough estimate of field variance and nugget.
        par_start[1] = np.var(xy[:, 1], ddof=1)
        par_start[3] = par_start[1] / 5
        # Rough estimate of range.
        x = xy[:, 0, None]
        par_start[0] = np.max(spatial.distance.cdist(x, x)) / 5
    else:
        par_start = np.asarray(par_start, dtype=float).reshape(-1)

    # Fixed parameters; zero marks parameters to be estimated.
    if par_fixed is None or np.size(par_fixed) == 0:
        par_fixed = np.zeros_like(par_start)
    else:
        par_fixed = np.asarray(par_fixed, dtype=float).reshape(-1).copy()

    # Minimize negative log-likelihood on the log scale for positive parameters.
    free = par_fixed == 0
    neg_log_like = lambda par: covest_ml_loss(xy, np.exp(par), par_fixed)
    result = optimize.minimize(
        neg_log_like, np.log(par_start[free]), method="Nelder-Mead"
    )

    # Insert estimates back into the fixed parameter vector.
    par_fixed[free] = np.exp(result.x)
    return par_fixed


def covest_ml_loss(xy, par, par0):
    """Compute the negative log-likelihood for the covariance parameters."""
    # Merge estimated and fixed parameters.
    par_estimated = np.asarray(par, dtype=float).reshape(-1)
    par = np.asarray(par0, dtype=float).copy()
    free = par == 0
    par[free] = par_estimated

    # Extract parameters.
    rho, sigma2, nu, sigma2_eps = par
    xy = np.asarray(xy, dtype=float)

    # Compute covariance matrix.
    x = xy[:, 0, None]
    D = spatial.distance.cdist(x, x) / rho
    Sigma_yy = matern_covariance(D, sigma2, nu) + sigma2_eps * np.eye(len(xy))

    # Compute the Cholesky factor. If Cholesky fails, return a large value.
    try:
        R = linalg.cholesky(Sigma_yy)
    except linalg.LinAlgError:
        return np.finfo(float).max / 2

    # The quadratic term is ||R^{-T} y||^2 for Sigma_yy = R.T @ R.
    z = linalg.solve_triangular(R, xy[:, 1], trans="T")
    return np.sum(np.log(np.diag(R))) + 0.5 * np.sum(z**2)


def reconstruct(xy, x0, par, S_kk=None, iS_y=None):
    """Compute GP mean and predictive variance at ``x0``.

    ``S_kk`` and ``iS_y`` may be supplied to reuse the covariance matrix and
    solved observations during acquisition optimization.
    """
    xy = np.asarray(xy, dtype=float)
    x0 = np.asarray(x0, dtype=float).reshape(-1)

    if S_kk is None:
        S_kk = spatial.distance.cdist(xy[:, 0, None], xy[:, 0, None]) / par[0]
        S_kk = matern_covariance(S_kk, par[1], par[2])
        S_kk = S_kk + par[3] * np.eye(len(xy))
    if iS_y is None:
        iS_y = linalg.solve(S_kk, xy[:, 1], assume_a="pos")

    S_uk = spatial.distance.cdist(x0[:, None], xy[:, 0, None]) / par[0]
    S_uk = matern_covariance(S_uk, par[1], par[2])

    y_rec = S_uk @ iS_y
    solved_cross_covariance = linalg.solve(S_kk, S_uk.T, assume_a="pos").T
    y_var = par[1] + par[3] - np.sum(solved_cross_covariance * S_uk, axis=1)
    y_var = np.maximum(y_var, 0)
    return y_rec, y_var, S_kk, iS_y


def acquisition(x, x_bnd, beta, xy, par, S_kk, iS_y):
    """Lower-confidence-bound acquisition, with a penalty outside x bounds."""
    # Check bounds.
    x = float(np.asarray(x).reshape(-1)[0])
    if x < x_bnd[0] or x_bnd[1] < x:
        return np.finfo(float).max / 2

    y_rec, y_var, _, _ = reconstruct(xy, x, par, S_kk, iS_y)
    return float(y_rec[0] - beta * np.sqrt(y_var[0]))