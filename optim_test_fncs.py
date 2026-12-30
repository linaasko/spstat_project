"""Test functions for single-objective optimization."""

import warnings

import numpy as np


def optim_test_fncs(x, nbr=1):
    """Evaluate one of the first 20 test functions for optimization.

    Parameters
    ----------
    x : array_like, shape (n_points, n_dimensions) or (n_dimensions,)
        Evaluation point(s), with one point per row. A one-dimensional input
        is treated as one point. For functions requiring two dimensions, extra
        columns are truncated with a warning.
    nbr : int, default=1
        Which test function to evaluate:

        1. Rastrigin function
        2. Ackley function
        3. Sphere function
        4. Rosenbrock function
        5. Beale function
        6. Goldstein–Price function
        7. Booth function
        8. Bukin function N.6
        9. Matyas function
        10. Lévi function N.13
        11. Himmelblau's function
        12. Three-hump camel function
        13. Easom function
        14. Cross-in-tray function
        15. Eggholder function
        16. Hölder table function
        17. McCormick function
        18. Schaffer function N. 2
        19. Schaffer function N. 4
        20. Styblinski–Tang function

        These are the first 20 single-objective optimization test functions
        listed at https://en.wikipedia.org/wiki/Test_functions_for_optimization
        (excluding the 21st function, the Shekel function). The dimension of
        the function domain is the number of columns in ``x``.

    Returns
    -------
    value : ndarray, shape (n_points,)
        Function values. Values outside the domain are set to ``nan``.
    x_min : ndarray, shape (n_minima, n_dimensions)
        Reference minimizer(s). Some functions have multiple global minima.
    domain : ndarray, shape (2, n_dimensions)
        Domain bounds. The first row contains the lower bounds and the second
        row contains the upper bounds for each coordinate.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        x = np.atleast_2d(x)

    # Check that nbr is an integer scalar.
    if not np.isscalar(nbr) or not float(nbr).is_integer():
        raise ValueError("nbr should be an integer scalar")
    nbr = int(nbr)

    n = x.shape[1]

    # Function evaluation.
    if nbr == 1:  # 1) Rastrigin function
        A = 10
        value = A * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x), axis=1)
        domain = _repeated_domain(-5.12, 5.12, n)
        x_min = np.zeros((1, n))

    elif nbr == 2:  # 2) Ackley function
        x, n = _check_equal_2(x, n, nbr)
        value = (
            -20 * np.exp(-0.2 * np.sqrt(0.5 * np.sum(x**2, axis=1)))
            - np.exp(0.5 * np.sum(np.cos(2 * np.pi * x), axis=1))
            + np.exp(1)
            + 20
        )
        domain = _repeated_domain(-5, 5, n)
        x_min = np.zeros((1, n))

    elif nbr == 3:  # 3) Sphere function
        value = np.sum(x**2, axis=1)
        domain = _repeated_domain(-np.inf, np.inf, n)
        x_min = np.zeros((1, n))

    elif nbr == 4:  # 4) Rosenbrock function
        x, n = _check_less_2(x, n, nbr)
        value = np.sum(
            100 * (x[:, 1:] - x[:, :-1]) ** 2 + (1 - x[:, :-1]) ** 2,
            axis=1,
        )
        domain = _repeated_domain(-np.inf, np.inf, n)
        x_min = np.ones((1, n))

    elif nbr == 5:  # 5) Beale function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (
            (1.5 - x_1 + x_1 * y_1) ** 2
            + (2.25 - x_1 + x_1 * y_1**2) ** 2
            + (2.625 - x_1 + x_1 * y_1**3) ** 2
        )
        domain = _repeated_domain(-4.5, 4.5, n)
        x_min = np.array([[3, 0.5]])

    elif nbr == 6:  # 6) Goldstein–Price function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (
            1
            + (x_1 + y_1 + 1) ** 2
            * (
                19
                - 14 * x_1
                + 3 * x_1**2
                - 14 * y_1
                + 6 * x_1 * y_1
                + 3 * y_1**2
            )
        ) * (
            30
            + (2 * x_1 - 3 * y_1) ** 2
            * (
                18
                - 32 * x_1
                + 12 * x_1**2
                + 48 * y_1
                - 36 * x_1 * y_1
                + 27 * y_1**2
            )
        )
        domain = _repeated_domain(-2, 2, n)
        x_min = np.array([[0, -1]])

    elif nbr == 7:  # 7) Booth function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (x_1 + 2 * y_1 - 7) ** 2 + (2 * x_1 + y_1 - 5) ** 2
        domain = _repeated_domain(-10, 10, n)
        x_min = np.array([[1, 3]])

    elif nbr == 8:  # 8) Bukin function N.6
        x, _ = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = 100 * np.sqrt(np.abs(y_1 - 0.01 * x_1**2)) + 0.01 * np.abs(
            x_1 + 10
        )
        domain = np.array([[-15, -3], [-5, 3]])
        x_min = np.array([[-10, 1]])

    elif nbr == 9:  # 9) Matyas function
        x, n = _check_equal_2(x, n, nbr)
        value = 0.26 * np.sum(x**2, axis=1) - 0.48 * np.prod(x, axis=1)
        domain = _repeated_domain(-10, 10, n)
        x_min = np.zeros((1, n))

    elif nbr == 10:  # 10) Lévi function N.13
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (
            np.sin(3 * np.pi * x_1) ** 2
            + (x_1 - 1) ** 2 * (1 + np.sin(3 * np.pi * y_1) ** 2)
            + (y_1 - 1) ** 2 * (1 + np.sin(2 * np.pi * y_1) ** 2)
        )
        domain = _repeated_domain(-10, 10, n)
        x_min = np.array([[1, 1]])

    elif nbr == 11:  # 11) Himmelblau's function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (x_1**2 + y_1 - 11) ** 2 + (x_1 + y_1**2 - 7) ** 2
        domain = _repeated_domain(-5, 5, n)
        x_min = np.array(
            [
                [3, 2],
                [-2.805118, 3.131312],
                [-3.779310, -3.283186],
                [3.584428, -1.848126],
            ]
        )

    elif nbr == 12:  # 12) Three-hump camel function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (
            2 * x_1**2
            - 1.05 * x_1**4
            + (1 / 6) * x_1**6
            + x_1 * y_1
            + y_1**2
        )
        domain = _repeated_domain(-5, 5, n)
        x_min = np.zeros((1, n))

    elif nbr == 13:  # 13) Easom function
        x, n = _check_equal_2(x, n, nbr)
        value = -np.prod(np.cos(x), axis=1) * np.exp(
            -np.sum((x - np.pi) ** 2, axis=1)
        )
        domain = _repeated_domain(-100, 100, n)
        x_min = np.pi * np.ones((1, n))

    elif nbr == 14:  # 14) Cross-in-tray function
        x, n = _check_equal_2(x, n, nbr)
        d = np.sqrt(np.sum(x**2, axis=1)) / np.pi
        sin_prod = np.prod(np.sin(x), axis=1)
        value = -0.0001 * (
            np.abs(sin_prod * np.exp(np.abs(100 - d))) + 1
        ) ** 0.1
        domain = _repeated_domain(-10, 10, n)
        x0 = 1.34941
        x_min = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]) * x0

    elif nbr == 15:  # 15) Eggholder function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_47 = x[:, 1] + 47
        d1 = np.sqrt(np.abs(x_1 / 2 + y_47))
        d2 = np.sqrt(np.abs(x_1 - y_47))
        value = -y_47 * np.sin(d1) - x_1 * np.sin(d2)
        domain = _repeated_domain(-512, 512, n)
        x_min = np.array([[512, 404.2319]])

    elif nbr == 16:  # 16) Hölder table function
        x, n = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        d = np.sqrt(np.sum(x**2, axis=1)) / np.pi
        value = -np.abs(
            np.sin(x_1) * np.cos(y_1) * np.exp(np.abs(1 - d))
        )
        domain = _repeated_domain(-10, 10, n)
        x_min = np.array([[8.05502, 9.66459]])
        x_min = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]) * x_min

    elif nbr == 17:  # 17) McCormick function
        x, _ = _check_equal_2(x, n, nbr)
        x_1 = x[:, 0]
        y_1 = x[:, 1]
        value = (
            np.sin(x_1 + y_1)
            + (x_1 - y_1) ** 2
            - 1.5 * x_1
            + 2.5 * y_1
            + 1
        )
        domain = np.array([[-1.5, -3], [4, 4]])
        x_min = np.array([[-0.54719, -1.54719]])

    elif nbr == 18:  # 18) Schaffer function N. 2
        x, n = _check_equal_2(x, n, nbr)
        x_2 = x[:, 0] ** 2
        y_2 = x[:, 1] ** 2
        value = 0.5 + (np.sin(x_2 - y_2) ** 2 - 0.5) / (
            1 + 0.001 * (x_2 + y_2)
        ) ** 2
        domain = _repeated_domain(-100, 100, n)
        x_min = np.zeros((1, n))

    elif nbr == 19:  # 19) Schaffer function N. 4
        x, n = _check_equal_2(x, n, nbr)
        x_2 = x[:, 0] ** 2
        y_2 = x[:, 1] ** 2
        value = 0.5 + (
            np.cos(np.sin(np.abs(x_2 - y_2))) ** 2 - 0.5
        ) / (1 + 0.001 * (x_2 + y_2)) ** 2
        domain = _repeated_domain(-100, 100, n)
        x0 = 1.25313
        x_min = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]]) * x0

    elif nbr == 20:  # 20) Styblinski–Tang function
        value = 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x, axis=1)
        domain = _repeated_domain(-5, 5, n)
        x_min = -2.903534 * np.ones((1, n))

    else:
        raise ValueError("Unknown function; nbr should be from 1 to 20")

    # Set values outside the domain to nan.
    outside_domain = np.any(
        (x < domain[0, :]) | (x > domain[1, :]), axis=1
    )
    value[outside_domain] = np.nan
    return value, x_min, domain


def _repeated_domain(lower, upper, n):
    """Make a domain array with one lower and upper bound per dimension."""
    return np.tile(np.array([lower, upper])[:, None], (1, n))


def _check_equal_2(x, n, nbr):
    """Require two dimensions, truncating extra dimensions with a warning."""
    if n > 2:
        warnings.warn(
            f"n=2 required for function {nbr}; truncating input to first two columns",
            stacklevel=2,
        )
        n = 2
        x = x[:, :2]
    elif n == 1:
        raise ValueError(f"n=2 required for function {nbr}; current n=1")
    return x, n


def _check_less_2(x, n, nbr):
    """Require at least two dimensions."""
    if n == 1:
        raise ValueError(f"n>=2 required for function {nbr}; current n=1")
    return x, n
