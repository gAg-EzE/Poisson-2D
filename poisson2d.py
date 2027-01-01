"""Finite-difference solver for the 2D Poisson problem on the unit square.

    -Laplacian(u) = f   on (0, 1)^2,      u = 0 on the boundary

with f(x, y) = sin(2 pi x) sin(2 pi y), whose exact solution is
u(x, y) = sin(2 pi x) sin(2 pi y) / (8 pi^2).

The domain is discretised with N x N interior nodes, h = 1 / (N + 1), and the
classical 5-point stencil. Unknowns are numbered k = i + j * N, where i is the
x-index and j the y-index (0-based, interior nodes only).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def source(x, y):
    """Right-hand side f(x, y)."""
    return np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)


def exact_solution(x, y):
    """Exact solution u(x, y) of the continuous problem."""
    return source(x, y) / (8 * np.pi**2)


def interior_nodes(n: int):
    """Coordinates (X, Y) of the interior nodes, flattened with k = i + j * n."""
    h = 1.0 / (n + 1)
    x = h * np.arange(1, n + 1)
    X, Y = np.meshgrid(x, x)          # X[j, i] = x_i
    return X.ravel(), Y.ravel()


def assemble_matrix(n: int) -> sp.csr_matrix:
    """Sparse matrix of the 5-point stencil: 4/h^2 on the diagonal, -1/h^2 for neighbours."""
    h = 1.0 / (n + 1)
    t = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    eye = sp.identity(n)
    return ((sp.kron(eye, t) + sp.kron(t, eye)) / h**2).tocsr()


def solve(n: int):
    """Solve the problem with n x n interior nodes.

    Returns (U, error_L2, elapsed) where U is the approximate solution at the
    interior nodes, error_L2 = h * ||U - U_exact||_2 is the discrete L2 error
    and elapsed is the wall-clock time (assembly + solve + error) in seconds.
    """
    t0 = time.perf_counter()
    h = 1.0 / (n + 1)
    X, Y = interior_nodes(n)
    A = assemble_matrix(n)
    U = spla.spsolve(A.tocsc(), source(X, Y))
    error = h * np.linalg.norm(U - exact_solution(X, Y))
    return U, error, time.perf_counter() - t0


def convergence_order(hs, errors) -> float:
    """Observed order of convergence: slope of log(error) vs log(h)."""
    return float(np.polyfit(np.log(hs), np.log(errors), 1)[0])
