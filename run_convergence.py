"""Solve the Poisson problem for several mesh sizes and save everything to HDF5.

HDF5 layout (results/resultats.hdf5 by default)
    /Sol_N<N>/Solution   dataset: approximate solution at the N*N interior nodes
    /Sol_N<N>/           attribute: N
    /N_values            dataset: the values of N, in the order of the arrays below
    /L2_error            dataset: discrete L2 error for each N
    /CPU_Time            dataset: wall-clock time (s) for each N

Usage
    python run_convergence.py
    python run_convergence.py --sizes 10 20 50 100 200 --out results/resultats.hdf5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from poisson2d import convergence_order, solve


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50, 100],
                   help="values of N (interior nodes per direction)")
    p.add_argument("--out", type=Path, default=Path("results/resultats.hdf5"),
                   help="HDF5 output file")
    p.add_argument("--fig-dir", type=Path, default=Path("figures"),
                   help="directory for the figures")
    return p.parse_args()


def plot_convergence(sizes, hs, errors, times, order, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.loglog(hs, errors, "o-", label="L2 error")
    ref = errors[0] * (hs / hs[0]) ** 2
    ax1.loglog(hs, ref, "k--", linewidth=1, label=r"$O(h^2)$")
    ax1.set_xlabel("h = 1/(N+1)"); ax1.set_ylabel("discrete L2 error")
    ax1.set_title(f"Convergence (observed order {order:.2f})")
    ax1.grid(True, which="both", alpha=0.3); ax1.legend()

    ax2.loglog(sizes, times, "s-", color="tab:red")
    ax2.set_xlabel("N"); ax2.set_ylabel("time (s)")
    ax2.set_title("Wall-clock time (assembly + solve)")
    ax2.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_solution(n, U, path):
    h = 1.0 / (n + 1)
    grid = np.zeros((n + 2, n + 2))          # add the zero boundary
    grid[1:-1, 1:-1] = U.reshape(n, n)       # grid[j, i]
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(grid, origin="lower", extent=(0, 1, 0, 1), cmap="RdYlBu_r")
    fig.colorbar(im, label="u")
    ax.set_title(f"Approximate solution, N = {n}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    errors, times, hs, solutions = [], [], [], {}
    print(f"{'N':>5} {'h':>10} {'L2 error':>12} {'time (s)':>10}")
    for n in args.sizes:
        U, err, dt = solve(n)
        errors.append(err); times.append(dt); hs.append(1.0 / (n + 1))
        solutions[n] = U
        print(f"{n:5d} {1.0 / (n + 1):10.3e} {err:12.3e} {dt:10.3f}")

    order = convergence_order(hs, errors)
    print(f"\nObserved order of convergence: {order:.3f}  (theory: 2)")

    with h5py.File(args.out, "w") as f:
        for n, U in solutions.items():
            group = f.create_group(f"Sol_N{n}")
            group.create_dataset("Solution", data=U)
            group.attrs["N"] = n
        f.create_dataset("N_values", data=np.array(args.sizes))
        f.create_dataset("L2_error", data=np.array(errors))
        f.create_dataset("CPU_Time", data=np.array(times))
    print(f"Wrote {args.out}")

    plot_convergence(args.sizes, np.array(hs), np.array(errors), np.array(times),
                     order, args.fig_dir / "convergence.png")
    n_plot = max(args.sizes)
    plot_solution(n_plot, solutions[n_plot], args.fig_dir / f"solution_N{n_plot}.png")
    print(f"Wrote figures to {args.fig_dir}/")


if __name__ == "__main__":
    main()
