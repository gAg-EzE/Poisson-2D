"""Read a solution from the HDF5 file and write a VTK file (.vtu) for ParaView.

The mesh has (N+2)^2 nodes (boundary included, where u = 0) and (N+1)^2
quadrilateral cells (VTK cell type 9, VTK_QUAD). The solution is stored as
point data named "U".

Usage
    python export_vtu.py
    python export_vtu.py --group Sol_N50 --out results/solution_N50.vtu
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def read_solution(path: Path, group: str):
    """Return (N, U) for the given group of the HDF5 file."""
    with h5py.File(path, "r") as f:
        g = f[group]
        return int(g.attrs["N"]), g["Solution"][()]


def build_mesh(n: int, U: np.ndarray):
    """Nodes, quad connectivity and nodal values of the full mesh (boundary included)."""
    h = 1.0 / (n + 1)
    m = n + 2
    # nodes, numbered k = i + j * m
    ii, jj = np.meshgrid(np.arange(m), np.arange(m))
    points = np.column_stack([ii.ravel() * h, jj.ravel() * h, np.zeros(m * m)])

    # nodal values: zero on the boundary, U inside
    values = np.zeros((m, m))
    values[1:-1, 1:-1] = U.reshape(n, n)      # values[j, i]
    values = values.ravel()

    # quad cells, counter-clockwise: (i,j) (i+1,j) (i+1,j+1) (i,j+1)
    ci, cj = np.meshgrid(np.arange(m - 1), np.arange(m - 1))
    ci, cj = ci.ravel(), cj.ravel()
    k = ci + cj * m
    cells = np.column_stack([k, k + 1, k + 1 + m, k + m])
    return points, cells, values


def write_vtu(path: Path, points, cells, values):
    n_points, n_cells = len(points), len(cells)
    offsets = np.arange(4, 4 * n_cells + 1, 4)
    types = np.full(n_cells, 9)

    def array(name, dtype, data, ncomp=None, fmt="{}"):
        comp = f' NumberOfComponents="{ncomp}"' if ncomp else ""
        lines = "\n".join(
            " ".join(fmt.format(v) for v in np.atleast_1d(row)) for row in data)
        return (f'<DataArray type="{dtype}" Name="{name}"{comp} format="ascii">\n'
                f"{lines}\n</DataArray>\n")

    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n')
        f.write('<VTKFile type="UnstructuredGrid" version="1.0" '
                'byte_order="LittleEndian" header_type="UInt64">\n<UnstructuredGrid>\n')
        f.write(f'<Piece NumberOfPoints="{n_points}" NumberOfCells="{n_cells}">\n')
        f.write("<PointData>\n" + array("U", "Float32", values) + "</PointData>\n")
        f.write("<Points>\n" + array("Points", "Float32", points, ncomp=3) + "</Points>\n")
        f.write("<Cells>\n"
                + array("connectivity", "Int64", cells)
                + array("offsets", "Int64", offsets)
                + array("types", "UInt8", types)
                + "</Cells>\n")
        f.write("</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", type=Path, default=Path("results/resultats.hdf5"))
    p.add_argument("--group", default="Sol_N10", help="HDF5 group to export")
    p.add_argument("--out", type=Path, default=Path("results/solution_N10.vtu"))
    return p.parse_args()


def main():
    args = parse_args()
    n, U = read_solution(args.input, args.group)
    points, cells, values = build_mesh(n, U)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_vtu(args.out, points, cells, values)
    print(f"Wrote {args.out}  ({len(points)} nodes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
