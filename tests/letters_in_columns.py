"""Do the letters that papyrologists have read stand in the right columns?

    python tests/letters_in_columns.py COLUMNS SURFACES LETTERS.csv --um 7.91 --map-um 2.399

COLUMNS    a folder with one tifxyz mesh per column, made by flat_columns.py or by any other program
SURFACES   the folder with the published single windings on which the letters stand (showcases/PHerc1667)
LETTERS    letters.csv of https://github.com/nerln/pherc1667-letters: 1,682 letters of the published edition of PHerc. 1667 (Angelotti et al. 2026), each with the number of its column and a box in the published ink map of a winding

The box gives the place of a letter on its winding, and that its place in the scan. There the letter is looked for in the meshes of COLUMNS: it belongs to the mesh that runs through this place, not to a sheet that only lies close by. So cut the
columns without a margin for this, otherwise the letters beside a border lie in two of them: python flat_columns.py OUT/long OUT/ink.tif COLUMNS0 --um 7.91 --gaps COLUMNS/gaps.json --margin 0
Then the columns of the edition are paired with the meshes so that as many letters as possible fit. The numbers themselves need not be the same, an edition may begin with another column. A letter is cut if its left edge lies in another mesh than
its right one."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

SAME = 0.15  # mm: further from the letter's place no mesh holds it
TOUCH = 0.02  # mm: where two sheets touch, the place cannot tell them apart; a mesh that is farther than the nearest one by less than this holds the letter as well


def load(folder):
    X = np.stack([tifffile.imread(folder / f"{q}.tif") for q in "xyz"], -1).astype(float)
    X[X[..., 2] <= 0] = np.nan
    return X


def places(file, surfaces, um, map_um):
    """-> column of the edition, places of the letters in the scan: middle, left edge, right edge"""
    rows = [q for q in csv.DictReader(open(file, encoding="utf8")) if q["state"] in ("certain", "uncertain")]
    at = np.full((len(rows), 3, 3), np.nan)
    of = np.array([re.search(r"-(w\d+)", q["segment"]).group(1) for q in rows])
    for w in np.unique(of):
        X = load(surfaces / w)
        scale = float(np.ravel(json.loads((surfaces / w / "meta.json").read_text(encoding="utf8"))["scale"])[0]) * map_um / um
        i = np.flatnonzero(of == w)
        x0, x1, y0, y1 = (np.array([float(rows[k][f"box_{q}"]) for k in i]) * scale for q in ("x0", "x1", "y0", "y1"))
        for k, x in enumerate(((x0 + x1) / 2, x0, x1)):
            at[i, k] = np.stack([map_coordinates(X[..., q], [(y0 + y1) / 2, x], order=1, cval=np.nan) for q in range(3)], 1)
    return np.array([int(q["column"]) for q in rows]), at


def to_triangles(p, A, B, C):
    """distance of a place from many triangles"""
    n = np.cross(B - A, C - A)
    inside, d = np.ones(len(A), bool), np.full(len(A), np.inf)
    for s, e in ((A, B), (B, C), (C, A)):
        inside &= (np.cross(e - s, p - s) * n).sum(1) >= 0
        t = np.clip(((p - s) * (e - s)).sum(1) / np.maximum(((e - s) ** 2).sum(1), 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(s + t[:, None] * (e - s) - p, axis=1))
    return np.where(inside, np.abs(((p - A) * n).sum(1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-9), d)


def lie(X, P, um):
    """how far every place of P lies from the surface X, mm"""
    r, c = np.nonzero(np.isfinite(X[..., 0]))
    step = float(np.nanmedian(np.linalg.norm(np.diff(X, axis=1), axis=-1)))
    far = np.full(len(P), np.inf)
    good = np.flatnonzero(np.isfinite(P).all(1))
    for i, near in zip(good, cKDTree(X[r, c]).query_ball_point(P[good], 1.6 * step)):
        q = {(a, b) for y, x in zip(r[near], c[near]) for a in (y - 1, y) for b in (x - 1, x) if 0 <= a < len(X) - 1 and 0 <= b < X.shape[1] - 1}
        if not q:
            continue
        a, b = np.array(sorted(q)).T
        corner = X[a, b], X[a, b + 1], X[a + 1, b], X[a + 1, b + 1]
        t = np.stack([np.concatenate([corner[k], corner[m]]) for k, m in ((0, 3), (1, 2), (2, 1))])  # two triangles in every mesh of the net
        t = t[:, np.isfinite(t).all((0, 2))]
        if t.shape[1]:
            far[i] = to_triangles(P[i], *t).min()
    return far * um / 1000


def main(a):
    column, at = places(a.letters, Path(a.surfaces), a.um, a.map_um)
    M = sorted(q.parent for q in Path(a.columns).glob("*/x.tif"))
    far = np.stack([lie(load(m), at.reshape(-1, 3), a.um).reshape(-1, 3) for m in M])  # mesh, letter, place
    first, held = far[:, :, 0].argmin(0), far[:, :, 0].min(0) <= SAME
    E = np.unique(column)
    N = np.array([[np.sum(held & (column == e) & (first == k)) for k in range(len(M))] for e in E])
    i, j = linear_sum_assignment(-N)
    pair = dict(zip(E[i], j))
    mine = np.array([pair.get(e, -1) for e in column])
    its = far[mine, np.arange(len(column))] <= far.min(0) + TOUCH  # letter, place: does the mesh of its column run through it?
    right = held & its[:, 0] & (mine >= 0)
    whole = right & (its | (far.min(0) > SAME)).all(1)
    print("| column of the edition | mesh | letters | in this mesh | in others |\n|---|---|---|---|---|")
    for e in E:
        k = column == e
        there = {M[q].name.removesuffix(".tifxyz"): int(np.sum(k & held & ~right & (first == q))) for q in range(len(M))}
        print(f"| {e} | {M[pair[e]].name.removesuffix('.tifxyz') if e in pair else 'none'} | {k.sum()} | {(right & k).sum()} | {', '.join(f'{q}: {v}' for q, v in there.items() if v)} |")
    order = [pair[e] for e in E if e in pair]
    print(f"\n{right.sum()} of {len(column)} letters stand in the right column ({right.mean():.1%}); {(right & ~whole).sum()} of them are cut; {(~held).sum()} letters are in no column")
    print(
        "the columns follow each other as in the edition, none is missing between them and none too many"
        if np.ptp(np.array(order) - np.arange(len(order))) == 0 and len(order) == np.ptp(E) + 1
        else "THE COLUMNS DO NOT FOLLOW EACH OTHER AS IN THE EDITION"
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("columns")
    ap.add_argument("surfaces")
    ap.add_argument("letters")
    ap.add_argument("--um", type=float, required=True, help="size of a voxel of the scan in which the meshes lie")
    ap.add_argument("--map-um", type=float, required=True, help="size of a pixel of the maps in which the boxes were drawn")
    main(ap.parse_args())
