"""The same columns cut from two surfaces of one scroll: do they lie on the same papyrus, and do their flat pictures agree?

    python tests/compare_columns.py COLUMNS_A COLUMNS_B --um 7.91

COLUMNS_A, COLUMNS_B    two outputs of flat_columns.py whose surfaces lie in the same scan, for example showcases/1667/out/columns and showcases/1667-merged/out/columns
For every column of A the column of B is looked for that holds most of the same papyrus. How far do the two meshes lie apart across the sheet? Then the flat picture of one is laid onto that of the other by one turn and one shift, nothing is
stretched: how far apart do the two put the same place of the papyrus?"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

ALIKE = 0.5  # mm: up to so far apart (median) two flat pictures of a column count as alike


def load(folder):
    X = np.stack([tifffile.imread(folder / f"{q}.tif") for q in "xyz"], -1).astype(float)
    X[X[..., 2] <= 0] = np.nan
    return X


def nodes(X):
    """distance between two nodes along a row and down a column, voxels"""
    return [float(np.nanmedian(np.linalg.norm(np.diff(X, axis=k), axis=-1))) for k in (1, 0)]


def match(X, tree, near):
    """for some nodes of X: the nearest node of the other mesh, how far that lies across the sheet and along it (voxels)"""
    r, c = np.nonzero(np.isfinite(X[..., 0]))
    k = np.random.default_rng(1).permutation(len(r))[:20000]
    r, c = r[k], c[k]
    T = [np.gradient(X, axis=k)[r, c] for k in (1, 0)]
    n = np.cross(*T)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d, j = tree.query(X[r, c], distance_upper_bound=near)
    ok = np.isfinite(d) & np.isfinite(n).all(1)
    D = tree.data[np.minimum(j, tree.n - 1)] - X[r, c]
    along = np.stack([(D * t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)).sum(1) for t in T], 1)
    return r, c, j, ok, np.abs((D * n).sum(1)), along


def laid_on(u, v):
    """v turned and shifted so that it lies on u as well as possible -> what is left, and the turn in degrees"""
    a, b = u - u.mean(0), v - v.mean(0)
    t = np.arctan2((b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(t), np.sin(t)
    return np.linalg.norm(b @ np.array([[c, s], [-s, c]]) - a, axis=1), np.degrees(t)


def main(a):
    mm = a.um / 1000
    A, B = ({d.name.split(".")[0]: load(d) for d in sorted(Path(p).glob("column_*.tifxyz"))} for p in (a.a, a.b))
    trees = {}
    for k, X in B.items():
        r, c = np.nonzero(np.isfinite(X[..., 0]))
        trees[k] = cKDTree(X[r, c]), r, c, nodes(X)
    print("| column of A | same papyrus in B | on the same sheet, within 25 um | within 100 um | flat pictures apart, mm: median | 95 % |\n|---|---|---|---|---|---|")
    out = []
    for name, X in A.items():
        step, best = nodes(X), None
        for k, (tree, *_) in trees.items():
            q = match(X, tree, 0.75 * max(step))
            share = (q[3] & (q[4] * a.um <= 100)).mean()
            if best is None or share > best[0]:
                best = share, k, q
        share, k, (r, c, j, ok, across, along) = best
        if share < 0.3:
            print(f"| {name} | none | | | | |")
            continue
        _, rb, cb, other = trees[k]
        ok &= across * a.um <= 100
        u = (np.stack([c * step[0], r * step[1]], 1)[ok] + along[ok]) * mm  # the nearest node of B lies a little beside the node of A
        v = np.stack([cb[j[ok]] * other[0], rb[j[ok]] * other[1]], 1) * mm
        fine = np.isfinite(u).all(1)
        left, turn = laid_on(u[fine], v[fine])
        near = (across[ok] * a.um <= 25).sum() / len(ok)
        out.append((near, share, np.median(left), np.percentile(left, 95), int(name.split("_")[1])))
        print(f"| {name} | {k} | {near:.0%} | {share:.0%} | {np.median(left):.2f} | {np.percentile(left, 95):.2f} |", flush=True)
    M = np.array(out)
    if not len(M):
        sys.exit("no column of A lies on a column of B")
    alike = M[:, 2] <= ALIKE
    span = lambda v, form: f"{v.min():{form}} to {v.max():{form}}"
    said = f"{alike.sum()} of {len(A)} columns lie alike"
    if alike.any():
        m = M[alike]
        said += f": {span(m[:, 0], '.0%')} of the papyrus of each of them is within 25 um of the other surface, and the two flat pictures put the same place {span(m[:, 2], '.2f')} mm apart (median; {span(m[:, 3], '.2f')} mm in 95 %)"
    if not alike.all():
        m = M[~alike]
        said += f". Not alike: column{'s' * (len(m) > 1)} {', '.join(str(int(v)) for v in m[:, 4])} ({span(m[:, 0], '.0%')} within 25 um, {span(m[:, 2], '.1f')} mm apart)"
    print("\n" + said)
    for q, n in ((a.a, "A"), (a.b, "B")):
        f = Path(q) / "columns.json"
        if f.exists():
            C = json.loads(f.read_text(encoding="utf8"))["columns"]
            w = np.array([t["papyrus_cm2"] for t in C])
            print(
                f"{n}: true to size within a tenth "
                + ", ".join(f"{(np.array([t[k] for t in C]) * w).sum() / w.sum():.1%} {s}" for k, s in (("true_to_size_before", "before the flattening"), ("true_to_size", "after it")))
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--um", type=float, required=True, help="size of a voxel of the scan")
    main(ap.parse_args())
