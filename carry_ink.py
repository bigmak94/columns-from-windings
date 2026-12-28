"""Ink maps of single pieces laid onto one long surface that runs through the same papyrus

    python carry_ink.py LONG OUT.png MESH=MAP [MESH=MAP ...] [--px 4] [--near 0.3]

LONG       the long surface, tifxyz (x.tif, y.tif, z.tif, meta.json)
MESH=MAP   a piece (one winding, one segment), tifxyz IN THE SAME SCAN, and its ink map: tif, png or jpg of any size that covers the whole grid of the piece, light = ink, 0 = nothing there
OUT.png    an ink map for LONG, --px pixels for every node of its grid; 0 where no piece lies on it or the piece's own map is empty. OUT.json: what share of the papyrus of LONG has a piece beside it, what share got ink, and from which piece

People unroll a scroll winding by winding, read the ink of every winding, and later somebody joins the windings to one long surface. That surface then has no ink map of its own. Reading it once more costs a graphics card and hours. The ink is there
already: for every node of the long surface the nearest node of any piece is looked up, then the very place beside it along the sheet of that piece. It counts if the piece passes there within --near of the distance between two nodes (0.3 of 20 voxels
are 6 voxels: less than half the way to the next sheet). Nothing is learned and nothing is drawn; a processor does it in minutes."""

import argparse
import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flat_columns import fits, highest, picture, surface  # noqa: E402


def spacing(X):
    """distance between two nodes along a row, voxels"""
    return float(np.nanmedian(np.linalg.norm(np.diff(X[::5], axis=1), axis=-1)))


def slope(X, axis):
    """step to the next node along one axis of the grid, the mean of both sides where both are there"""
    d = np.diff(X, axis=axis)
    pad = [(0, 0)] * X.ndim
    pad[axis] = (0, 1)
    a = np.pad(d, pad, constant_values=np.nan)
    pad[axis] = (1, 0)
    b = np.pad(d, pad, constant_values=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.stack([a, b]), 0)


def places(L, pieces, near, say=print):
    """for every node of L: which piece lies there (-1: none), and where in the grid of that piece (row, column, with fractions)"""
    N, at = [], []
    for i, X in enumerate(pieces):
        r, c = np.nonzero(np.isfinite(X).all(-1))
        N.append(X[r, c]), at.append(np.stack([np.full(len(r), i), r, c], 1).astype(np.int32))
    N, at = np.concatenate(N), np.concatenate(at)
    on = np.isfinite(L).all(-1)
    p, step = L[on], spacing(L)
    say(f"{len(N):,} nodes of {len(pieces)} pieces, {len(p):,} nodes of the long surface, {step:.1f} voxels apart")
    tree = cKDTree(N)
    who, where = np.full(len(p), -1, np.int16), np.full((len(p), 2), np.nan, np.float32)
    for s in range(0, len(p), 1_000_000):
        q = p[s : s + 1_000_000]
        d, j = tree.query(q, distance_upper_bound=(0.75 + near) * step, workers=-1)
        for i, X in enumerate(pieces):
            m = np.flatnonzero(np.isfinite(d))
            m = m[at[j[m], 0] == i]
            if not len(m):
                continue
            r, c = at[j[m], 1:].T
            T = []
            for dy, dx in ((1, 0), (0, 1)):  # one node further along the sheet, the mean of both sides
                a = X[np.minimum(r + dy, X.shape[0] - 1), np.minimum(c + dx, X.shape[1] - 1)] - X[r, c]
                b = X[r, c] - X[np.maximum(r - dy, 0), np.maximum(c - dx, 0)]
                a, b = (np.where((v**2).sum(-1, keepdims=True) > 0, v, np.nan) for v in (a, b))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    T.append(np.nan_to_num(np.nanmean(np.stack([a, b]), 0)))
            e = q[m] - X[r, c]
            A, B, C = (T[0] ** 2).sum(-1), (T[0] * T[1]).sum(-1), (T[1] ** 2).sum(-1)
            u, v = (e * T[0]).sum(-1), (e * T[1]).sum(-1)
            D = np.maximum(A * C - B * B, 1e-3)
            y, x = (u * C - v * B) / D, (v * A - u * B) / D
            off = np.linalg.norm(e - y[:, None] * T[0] - x[:, None] * T[1], axis=-1)
            k = (off < near * step) & (np.abs(y) <= 1) & (np.abs(x) <= 1)
            who[s + m[k]], where[s + m[k]] = i, np.stack([r[k] + y[k], c[k] + x[k]], 1)
    K, W = np.full(L.shape[:2], -1, np.int16), np.full((*L.shape[:2], 2), np.nan, np.float32)
    K[on], W[on] = who, where
    return K, W


def carried(K, W, grids, inks, px):
    """the ink map of the long surface, px x px pixels for every node. grids: shape of every piece's grid; inks: their maps"""
    out = np.zeros((K.shape[0] * px, K.shape[1] * px), np.uint8)
    for i, ((h, w), I) in enumerate(zip(grids, inks)):
        c = np.flatnonzero((K == i).any(0))
        if not len(c):
            continue
        c0, c1 = c[0], c[-1] + 1
        there = K[:, c0:c1] == i
        P = np.where(there[..., None], W[:, c0:c1], np.nan)
        J = []
        for axis in (0, 1):  # how the place in the piece moves from node to node of the long surface
            d = slope(P, axis)
            J.append(np.where(np.abs(d).max(-1, keepdims=True) < 4, d, 0))  # a jump: not the same place of the piece
        full, seen = I.astype(np.float32), (I > 0).astype(np.float32)
        for a in range(px):
            for b in range(px):
                q = P + ((a + 0.5) / px - 0.5) * np.nan_to_num(J[0]) + ((b + 0.5) / px - 0.5) * np.nan_to_num(J[1])
                y, x = ((q[..., k] + 0.5) * I.shape[k] / s - 0.5 for k, s in ((0, h), (1, w)))
                y, x = (np.where(there, v, -10).astype(np.float32) for v in (y, x))
                v, g = (cv2.remap(m, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for m in (full, seen))
                part = out[a::px, c0 * px + b : c1 * px + b : px]
                part[g > 0.5] = np.clip(np.round(v[g > 0.5] / g[g > 0.5]), 1, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("long")
    ap.add_argument("out")
    ap.add_argument("pieces", nargs="+", help="MESH=MAP")
    ap.add_argument("--px", type=int, default=4, help="pixels of the new map for every node")
    ap.add_argument("--near", type=float, default=0.3, help="how far from the long surface a piece may pass, in distances between two nodes")
    ap.add_argument("--dark", action="store_true", help="dark = ink in the maps")
    a = ap.parse_args()
    pairs = [q.rpartition("=")[::2] for q in a.pieces]
    for f in [Path(d) / q for d in (a.long, *(mesh for mesh, _ in pairs)) for q in ("x.tif", "y.tif", "z.tif", "meta.json")] + [Path(ink) for _, ink in pairs]:
        if not f.is_file():
            sys.exit(f"there is no file {f}")
    L, _, meta = surface(a.long)
    names, X, I, top = [], [], [], highest(ink for _, ink in pairs)
    for mesh, ink in pairs:
        S, _, m = surface(mesh)
        fits(ink, S, Path(mesh).name)
        if meta.get("volume_uuid") and m.get("volume_uuid") and meta["volume_uuid"] != m["volume_uuid"]:
            sys.exit(f"{mesh} lies in the scan {m['volume_uuid']}, the long surface in {meta['volume_uuid']}: use the meshes of one scan")
        names.append(Path(mesh).name), X.append(S), I.append(picture(ink, a.dark, top))
    K, W = places(L, X, a.near)
    M = carried(K, W, [x.shape[:2] for x in X], I, a.px)
    O = Path(a.out)
    O.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", M, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tofile(str(O))
    on = np.isfinite(L).all(-1)
    got = (M.reshape(K.shape[0], a.px, K.shape[1], a.px) > 0).mean((1, 3)) >= 0.5
    share = {n: round(float((K[on] == i).mean()), 4) for i, n in enumerate(names)}
    empty = {n: round(float(1 - got[on & (K == i)].mean()), 4) for i, n in enumerate(names) if (K == i).any()}  # the piece lies there, but its own map has nothing
    lies, has = (round(float(v[on].mean()), 4) for v in (K >= 0, got))
    O.with_suffix(".json").write_text(json.dumps(dict(px_a_node=a.px, near=a.near, papyrus_beside_a_piece=lies, papyrus_with_ink=has, from_piece=share, map_of_the_piece_empty=empty), indent=1), encoding="utf8")
    print(f"a piece lies on {lies:.1%} of the papyrus of the long surface; {has:.1%} got ink (on the rest the maps of the pieces are empty themselves); map {M.shape[1]} x {M.shape[0]} px")
    print("  " + ", ".join(f"{n} {v:.1%}" + (f" (its map is empty on {empty[n]:.0%} of it)" if empty.get(n, 0) >= 0.1 else "") for n, v in share.items()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
