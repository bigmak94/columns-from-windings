"""Single windings of a scroll joined to one long surface, together with their ink maps

    python join_windings.py OUT MESH[=MAP] [MESH[=MAP] ...] [--um 9.362] [--px 4] [--left]

MESH[=MAP]  a winding, or any piece of the scroll from a part of a turn to many turns: tifxyz (x.tif, y.tif, z.tif, meta.json), and its ink map (tif, png, jpg of any size) if there is one. All in the same scan and in the order of the
            scroll, from the inside or from the outside. They may overlap and end raggedly; a single one may be stored mirrored or upside down
OUT         long/          one tifxyz surface: reading direction to the right, top of the page above
            ink.tif        its ink map, --px pixels for every node (only if maps were given; 0 = nothing there)
            winding.tif    which winding every node comes from, counted in the order of reading (-1: hole)
            confidence.tif how sure the unrolling was of every node, if the windings bring such a file (0: hole)
            windings.json  the windings in the order of reading: where each one lies on the long surface, how much of its papyrus is there, and how well each seam fits
            look.png       the whole surface at a glance: the windings in two colours by turns, a line for every centimetre of height in the scan
            layout.npz     how everything was laid down; to_long() brings any place of a winding onto the long surface
flat_columns.py makes the columns out of long/ and ink.tif.

Unrolling programs and people deliver a scroll winding by winding, each flattened by itself: the rows of one do not go on in the next, and nobody can lay a column that runs over a seam. What happens here:
1. Which winding is further out, which way its rows are read, where the top is: all of this follows from the spiral. The writing stands on the inner side and goes on inwards.
2. Seams. Every row that ends is led on along its own bend, up to 1.1 mm, until it meets the next winding ON THE SAME SHEET (37 um across, and 4 % of the way it was led on: 81 um at most. The next sheet is usually 120 to 180 um away, but
   often nearer, so many rows have to say the same). At a tear a row may touch the winding BESIDE it instead of the one that goes on, one turn too early: at 104 of 1,531 seams of 15 public scrolls that is so for most of the rows that touch
   anything. These rows are found and left out: at a right seam a whole turn lies between the place where two windings lie beside each other and the place where they meet. Where the rows meet much further on than at the other seams (--gap),
   or not at all, the distance across the sheets is measured: if the next winding lies about twice as far away as neighbours do round there, one is missing in the list, and the program says so.
3. Tears. A winding of a damaged scroll falls into pieces that hang by nothing; every unrolling lays each of them down and turns it by itself. The papyrus is led on flat over the tear from both sides, up to 16 mm.
4. One turn and one shift for every piece, all found together from the seams, the tears and, weakly, the height at which the piece lies in the scroll (corrected for the lean of the scroll in the scan). The height keeps a hundred seams one
   after the other from drifting. Pieces that hang by neither a seam nor a tear are held by the sheets beside them in the roll: the next sheet further in lies one turn further on, and at the same height of the page. How long the turns are
   is measured where the papyrus hangs together all the way round; elsewhere they go on growing from there. (--as-laid: such pieces stay as far apart as the unrolling has put them, which over lost papyrus is a guess, and mostly too little.)
5. All pieces laid flat together: a coarse net over each of them, whose triangles keep the size and the shape that the fine grid has on the papyrus, up to a rotation of their own; seams and tears are springs that hold the pieces together.
   A narrow strip that was flattened by itself bends easily: only together with its neighbours does it lie right.
6. Everything is brought onto one grid. Between two nodes the straight line is taken, nothing is smoothed, holes stay holes; only slits of up to half a millimetre between two windings that go on in each other are closed.
Nothing here has learned anything, and no ink is needed."""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, median_filter
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, spsolve
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_ink import carried  # noqa: E402
from flat_columns import by_turns, fits, highest, in_words, number, order_of, picture, raster, sheets_beside, surface, turn_lengths, turns_on  # noqa: E402

SAME, REACH = 37.0, 1100.0  # um: across the sheet at a seam; how far a row is led on
NET, FAR = 150000, 100.0  # nodes of the coarse net (about); mm over which the height in the scroll holds the sheet: a bend that is longer than this follows the scroll, a shorter one the papyrus
FIRM, WEAK = dict(shift=1.0), dict(turn=1.0, shift=1.5)  # mm and degrees by which a seam between stiff pieces may be wrong, and the height in the scroll
BESIDE, GRID = 1.5, 5.0  # mm by which the distance to the sheet beside it, one turn further on, may be wrong; and the distance that the unrolling has left between two loose pieces
TORN, LEAST, GAP = 2.0, 0.25, 16000.0  # stretched more than this: torn; cm2 of a piece that is laid by itself; um of the widest tear over which two pieces are held
TAIL = 8  # nodes from which the bend at the end of a row is taken
LATE = 0.3  # mm that the rows may go on beyond their end before they meet the next winding, more than at the other seams, without anybody asking whether one is missing. Right seams stay within .03 mm in 93 of 100; with one missing it is .35 to .94 mm (237 windings of 15 scrolls)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def steps(X):
    """voxels between two nodes along a row and down the page"""
    return tuple(float(quiet(np.nanmedian, np.linalg.norm(np.diff(X, axis=k), axis=-1))) for k in (1, 0))


def turns(X):
    """how many times a piece goes round the scroll: how often the direction of its rows turns round"""
    q = X[:, :: max(1, X.shape[1] // 120), :2]
    d = unit(np.diff(q, axis=1))
    ok = np.isfinite(d[..., 0]).sum(0) >= 5
    if ok.sum() < 5:
        return 1.0
    m = quiet(np.nanmean, d, 0)[ok]
    a = np.unwrap(np.arctan2(m[:, 1], m[:, 0]))
    return max(abs(a[-1] - a[0]) / 2 / np.pi, 0.05)


# ------------------------------------------------------------------ 1. how the pieces are read


def middle(G):
    """the middle of the scroll at every height: heights, x and y"""
    P = np.concatenate([X[::7, ::7][np.isfinite(X[::7, ::7, 0])] for X in G])
    z = np.linspace(*np.percentile(P[:, 2], [1, 99]), 13)
    k = np.clip(np.digitize(P[:, 2], z) - 1, 0, 11)
    m = np.array([np.median(P[k == i][:, :2], 0) if (k == i).sum() > 50 else [np.nan] * 2 for i in range(12)])
    ok = np.isfinite(m[:, 0])
    return (z[:-1] + z[1:])[ok] / 2, m[ok]


def outwards(P, mid):
    return P[..., :2] - np.stack([np.interp(np.nan_to_num(P[..., 2]), mid[0], mid[1][:, i]) for i in (0, 1)], -1)


def further_in(A, B, mid, near):
    """share of the places of A beside which B (on another sheet) lies nearer to the middle of the scroll; how many places"""
    p, q = (X[::3, ::3][np.isfinite(X[::3, ::3, 0])] for X in (A, B))
    d, j = cKDTree(q).query(p, distance_upper_bound=4 * near)
    k = np.isfinite(d) & (d > near)
    if k.sum() < 20:
        return 0.5, 0
    a, b = (np.linalg.norm(outwards(v, mid), axis=-1) for v in (p[k], q[j[k]]))
    return float((b < a).mean()), int(k.sum())


def way_round(X, mid):
    """which way round the scroll the columns of a winding run: share of its papyrus at which they run against the clock, seen from high z"""
    e, u = outwards(X[::4], mid), quiet(np.gradient, X[::4], axis=1)
    s = e[..., 0] * u[..., 1] - e[..., 1] * u[..., 0]
    return float((s[np.isfinite(s)] > 0).mean()) if np.isfinite(s).any() else 0.5


# ------------------------------------------------------------------ 2. seams


def tail(X, um):
    """the right ends of the rows of X: row, column, place, direction along the row, bend (per voxel), direction down the page"""
    ok = np.isfinite(X[..., 0])
    r = np.flatnonzero(ok.sum(1) >= TAIL)
    c = ok.shape[1] - 1 - ok[r, ::-1].argmax(1)
    k = np.arange(TAIL)
    P = X[r[:, None], np.maximum(c[:, None] - k, 0)]
    w = (np.isfinite(P[..., 0]) & (c[:, None] >= k)).astype(float)
    good = w.sum(1) >= TAIL - 2
    r, c, P, w = r[good], c[good], np.nan_to_num(P[good]), w[good]
    if not len(r):
        return r, c, *[np.zeros((0, 3))] * 4
    D = np.stack([np.ones(TAIL), -k, k**2], 1).astype(float)  # a parabola through the last nodes of the row
    q = np.linalg.solve(np.einsum("ni,ij,ik->njk", w, D, D), np.einsum("ni,ij,nid->njd", w, D, P))
    down = quiet(np.nanmean, np.stack([quiet(np.gradient, X[:, max(0, c.min() - 4) :], axis=0)[r, np.maximum(c - i, 0) - max(0, c.min() - 4)] for i in range(4)]), 0)
    q, down = np.concatenate([q[:, 1:], down[:, None]], 1), None
    # the rows above and below end in the same direction if they end at the same place
    top, n = np.zeros_like(q), np.zeros(len(q))
    for i in range(-4, 5):
        j = np.clip(np.arange(len(r)) + i, 0, len(r) - 1)
        m = (np.abs(r[j] - r) == abs(i)) & (np.abs(c[j] - c) <= 2) & np.isfinite(q[j]).all((1, 2))
        top[m] += q[j[m]]
        n[m] += 1
    ok = n > 0
    q = top[ok] / n[ok, None, None]
    r, c = r[ok], c[ok]
    long = np.linalg.norm(q[:, 0], axis=1, keepdims=True)
    fu = q[:, 0] / long
    bend = 2 * q[:, 1] / long**2
    bend -= (bend * fu).sum(1, keepdims=True) * fu
    size = np.linalg.norm(bend, axis=1, keepdims=True)
    bend *= np.minimum(1, um / 1400 / np.maximum(size, 1e-9))  # never a tighter bend than a radius of 1.4 mm
    fv = unit(q[:, 2] - (q[:, 2] * fu).sum(1, keepdims=True) * fu)
    return r, c, X[r, c], fu, bend, fv


def meet(A, B, um):
    """where the rows of A that end on the right go on in B: places in A's plane and in B's plane (column, row), the ends themselves (column, row), how far beyond them (voxels), and for how many ends of rows it was asked"""
    r, c, p, fu, bend, fv = tail(A, um)
    (a, b), first = steps(A), max(8, int(B.shape[1] / 2 / max(turns(B), 0.5)))
    ok = np.isfinite(B[:, :first, 0])
    rb, cb = np.nonzero(ok)
    if len(r) < 5 or len(rb) < 50:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), len(r)
    tree, sb, left = cKDTree(B[rb, cb]), steps(B), np.arange(len(r))
    U, V, E, S = [], [], [], []
    for s in np.arange(0, REACH / um, 0.4 * a):  # the nearest place at which B begins
        q = p[left] + fu[left] * s + bend[left] * s**2 / 2
        along = unit(fu[left] + bend[left] * s)
        d, j = tree.query(q, distance_upper_bound=1.2 * max(sb))
        there = np.isfinite(d)
        e = np.where(there[:, None], B[rb[np.where(there, j, 0)], cb[np.where(there, j, 0)]] - q, np.inf)
        with np.errstate(invalid="ignore"):
            du, dv, dn = (np.abs((e * f).sum(1)) for f in (along, fv[left], np.cross(along, fv[left])))
            k = there & (dn < SAME / um + 0.04 * s) & (du < 0.6 * sb[0]) & (dv < 0.6 * sb[1])
        i, e, jj = left[k], e[k], j[k]
        u, v = s + (e * along[k]).sum(1), (e * fv[left][k]).sum(1)
        U.append(np.stack([c[i] + u / a, r[i] + v / b], 1)), V.append(np.stack([cb[jj], rb[jj]], 1).astype(float)), E.append(np.stack([c[i], r[i]], 1).astype(float)), S.append(u)
        left = left[~k]
        if not len(left):
            break
    return np.concatenate(U), np.concatenate(V), np.concatenate(E), np.concatenate(S), len(r)


def rigid(a, b):
    """turn (radians) and shift that lay b onto a, the worst pairs left out step by step; how far each pair stays apart"""
    w = np.ones(len(a), bool)
    for _ in range(10):
        ma, mb = a[w].mean(0), b[w].mean(0)
        x, y = a[w] - ma, b[w] - mb
        t = np.arctan2((y[:, 0] * x[:, 1] - y[:, 1] * x[:, 0]).sum(), (x * y).sum())
        r = np.linalg.norm((b - mb) @ spin(t).T + ma - a, axis=1)
        w = r < max(3 * np.median(r[w]), 3.0)
    return t, w, r


def spin(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def beside(A, B, T, um, La, Lb, near=(64, 128), least=30):
    """a row that breaks off at a tear may touch B BESIDE it, one turn too early; a handful of such rows is enough to lay a whole winding on top of its neighbour. -> which places of T are such ones. At a right seam a whole turn lies between the
    place where A and B lie beside each other and the place where they meet; at a wrong one nothing. The two pieces themselves are asked; where they lie beside each other nowhere, all the papyrus of A and B round that height
    """
    bad, sa, sb = np.zeros(len(T), bool), steps(A)[0], steps(B)[0]
    p, q = (np.argwhere(np.isfinite(X[..., 0])) for X in (A, B))
    thin = max(1, len(p) // 60000)
    p, q = p[::thin], q[:: max(1, len(q) // 300000)]
    d, j = cKDTree(B[tuple(q.T)]).query(A[tuple(p.T)], distance_upper_bound=800 / um)
    k = np.isfinite(d) & (d > 60 / um)
    p, q = p[k], q[j[k]]
    e, n = B[tuple(q.T)] - A[tuple(p.T)], unit(np.cross(*(quiet(np.gradient, A, axis=i) for i in (1, 0))))[tuple(p.T)]
    h = (e * n).sum(1)
    k = np.abs(h) > 0.8 * np.linalg.norm(e, axis=1)  # across the sheet, not along it
    p, q, inside = p[k], q[k], h[k] < 0  # sorted by rows, as argwhere gives them
    along, quarter, i_, j_ = p[:, 1] * sa - q[:, 1] * sb, A.shape[1] * sa / max(turns(A), 1) / 4, La[tuple(p.T)], Lb[tuple(q.T)]
    for i, l in np.unique(T[:, [0, 5]], axis=0):
        g, wide = (i_ == i) & (j_ == l), near[0]
        if g.sum() < max(least, 0.1 * min((La == i).sum(), (Lb == l).sum()) / thin) or inside[g].mean() < 0.8:
            g, wide = inside, near[1]
        row, far = p[g, 0], along[g]
        for t in np.flatnonzero((T[:, 0] == i) & (T[:, 5] == l)) if len(row) >= least else ():
            u, v = np.searchsorted(row, [T[t, 4] - wide, T[t, 4] + wide])
            f = far[u:v] if v - u >= least else far
            bad[t] = np.mean(np.abs(f - (T[t, 1] - T[t, 6])) < quarter) > 0.5
    return bad


def seam(A, B, um, La=None, Lb=None):
    """A and B, both as they are read, B after A: places that are the same papyrus, and how well A and B meet. A row for every place: piece of A, place in the plane of A (voxels), the node of A it hangs on (column, row); the same for B; is
    it the end of a row of A (or the beginning of one of B), how far beyond that end (voxels)"""
    sa, sb = steps(A), steps(B)
    a1, b1, e1, g1, n1 = meet(A, B, um)
    b2, a2, e2, g2, n2 = meet(B[:, ::-1], A[:, ::-1], um)  # and from the beginning of B back
    for X, q in ((A, a2), (B, b2), (B, e2)):
        q[:, 0] = X.shape[1] - 1 - q[:, 0]
    a, b, ea, eb = np.r_[a1, a2], np.r_[b1, b2], np.r_[e1, a2], np.r_[b1, e2]
    look = lambda L, q: np.ones(len(q)) if L is None else L[q[:, 1].astype(int), q[:, 0].astype(int)]
    T = np.c_[look(La, ea), a * sa, ea, look(Lb, eb), b * sb, eb, np.r_[np.ones(len(a1)), np.zeros(len(a2))], np.r_[g1, g2]].reshape(-1, 12)
    keep = np.zeros(len(T), bool)
    for i, j in np.unique(T[:, [0, 5]], axis=0):  # what does not go with the other places of the same two pieces has met another sheet
        k = np.flatnonzero((T[:, 0] == i) & (T[:, 5] == j))
        if len(k) >= 8:
            keep[k[rigid(T[k, 1:3], T[k, 6:8])[1]]] = True
    T = T[keep]
    bad = beside(A, B, T, um, La, Lb) if La is not None and len(T) else np.zeros(len(T), bool)
    T = T[~bad]
    return T, dict(beside=int(bad.sum()), ends_of_rows=n1 + n2, go_on=round(float(len(T) / max(n1 + n2, 1)), 3), gap_mm=round(float(np.median(T[:, 11]) * um / 1000), 3) if len(T) else None)


def apart(A, B, um):
    """how far across the sheet B lies from A in the middle, where the two lie on each other (voxels); at how many places that was measured"""
    u, v = (quiet(np.gradient, A, axis=k)[2::4, 2::4] for k in (1, 0))
    P, N, q = A[2::4, 2::4], unit(np.cross(u, v)), B[np.isfinite(B[..., 0])]
    on = np.isfinite(N[..., 0]) & np.isfinite(P[..., 0])
    d, j = cKDTree(q).query(P[on], distance_upper_bound=600 / um)
    there = np.isfinite(d)
    h = np.abs(((q[j[there]] - P[on][there]) * N[on][there]).sum(1))
    h = h[d[there] ** 2 - h**2 < max(steps(A)) ** 2]
    return float(np.median(h)) if len(h) else np.nan, len(h)


def times_as_far(G, k, um, known, least=200):
    """how much farther winding k + 1 lies from winding k than neighbours do round there. None if that cannot be told. known: what has been measured already"""
    for i in range(max(0, k - 4), min(len(G) - 1, k + 5)):
        known[i] = known[i] if i in known else apart(G[i], G[i + 1], um)
    d = {i: v for i, (v, n) in known.items() if n >= least and abs(i - k) <= 4}
    here = d.pop(k, None)
    return None if here is None or not d else float(here / np.median(list(d.values())))


# ------------------------------------------------------------------ 3. pieces of papyrus that hang together, and what holds them


def parts(X, um):
    """a winding of a damaged scroll falls into pieces that hang by nothing. -> number of the piece for every node (0: hole); what is smaller than LEAST goes with the nearest larger one"""
    (a, b), ok = steps(X), np.isfinite(X[..., 0])
    I = np.zeros((2 * X.shape[0] - 1, 2 * X.shape[1] - 1), np.uint8)
    I[::2, ::2] = ok
    with np.errstate(invalid="ignore"):
        I[::2, 1::2], I[1::2, ::2] = (np.linalg.norm(np.diff(X, axis=k), axis=-1) < TORN * s for k, s in ((1, a), (0, b)))
    n, L = cv2.connectedComponents(I, connectivity=4, ltype=cv2.CV_32S)
    L = L[::2, ::2]
    size = np.bincount(L.ravel(), minlength=n) * a * b * (um / 1e4) ** 2
    size[0] = 0
    big = np.flatnonzero(size >= LEAST)
    big = big if len(big) else [size.argmax()]
    new = np.zeros(n, np.int32)
    new[big] = 1 + np.arange(len(big))
    M = new[L]
    lost = ok & (M == 0)
    if lost.any():
        i, j = distance_transform_edt(M == 0, return_distances=False, return_indices=True)
        M[lost] = M[i[lost], j[lost]]
    return M


def across(X, L, um):
    """places on both sides of a tear within one winding, written down as in seam(); the last number is the width of the tear. The papyrus is led on flat from one side to the other"""
    a, b = steps(X)
    out = []
    for flip in (False, True):  # from the upper piece down, from the lower piece up
        Y, K = (X[::-1], L[::-1]) if flip else (X, L)
        R, C = K.shape
        for c in range(2, C - 2, max(1, C // 200)):
            r = np.flatnonzero(K[:, c])
            for k in np.flatnonzero(K[r[1:], c] != K[r[:-1], c]):
                r1, r2 = r[k], r[k + 1]
                i, j = K[r1, c], K[r2, c]
                if (r2 - r1) * b * um > GAP or r1 < 6:
                    continue
                s = [(q, c + d) for d in (-2, -1, 0, 1, 2) for q in (r1 - 12, r1) if q >= 0 and K[max(q, 0), c + d] == i]
                near = Y[max(0, r1 - 12) : r1 + 1, c - 2 : c + 3][K[max(0, r1 - 12) : r1 + 1, c - 2 : c + 3] == i]
                if len(near) < 15 or len(s) < 4:
                    continue
                p = Y[r1, c]
                gr, gc = np.nonzero(K[max(0, r1 - 12) : r1 + 1, c - 2 : c + 3] == i)  # the plane of the last nodes
                D = np.stack([np.ones(len(gr)), gc - 2, gr - (r1 - max(0, r1 - 12))], 1)
                q = np.linalg.lstsq(D, near, rcond=None)[0]
                fu = unit(q[1])
                fv = unit(q[2] - (q[2] @ fu) * fu)
                r0, c0 = max(0, r2 - 15), max(0, c - 40)
                W = Y[r0 : r2 + 16, c0 : c + 41]
                m = K[r0 : r2 + 16, c0 : c + 41] == j
                e = W[m] - p
                du, dv = e @ fu, e @ fv
                t = (np.abs(du) + 0.2 * np.abs(dv)).argmin()
                if abs(du[t]) > a or dv[t] < -2 * b or dv[t] * um > GAP:
                    continue
                y, x = (v[m][t] for v in np.mgrid[r0 : r0 + m.shape[0], c0 : c0 + m.shape[1]])
                one, two = [c * a + du[t], r1 * b + dv[t], c, r1], [x * a, y * b, x, y]
                if flip:
                    one, two = ((u, (R - 1) * b - v, q, R - 1 - s_) for u, v, q, s_ in (one, two))
                out.append((i, *one, j, *two, 0, max(dv[t], 0)))
    return np.array(out, float).reshape(-1, 12)


def upright(G, Ls, sign, mid):
    """height in the scroll of any place: z, less what comes from the scroll leaning (and bending) in the scan. A leaning scroll rises and falls once in every turn; which way it leans is found from all pieces together"""
    F, f = np.zeros((6, 6)), np.zeros(6)
    P = np.concatenate([X[::9, ::9][np.isfinite(X[::9, ::9, 0])] for X in G])
    zm, zs = float(np.median(P[:, 2])), float(np.ptp(np.percentile(P[:, 2], [2, 98])) / 2)

    def terms(p):
        e = outwards(p, mid)
        t = ((p[..., 2] - zm) / zs)[..., None]
        return np.concatenate([e, e * t, e * t**2], -1)

    for X, L in zip(G, Ls):
        Y, K = X[::6, ::6], L[::6, ::6]
        for i in range(1, L.max() + 1):
            r, c = np.nonzero(K == i)
            if len(r) < 60:
                continue
            D = np.stack([np.ones(len(r)), r, c], 1).astype(float)
            Q = np.linalg.qr(D)[0]
            E, z = terms(Y[r, c].astype(float)), Y[r, c, 2].astype(float)
            E, z = E - Q @ (Q.T @ E), z - Q @ (Q.T @ z)
            F += E.T @ E
            f += E.T @ z
    lean = np.linalg.solve(F + np.eye(6) * 1e-4 * np.trace(F), f)
    ways = [lean[:2] + k * lean[2:4] + k * k * lean[4:] for k in np.linspace(-1, 1, 9)]
    return lambda p: sign * (p[..., 2] - terms(p) @ lean), np.degrees(np.arctan([np.linalg.norm(np.mean(ways, 0)), max(np.linalg.norm(w - np.mean(ways, 0)) for w in ways)]))


def should_be(mid, T, sure):
    """how long the turns should be. T: as the pieces lie now, for every place mid along the scroll; sure: does the papyrus hang together there all the way round to the next turn? Where it does, T counts. Elsewhere the pieces lie where the
    unrolling has put them, and what it leaves free for lost papyrus is a guess: there the turns go on growing as they do in the sure ones beside them. None: too few sure turns"""
    step, ok = mid[1] - mid[0], median_filter(sure.astype(float), 3) > 0.5
    k = np.flatnonzero(ok)
    if len(k) * step < 2 * np.median(T):
        return None
    N = T
    for _ in range(6):  # in which turn a place lies hangs on the length of the turns
        turn = np.r_[0, np.cumsum(step / ((N[1:] + N[:-1]) / 2))]

        def on(e):
            """length of a turn at the last sure place, and by how much it grows from turn to turn: the middle one of all that the sure turns next to it say"""
            far = np.abs(turn[k] - turn[e])
            i, j = np.meshgrid(k[far < 12], k[far < 12])
            m = turn[j] - turn[i] > 1.5
            grow = float(np.clip(np.median((T[i] - T[j])[m] / (turn[j] - turn[i])[m]), 0.3, 3)) if m.sum() > 20 else 1.2
            w = k[far < 6]
            return np.median(T[w] + grow * (turn[w] - turn[e])), grow

        (a, g), (b, h), new = on(k[0]), on(k[-1]), np.interp(np.arange(len(T)), k, T[k])
        new[: k[0]] = a + g * (turn[k[0]] - turn[: k[0]])
        new[k[-1] + 1 :] = np.maximum(b - h * (turn[k[-1] + 1 :] - turn[k[-1]]), 5)
        done, N = np.abs(new - N).max() < 0.1, new
        if done:
            break
    return N


def apart_by(xo, xi, h, same, least):
    """by how many mm the inner one of two sheets that lie beside each other in the roll has to lie further on than the outer one: one turn, or several where the sheets between them are torn away. xo, xi: where both lie now, mm; h: how far
    they are from each other in the scroll; same: does the papyrus hang together from one to the other? least: turns between the two, more than one where a winding is missing in the list -> mm for every pair, length of the turns as it is and as it should be, by how many mm every pair is off now; None: nobody can say
    """
    if not len(xo):
        return None
    lo = min(xo.min(), xi.min())
    T = turn_lengths(xo - lo, np.where(least > 1, np.nan, xi - xo), max(xo.max(), xi.max()) - lo)
    if T is None:
        return None
    mid, T, places = T
    right = np.abs((xi - xo) / np.interp(xo - lo, mid, T) - 1) < 0.1
    N = should_be(mid, T, np.array([right[k].sum() >= 20 and same[k][right[k]].mean() > 0.5 for k in places]))
    if N is None:
        return None
    off = turns_on(xo - lo, xi - xo, h, mid, N, places, least)[0]
    return xi - xo - off, T, N, off


def along(x, held, moved, step=25):
    """by how much does something at x (mm along the scroll) that nothing holds have to be moved, when what is held has been moved? By as much as that which lies there; beyond its end, as the last of it. Whatever stayed behind would lie in the
    middle of other windings. held: where the others were, mm, moved: by how much they were moved"""
    k = np.floor(held / step).astype(int)
    u = np.unique(k)
    return np.interp(x, (u + 0.5) * step, [np.median(moved[k == i]) for i in u])


def held(G, Ls, S, high, um, say, sheets=True):
    """one turn and one shift for every piece of every winding, from everything that holds them together. -> pieces: (winding, number), middle in the plane of the winding, turn, place on the common plane; the tears; and pairs of places on
    sheets that lie beside each other: the outer ones (winding, row, column), the inner ones, how far they are from each other, whether the papyrus hangs together from one to the other, how much the pair counts, how many turns lie between the two at least; and for every piece the number of the groups that hang together or that the sheets beside them hold
    """
    mm = 1000 / um
    st = [steps(X) for X in G]
    names = [(k, i) for k, L in enumerate(Ls) for i in range(1, L.max() + 1)]
    at = {q: n for n, q in enumerate(names)}
    n = len(names)
    m, turn, loose, y0, area = np.zeros((n, 2)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for (k, i), q in at.items():
        r, c = np.nonzero(Ls[k][::4, ::4] == i)
        r, c = (r * 4, c * 4) if len(r) >= 30 else np.nonzero(Ls[k] == i)
        uv, h = np.stack([c * st[k][0], r * st[k][1]], 1), high(G[k][r, c].astype(float))
        m[q], y0[q], area[q] = uv.mean(0), h.mean(), (Ls[k] == i).sum()
        g = np.linalg.lstsq(np.c_[np.ones(len(r)), uv - m[q]], h, rcond=None)[0]
        wide = 4 * uv[:, 0].std() / mm  # a wave of 2 mm on a piece as wide as this turns it by so much
        turn[q], loose[q] = np.arctan2(g[1], g[2]), max(np.radians(WEAK["turn"]), 2 / max(wide, 1))
        if abs(turn[q]) > 0.35 or loose[q] > 0.35:  # too small to say how it is turned
            turn[q], loose[q] = 0.0, 0.35
    # places that are the same papyrus: over the seams, and over tears
    I, J, A, B, W = [], [], [], [], []

    def add(i, j, a, b, s):
        keep = np.unique(np.linspace(0, len(a) - 1, 60).astype(int))
        I.extend([i] * len(keep)), J.extend([j] * len(keep)), A.extend(a[keep]), B.extend(b[keep])
        W.extend(np.broadcast_to(s, len(a))[keep] * np.sqrt(max(len(keep) / 5, 1)))  # places beside each other are wrong in the same way: five of them count, not sixty

    x0 = np.zeros(len(G))
    for k, (T, _) in enumerate(S):
        x0[k + 1] = x0[k] + (np.median(T[:, 1] - T[:, 6]) if len(T) >= 20 else (G[k].shape[1] - 1) * st[k][0])
        for i, j in np.unique(T[:, [0, 5]], axis=0) if len(T) else []:
            e = T[(T[:, 0] == i) & (T[:, 5] == j)]
            e = e[np.argsort(e[:, 2])]
            add(at[k, int(i)], at[k + 1, int(j)], e[:, 1:3], e[:, 6:8], FIRM["shift"] * mm)
    ties, tears = 0, []
    for k, (X, L) in enumerate(zip(G, Ls)):
        T = across(X, L, um) if L.max() > 1 else np.zeros((0, 12))
        tears.append(T)
        for i, j in np.unique(T[:, [0, 5]], axis=0) if len(T) else []:
            e = T[(T[:, 0] == i) & (T[:, 5] == j)]
            if len(e) >= 4:
                add(at[k, int(i)], at[k, int(j)], e[:, 1:3], e[:, 6:8], FIRM["shift"] * mm + 0.1 * e[:, 11])
                ties += 1
    I, J, A, B, W = np.array(I, int), np.array(J, int), np.array(A).reshape(-1, 2), np.array(B).reshape(-1, 2), np.array(W)
    main_ = np.array([max((q for q in range(n) if names[q][0] == k), key=lambda q: area[q]) for k, _ in names])

    def spun(th, q, v):
        s, o = np.sin(th[q]), np.cos(th[q])
        return np.stack([o * v[:, 0] - s * v[:, 1], s * v[:, 0] + o * v[:, 1]], 1)

    def settled(th, c, side=None):
        """turns and shifts from everything that holds the pieces. side: for sheets beside each other (outer piece, place on it, inner piece, place on it, mm by which that one lies further on or None, how much it counts)"""
        for step in range(25 if side else 60):
            free = 1.0 if side else min(1.0, max(step - 5, 0.01) / 10)  # first the places, then little by little the turns
            pa, pb = spun(th, I, A - m[I]), spun(th, J, B - m[J])
            e = (c[I] + pa) - (c[J] + pb)
            far = np.linalg.norm(e, axis=1)
            w = 1 / W * np.sqrt(np.minimum(1, 2 * mm / np.maximum(far, 1e-9)))  # what is off by more than 2 mm counts less and less
            k, l = np.arange(len(I)), len(I)
            rows, cols, vals = [], [], []
            for d in (0, 1):  # x and y of every pair
                for q, sg, p in ((I, 1, pa), (J, -1, pb)):
                    rows += [k + d * l] * 2
                    cols += [q, n + 2 * q + d]
                    vals += [sg * (-p[:, 1] if d == 0 else p[:, 0]) * w, np.full(l, sg) * w]
            y = [-e[:, 0] * w, -e[:, 1] * w]
            r0 = 2 * l
            soft = [  # weakly: upright, at its height, beside the largest piece of the winding as the unrolling has laid it
                (np.arange(n), 1 / loose / free, (turn - th) / loose / free),
                (n + 2 * np.arange(n) + 1, np.full(n, 1 / WEAK["shift"] / mm), (y0 - c[:, 1]) / WEAK["shift"] / mm),
            ]
            for q, v, z in soft:
                rows.append(r0 + np.arange(n)), cols.append(q), vals.append(v), y.append(z)
                r0 += n
            away = (c[:, 0] - c[main_, 0]) - (m[:, 0] - m[main_, 0])
            v = 1 / GRID / mm * (np.sqrt(np.minimum(1, GRID * mm / np.maximum(np.abs(away), 1e-9))) if side else np.ones(n))
            for q, sg in ((np.arange(n), 1), (main_, -1)):
                rows.append(r0 + np.arange(n)), cols.append(n + 2 * q), vals.append(sg * v)
            y.append(-away * v)
            r0 += n
            if side:
                po, a, pi, b, goal, sure = side
                qo, qi = spun(th, po, a - m[po]), spun(th, pi, b - m[pi])
                for d, to in ((0, goal), (1, 0.0)):  # so far along, and at the same height of the page
                    if to is None:
                        continue
                    e = (c[pi, d] + qi[:, d] - c[po, d] - qo[:, d]) / mm - to
                    w = np.sqrt(sure * np.minimum(1, 2 / np.maximum(np.abs(e), 1e-9)))
                    k = r0 + np.arange(len(e))
                    for q, sg, p in ((pi, 1, qi), (po, -1, qo)):
                        rows += [k, k]
                        cols += [q, n + 2 * q + d]
                        vals += [sg * (-p[:, 1] if d == 0 else p[:, 0]) * w / mm, sg * w / mm]
                    y.append(-e * w)
                    r0 += len(e)
            rows.append(np.array([r0])), cols.append(np.array([n])), vals.append(np.array([1 / mm])), y.append(np.zeros(1))  # the first piece stays where it is
            M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0 + 1, 3 * n)).tocsr()
            d = spsolve((M.T @ M + identity(3 * n) * 1e-9).tocsc(), M.T @ np.concatenate(y))
            th, c = th + np.clip(d[:n], -0.2, 0.2), c + d[n:].reshape(n, 2)
            if step > (5 if side else 15) and np.abs(d[n:]).max() < 0.05 * mm and np.abs(d[:n]).max() < 1e-3:
                break
        return th, c

    th, c = settled(turn.copy(), np.stack([m[:, 0] + x0[[k for k, _ in names]], y0], 1))

    # the sheets beside each other in the roll: the inner one lies one turn further on. That holds pieces that hang by nothing else
    beside, words = None, ""
    if sheets:
        near = sheets_beside(G, um)

        def piece(v):
            """number of the piece a place lies on, -1: on none (a remnant, or nothing is there)"""
            p, there = np.full(len(v), -1), np.isfinite(v).all(1)
            for k in np.unique(v[there, 0]).astype(int):
                q = np.flatnonzero(there & (v[:, 0] == k))
                l = Ls[k][tuple(v[q, 1:].astype(int).T)]
                p[q] = np.where(l > 0, at[k, 1] + l - 1, -1)
            return p

        there = np.stack([(piece(v[:, :3]) >= 0) & (piece(v[:, 3:6]) >= 0) for v in near])
        out, inn = (np.concatenate([near[0][there[0]][:, i], near[1][there[1]][:, j]]).astype(int) for i, j in ((slice(0, 3), slice(3, 6)), (slice(3, 6), slice(0, 3))))
        h = np.concatenate([near[q][there[q]][:, 6] for q in (0, 1)])
        (po, a), (pi, b) = ((piece(v.astype(float)), v[:, [2, 1]] * np.array(st)[v[:, 0]]) for v in (out, inn))
        groups, hang = connected_components(coo_matrix((np.ones(len(I)), (I, J)), (n, n)), directed=False)
        _, k, many = np.unique(po * n + pi, return_inverse=True, return_counts=True)
        many = many[k]
        sure = np.where(many >= 8, np.minimum(5, many / 12) / many, 0) / BESIDE**2  # two pieces beside each other: as if five places had been measured, however many there are
        k = sure > 0
        tied = connected_components(coo_matrix((np.ones(k.sum()), (hang[po[k]], hang[pi[k]])), (groups, groups)), directed=False)[1][hang]
        least = np.ones(len(h), int)
        for k, (_, info) in enumerate(S):
            if info.get("one_missing"):
                least += ((out[:, 0] <= k) & (inn[:, 0] > k)) * max(1, round(info["times_as_far"]) - 1)
        beside, was = (out, inn, h, hang[po] == hang[pi], sure, least, tied), c.copy()
        for lap in range(5):
            goal = apart_by(*((c[p, 0] + spun(th, p, v - m[p])[:, 0]) / mm for p, v in ((po, a), (pi, b))), h, beside[3], least)
            if not goal:  # too little papyrus lies beside other papyrus to say how long a turn is
                beside = None
                break
            if lap == 0:
                size = np.array([np.prod(st[k]) for k, _ in names]) * area / 100 / mm**2  # cm2
                most = np.bincount(hang, size).argmax()
                loose_ = (hang != most) & (tied == tied[hang == most][0])
                e = np.abs(goal[2] - goal[1])
                if loose_.any():
                    words = f". {loose_.sum()} pieces ({size[loose_].sum():.0f} cm2) hang by nothing but the sheets beside them in the roll" + (
                        f"; where no papyrus goes all the way round, the turns were up to {e.max():.0f} mm too short or too long before that" if (e > np.maximum(2, 0.03 * goal[1])).mean() > 0.02 else ""
                    )
            # papyrus that hangs together keeps its length: where it says that such a sheet lies far off, the pair is wrong and not the papyrus
            wrong = (hang[po] == hang[pi]) & (np.abs(goal[3]) > 0.1 * goal[1].min())
            th, c = settled(th, c, (po, a, pi, b, goal[0], np.where(wrong, 0, sure)))
            if np.abs(goal[2] - goal[1]).max() < 1:
                break
        if beside:  # a winding that nothing holds goes along with the one beside it
            there = tied == tied[hang == most][0]
            q = np.flatnonzero(~there & ~there[main_])
            c[q, 0] = was[q, 0] + along(was[main_[q], 0] / mm, was[there, 0] / mm, (c - was)[there, 0])
    off = np.linalg.norm((c[I] + spun(th, I, A - m[I])) - (c[J] + spun(th, J, B - m[J])), axis=1) / mm if len(I) else np.zeros(1)
    say(
        f"{len(G)} windings fall into {n} pieces that hang together ({LEAST} cm2 and more), {ties // 2 or ties} pairs of them held over tears; with one turn and one shift for each piece the same papyrus lies {np.median(off):.2f} mm apart in the middle{words}"
    )
    return names, m, th, c, tears, beside


# ------------------------------------------------------------------ 5. all pieces laid flat together


class Net:
    """a coarse net over every piece. Node (I, J) lies at row (I - 1) * n and column (J - 1) * n of the grid of its winding"""

    def __init__(s, n, of, shape):
        s.n, s.of, s.shape = n, of, shape
        s.key, s.first, s.tri = [], [0], [0]

    def places(s, piece, column, row, on_column, on_row):
        """four nodes and their shares for places (column, row) that hang on the nodes (on_column, on_row) of the fine grid: straight on beyond the edge of the triangle"""
        n = s.n
        I, J = np.asarray(on_row).astype(int) // n + 1, np.asarray(on_column).astype(int) // n + 1
        x, y = np.asarray(column) / n - (J - 1), np.asarray(row) / n - (I - 1)
        up = x >= y  # the triangle over the diagonal
        w = np.stack([np.where(up, 1 - x, 1 - y), np.where(up, x - y, 0), np.where(up, 0, y - x), np.where(up, y, x)], 1)
        q = np.stack([s.number(piece, I + d, J + e) for d, e in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
        return q, w

    def at(s, p):
        """row and column of all nodes of one piece in the grid of its winding"""
        i, j = np.divmod(s.key[p], s.shape[s.of[p][0]][1] // s.n + 4)
        return np.stack([(i - 1) * s.n, (j - 1) * s.n], 1).astype(np.float32)

    def number(s, piece, I, J):
        out = np.zeros(np.shape(I), int)
        for p in np.unique(piece):
            m = piece == p
            w = s.shape[s.of[p][0]][1] // s.n + 4
            k = np.searchsorted(s.key[p], I[m] * w + J[m])
            assert (s.key[p][np.minimum(k, len(s.key[p]) - 1)] == I[m] * w + J[m]).all()
            out[m] = s.first[p] + k
        return out


def nets(G, Ls, of, m, th, c, high, um):
    """the coarse net: its nodes where turning and shifting have laid them, the triangles with the shape they have on the papyrus, their weight, and for every node its height in the scroll and how much papyrus says so (mm, mm2)"""
    fine, mm = sum(int((L > 0).sum()) for L in Ls), 1000 / um
    N = Net(int(np.clip(np.ceil(np.sqrt(fine / NET)), 6, 16)), of, [X.shape for X in G])
    n, start, T, D, W, H, K = N.n, [], [], [], [], [], []
    at = {q: p for p, q in enumerate(of)}
    for k, (X, L) in enumerate(zip(G, Ls)):
        a, b = steps(X)
        h, w, most = L.shape[0] // n + 4, L.shape[1] // n + 4, L.max() + 1
        cell = lambda r, c_, l: (l * h + r // n + 1) * w + c_ // n + 1
        count = lambda r, c_, l, v=None: np.bincount(cell(r, c_, l), v, most * h * w)
        r, q = np.nonzero(L)
        l = L[r, q]
        here = count(r, q, l)
        near = sum(count(np.maximum(r + i, -n), np.maximum(q + j, -n), l) for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))
        level = high(X[r, q].astype(float)) / mm
        mean = lambda v: count(r, q, l, v) / np.maximum(here, 1)
        level, row, col = mean(level), mean(r.astype(float)), mean(q.astype(float))
        E, F, V, nu, nv, nf = (np.zeros(most * h * w) for _ in range(6))
        right, down = np.diff(X, axis=1), np.diff(X, axis=0)
        with np.errstate(invalid="ignore"):
            r1, r2 = (np.linalg.norm(v, axis=-1) for v in (right, down))
            ok1 = (r1 < TORN * a) & (L[:, 1:] == L[:, :-1]) & (L[:, 1:] > 0)
            ok2 = (r2 < TORN * b) & (L[1:] == L[:-1]) & (L[1:] > 0)
        for ok, v, top, num in ((ok1, r1**2, E, nu), (ok2, r2**2, V, nv), (ok1[:-1] & ok2[:, :-1], None, F, nf)):
            r, q = np.nonzero(ok)
            v = v[r, q] if v is not None else (right[r, q] * down[r, q]).sum(-1)
            top += count(r, q, L[r, q], v)
            num += count(r, q, L[r, q])
        few = 5  # a cell with hardly any papyrus takes the usual shape
        E, V, F = (E + few * a * a) / (nu + few), (V + few * b * b) / (nv + few), F / (nf + few)
        for l in range(1, most):
            p = at[k, l]
            I, J = np.nonzero(near[l * h * w : (l + 1) * h * w].reshape(h, w))
            z = (l * h + I) * w + J
            keys = np.unique(np.concatenate([(I + d) * w + J + e for d in (0, 1) for e in (0, 1)]))
            N.key.append(keys), N.tri.append(N.tri[-1] + 2 * len(z))
            base = N.first[-1]
            N.first.append(base + len(keys))
            i, j = np.divmod(keys, w)
            uv = np.stack([(j - 1) * n * a, (i - 1) * n * b], 1)
            start.append(((uv - m[p]) @ spin(th[p]).T + c[p]) / mm)
            q = [base + np.searchsorted(keys, (I + d) * w + J + e) for d, e in ((0, 0), (0, 1), (1, 0), (1, 1))]
            e1, e2 = np.sqrt(E[z]) * n / mm, np.stack([F[z] / np.sqrt(E[z]), np.sqrt(np.maximum(V[z] - F[z] ** 2 / E[z], 0.1 * b * b))], 1) * n / mm
            o = np.zeros((len(z), 2))
            e1 = np.stack([e1, 0 * e1], 1)
            T += [np.stack([q[0], q[1], q[3]], 1), np.stack([q[0], q[3], q[2]], 1)]
            D += [np.stack([o, e1, e1 + e2], 1), np.stack([o, e1 + e2, e2], 1)]
            share = here[z] / n / n
            W += [np.clip(share, 0.03, 1)] * 2
            top, num = np.zeros(len(keys)), np.zeros(len(keys))
            area = share * n * n * a * b / mm / mm / 4
            for (d, e), node in zip(((0, 0), (0, 1), (1, 0), (1, 1)), q):
                np.add.at(top, node - base, area * (level[z] + ((I + d - 1) * n - row[z]) * b / mm))
                np.add.at(num, node - base, area)
            H.append(top / np.maximum(num, 1e-9)), K.append(num)
    return N, np.concatenate(start), np.concatenate(T), np.concatenate(D), np.concatenate(W), np.concatenate(H), np.concatenate(K)


def together(start, T, D, weight, tie, firm, who, piece, H, K, side=None, rounds=(40, 40, 40, 120)):
    """flat places (mm) of all nodes at once: every triangle keeps its shape up to a rotation of its own, ties draw places of the same papyrus onto each other (tie: a row of the matrix for each of them, firm: how firmly, who: the two pieces), and
    the height in the scroll holds everything weakly. The rotations and the places are found in turn; look back over the last steps (Anderson) as long as that lowers what is to be made small. Ties that contradict all others lose their say. What
    hangs together by those that are left is found anew after every round, and whatever hangs by nothing any more is moved as a whole to where the sheets beside it in the roll say (side: what drawn() needs). piece: its number for every node
    """
    n, t = len(start), len(T)
    rows, cols, bx, by, li, lj, lw = [], [], [], [], [], [], []
    for k in range(3):
        i, j, o = (k + 1) % 3, (k + 2) % 3, k
        u, v = D[:, i] - D[:, o], D[:, j] - D[:, o]
        w = weight * np.clip((u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-9), 0.05, 5)
        e = (D[:, i] - D[:, j]) * w[:, None]
        for a, sg in ((T[:, i], 1), (T[:, j], -1)):
            rows.append(a), cols.append(np.arange(t)), bx.append(sg * e[:, 0]), by.append(sg * e[:, 1])
        li.append(T[:, i]), lj.append(T[:, j]), lw.append(w)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    Bx, By = (coo_matrix((np.concatenate(b), (rows, cols)), (n, t)).tocsr() for b in (bx, by))
    Cx, Cy = Bx.T.tocsr(), By.T.tocsr()
    i, j, w = map(np.concatenate, (li, lj, lw))
    A = coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (n, n)).tocsr()
    up, uv, say_, group = K / FAR**2 + 1e-9, start.copy(), np.ones(len(firm)), hanging(who, piece)
    for turn_, most in enumerate(rounds):
        # a small group stays where it is, unless something draws it. A long one must not: with a thousandth of a triangle's own weight on every node it would keep a tenth of every fault that its pieces had at the start
        lo, hi = np.full(group.max() + 1, np.inf), np.full(group.max() + 1, -np.inf)
        np.minimum.at(lo, group, uv[:, 0]), np.maximum.at(hi, group, uv[:, 0])
        free = hi - lo > 3 * FAR
        free[np.bincount(group, K).argmax()] = True
        pin = np.where(free[group], 1e-9, 1e-5)
        fixed = np.stack([pin * start[:, 0], K / FAR**2 * H + 1e-9 * start[:, 1]], 1)
        M = A + tie.T @ tie.multiply((firm * say_)[:, None]).tocsr()
        solve = [splu((M + diags(v)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)) for v in (pin, up)]

        def onward(uv):
            """what is to be made small, and the next places"""
            p, q = Cx @ uv[:, 0] + Cy @ uv[:, 1], Cx @ uv[:, 1] - Cy @ uv[:, 0]
            long = np.maximum(np.hypot(p, q), 1e-12)
            now = float((uv * (M @ uv)).sum() + pin @ uv[:, 0] ** 2 + up @ uv[:, 1] ** 2 - 2 * (uv * fixed).sum() - 2 * long.sum())
            o, s = p / long, q / long
            return now, np.stack([solve[0].solve(Bx @ o - By @ s + fixed[:, 0]), solve[1].solve(Bx @ s + By @ o + fixed[:, 1])], 1)

        now, new = onward(uv)
        past = []
        for _ in range(most):
            step = new - uv
            if np.quantile(np.abs(step), 0.95) < 0.001:
                break
            past = (past + [(new, step)])[-6:]
            best = new
            if len(past) > 1:
                F = np.stack([(step - s).ravel() for _, s in past[:-1]], 1)
                k = np.linalg.lstsq(F.T @ F + np.eye(F.shape[1]) * 1e-10 * (F**2).sum(), F.T @ step.ravel(), rcond=None)[0]
                best = new - sum(c * (new - g) for c, (g, _) in zip(k, past))
            value, after = onward(best)
            if value > now and len(past) > 1:  # led on too far: the plain step, which never goes up
                past = past[-1:]
                best = new
                value, after = onward(best)
            uv, now, new = best, value, after
        off = np.linalg.norm(tie @ uv, axis=1)
        group = hanging(who, piece, off < 1)
        if side and turn_ < len(rounds) - 1:
            move = drawn(uv, group, K, *side)
            uv, start, H = uv + move, start + move, H + move[:, 1]
            off = np.linalg.norm(tie @ uv, axis=1)
        say_ = 1 / (1 + (off / 1.0) ** 2) ** 2  # a millimetre off: a quarter of its say
    return uv, off


def hanging(who, piece, good=None):
    """number of the group of pieces that hang together, for every node. who: the two pieces of every tie; good: the ties that are believed (default: all)"""
    n = piece.max() + 1
    pairs, many = np.unique(np.stack([q[good] if good is not None else q for q in who]), axis=1, return_counts=True)
    a, b = pairs[:, many >= 3]
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1][piece]


def drawn(uv, group, weight, outer, inner, h, sure, least):
    """how far has every group of pieces that hang together (group: its number for every node, weight: how much papyrus) to be moved and turned as a whole, so that sheets that lie beside each other in the roll lie one turn further on and at the
    same height of the page? The largest group stays where it is. outer, inner: a row of the matrix for the outer and the inner one of two such sheets"""
    n, uv0 = group.max() + 1, uv
    size = np.bincount(group, weight, n)
    mid = np.stack([np.bincount(group, weight * uv[:, d], n) / np.maximum(size, 1e-9) for d in (0, 1)], 1)
    a, b = (group[q.indices[q.indptr[:-1]]] for q in (outer, inner))
    same = a == b
    k = np.flatnonzero(~same & (sure > 0))
    if not len(k):
        return 0 * uv
    a, b, w0 = a[k], b[k], sure[k]
    for step in range(12):
        p, q = outer @ uv, inner @ uv
        goal = apart_by(p[:, 0], q[:, 0], h, same, least)
        p, q, rows, cols, vals, y, r0 = p[k], q[k], [], [], [], [], 0
        for d, to in ((0, goal and goal[0][k]), (1, 0.0)):
            if to is None:
                continue
            e = q[:, d] - p[:, d] - to
            w = np.sqrt(w0 * np.minimum(1, 2 / np.maximum(np.abs(e), 1e-9)))
            r = r0 + np.arange(len(k))
            for g, sg, v in ((b, 1, q), (a, -1, p)):  # shift and turn of a group round its middle
                rows += [r, r]
                cols += [3 * g + d, 3 * g + 2]
                vals += [sg * w, sg * w * (-(v[:, 1] - mid[g, 1]) if d == 0 else v[:, 0] - mid[g, 0])]
            y.append(-e * w)
            r0 += len(k)
        still = np.where(np.arange(n) == size.argmax(), 1e6, 1e-3)[:, None] * np.array([1, 1, 50.0])  # weakly: as it is
        rows.append(r0 + np.arange(3 * n)), cols.append(np.arange(3 * n)), vals.append(still.ravel()), y.append(np.zeros(3 * n))
        M = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0 + 3 * n, 3 * n)).tocsr()
        z = spsolve((M.T @ M).tocsc(), M.T @ np.concatenate(y)).reshape(n, 3)
        z[:, 2] = np.clip(z[:, 2], -0.05, 0.05)
        v = uv - mid[group]
        uv = uv + z[group, :2] + z[group, 2:] * np.stack([-v[:, 1], v[:, 0]], 1)
        mid = mid + z[:, :2]
        if np.abs(z[:, :2]).max() < 0.02:
            break
    move, part = uv - uv0, connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1][group]
    lone = part != part[group == size.argmax()][0]
    if lone.any():  # beside them lies no sheet that is held
        on = np.bincount(part, weight * uv0[:, 0]) / np.maximum(np.bincount(part, weight), 1e-9)
        move[lone, 0] += along(on, uv0[~lone, 0], move[~lone, 0])[part[lone]]
    return move


def stretch(D, uv, T):
    """largest and smallest stretch of every triangle"""
    a, b = uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]
    p, q = D[:, 1] - D[:, 0], D[:, 2] - D[:, 0]
    d = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    j00, j01, j10, j11 = (a[:, 0] * q[:, 1] - b[:, 0] * p[:, 1]) / d, (b[:, 0] * p[:, 0] - a[:, 0] * q[:, 0]) / d, (a[:, 1] * q[:, 1] - b[:, 1] * p[:, 1]) / d, (b[:, 1] * p[:, 0] - a[:, 1] * q[:, 0]) / d
    m, n = np.hypot(j00 + j11, j10 - j01) / 2, np.hypot(j00 - j11, j10 + j01) / 2
    return m + n, np.abs(m - n)


# ------------------------------------------------------------------ 6. onto one grid


def edged(X):
    """X with one more node all round, led on in a straight line: so that nothing is lost at the edge of the papyrus"""
    top, n = np.zeros_like(X), np.zeros(X.shape[:2], np.float32)
    ok = np.isfinite(X[..., 0])
    for ax in (0, 1):
        for way in (1, -1):
            one, two = (np.roll(X, way * k, ax) for k in (1, 2))
            e = 2 * one - two
            cut = [slice(None)] * 2
            cut[ax] = slice(0, 2) if way > 0 else slice(-2, None)
            e[tuple(cut)] = np.nan
            m = ~ok & np.isfinite(e[..., 0])
            top[m] += e[m]
            n[m] += 1
    out = X.copy()
    out[n > 0] = top[n > 0] / n[n > 0, None]
    return out


def sample(X, r, c):
    """positions at rows r and columns c, nan where there is no papyrus"""
    pad = np.pad(X, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan)
    more = edged(pad)
    have, near = (np.isfinite(q[..., 0]).astype(np.float32) for q in (pad, more))
    at = [r + 2, c + 2]
    look = lambda q: map_coordinates(q, at, order=1, mode="constant", cval=0)
    on, w = look(have), look(near)
    more = np.nan_to_num(more)
    out = np.stack([look(more[..., k]) for k in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
    out[(on < 0.5) | (w < 0.999)] = np.nan
    return out


def bridged(L, who, of, cell, most=3):
    """narrow slits between two windings that end and begin beside each other: straight lines over them. who: piece of every node, of: winding of every piece"""
    ok, n = np.isfinite(L[..., 0]), 0
    for w in range(1, most + 1):
        i, j = np.nonzero(~ok[:, 1:-w] & ok[:, : -w - 1] & ok[:, w + 1 :])
        a, b = L[i, j], L[i, j + w + 1]
        k = (of[who[i, j]] != of[who[i, j + w + 1]]) & (np.linalg.norm(b - a, axis=1) < 1.5 * (w + 1) * cell)
        for q in range(1, w + 1):
            f = np.float32(q / (w + 1))
            L[i[k], j[k] + q] = a[k] * (1 - f) + b[k] * f
            who[i[k], j[k] + q] = np.where(f < 0.5, who[i[k], j[k]], who[i[k], j[k] + w + 1])
        ok = np.isfinite(L[..., 0])
        n += k.sum() * w
    return n


def to_long(file, winding, r, c):
    """rows and columns in the grid of a winding AS IT IS STORED (name of its folder) -> rows and columns of the long surface"""
    z = np.load(file)
    k = int(np.flatnonzero(z["names"] == winding)[0])
    L = z[f"pieces_{k}"]
    r, c = (np.asarray(q, float) for q in np.broadcast_arrays(r, c))
    shape, r, c = r.shape, r.ravel(), c.ravel()
    r, c = (L.shape[0] - 1 - r if z["flip_rows"][k] else r), (L.shape[1] - 1 - c if np.broadcast_to(z["flip_columns"], len(z["names"]))[k] else c)
    a, b = distance_transform_edt(L == 0, return_distances=False, return_indices=True)  # beside the papyrus: as the nearest piece
    y, x = (np.clip(np.round(q).astype(int), 0, n - 1) for q, n in zip((r, c), L.shape))
    y, x = a[y, x], b[y, x]
    N = Net(int(z["n"]), [tuple(q) for q in z["piece"]], z["shape"])
    N.first, N.key = z["first"], np.split(z["key"], z["first"][1:-1])
    number = {q: p for p, q in enumerate(N.of)}
    q, w = N.places(np.array([number[k, l] for l in L[y, x]]), c, r, x, y)
    u, v = (w[..., None] * z["net"][q]).sum(1).T
    return ((v - z["y0"]) / z["cell_mm"]).reshape(shape), ((u - z["x0"]) / z["cell_mm"]).reshape(shape)


def in_space(long, wind, cell, um):
    """neighbouring nodes of the surface that lie on two windings: how much further apart they are in the scroll than on the surface (mm), and the number of the winding before the seam"""
    far, at = [], []
    for k in (0, 1):
        a, b = (np.take(wind, range(i, wind.shape[k] - 1 + i), k) for i in (0, 1))
        i = np.nonzero((a != b) & (a >= 0) & (b >= 0))
        p, q = long[i], long[(i[0] + (k == 0), i[1] + (k == 1))]
        far.append((np.linalg.norm(p - q, axis=1) - cell) * um / 1000), at.append(np.minimum(a[i], b[i]))
    return np.maximum(np.concatenate(far), 0), np.concatenate(at)


def overview(who, z, mm, title, wide=2400):
    """the long surface in a few rows, small. who: winding of every node (-1: hole), z: millimetres of height in the scan, mm: between two nodes"""
    H, W = who.shape
    n = int(np.clip(round((W / H / 4) ** 0.5), 1, 8))
    w = -(-W // n)
    P = np.full((H, w * n, 3), 255, np.uint8)
    on = who >= 0
    P[:, :W][on] = np.array([(200, 160, 120), (120, 170, 210)], np.uint8)[who[on] % 2]
    P[:, :W][on & (np.abs(np.nan_to_num(z) / 10 % 1 - 0.5) > 0.485)] = 40
    s, rows = wide / w, []
    for i in range(n):
        q = cv2.resize(P[:, i * w : (i + 1) * w], (wide, max(1, round(H * s))), interpolation=cv2.INTER_AREA)
        rows += [q, np.full((12, wide, 3), 255, np.uint8)]
    foot = np.full((40, wide, 3), 255, np.uint8)
    foot[8:14, 10 : 10 + round(100 / mm * s)] = 0
    cv2.putText(foot, f"10 cm   {title}", (22 + round(100 / mm * s), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([*rows, foot])


def main(a):
    import tifffile

    t0, O, say = time.time(), Path(a.out), lambda *q: print(*q, flush=True)
    G, I, names, M, sure = [], [], [], [], []
    given = [q.rpartition("=")[::2] if "=" in q else (q, "") for q in a.pieces]
    lost = [str(f) for mesh, ink in given for f in (*(Path(mesh) / q for q in ("x.tif", "y.tif", "z.tif", "meta.json")), *([Path(ink)] if ink else [])) if not f.is_file()]
    if lost:
        raise SystemExit("there is no file " + ", ".join(lost[:6]) + (f" (and {len(lost) - 6} more)" if len(lost) > 6 else ""))
    for mesh, ink in given:
        X, _, m = surface(mesh)
        if ink:
            fits(ink, X, Path(mesh).name)
        if min(X.shape[:2]) < 2 * TAIL or np.isfinite(X[..., 0]).sum() < 300:
            say(f"{Path(mesh).resolve().name}: a remnant of {np.isfinite(X[..., 0]).sum()} nodes, left out")
            continue
        G.append(X), I.append(ink), names.append(Path(mesh).resolve().name), M.append(m)
        f = Path(mesh) / "confidence.tif"
        q = tifffile.imread(f) if f.exists() else None
        sure.append(q if q is not None and q.shape == X.shape[:2] else None)
    if not G:
        raise SystemExit("no winding is large enough")
    if (O / "windings.json").exists():  # maps of an earlier run would lie beside a surface that they do not belong to
        for q in ("ink.tif", "confidence.tif"):
            (O / q).unlink(missing_ok=True)
    scans = {m.get("volume_uuid") for m in M} - {None}
    if len(scans) > 1:
        raise SystemExit(f"these windings lie in different scans: {sorted(map(str, scans))}")
    if len(set(names)) < len(names):
        raise SystemExit("two windings have the same name")
    um = a.um or float(M[0].get("voxel_size_um") or 0)
    if not um:
        raise SystemExit("how large is a voxel of the scan in which the windings lie? --um 9.362")
    mm = 1000 / um
    if a.left:  # a left-handed scan is worked on as its mirror image, which is right-handed
        G = [X * np.float32([1, -1, 1]) for X in G]

    # 1. from the outside to the inside, columns in reading direction, rows down the page
    mid, turned = middle(G), False
    votes = [further_in(A, B, mid, 1.6 * SAME / um) for A, B in zip(G, G[1:])]
    n = sum(v[1] for v in votes)
    if n:
        s = sum(v[0] * v[1] for v in votes) / n
        turned = s < 0.5
        say(f"{len(G)} windings, given from the {'inside to the outside' if turned else 'outside to the inside'} ({max(s, 1 - s):.0%} of {n} places say so)" + ("" if max(s, 1 - s) > 0.7 else "  -- THIS IS NOT CERTAIN"))
    if turned:
        G, I, names, M, sure = (q[::-1] for q in (G, I, names, M, sure))
    ways = np.array([way_round(X, mid) for X in G])
    usual = np.sum([np.isfinite(X[..., 0]).sum() * (w - 0.5) for X, w in zip(G, ways)]) > 0
    odd = [bool((w > 0.5) != usual and abs(w - 0.5) > 0.3) for w in ways]
    if any(odd):
        say(f"{', '.join(n for n, q in zip(names, odd) if q)}: stored the other way round than the rest, left to right: turned")
        G = [X[:, ::-1] if q else X for X, q in zip(G, odd)]
    some = list(range(len(G) - 1))[:: max(1, len(G) // 6)]
    met = [np.mean([seam(G[k][:, ::w], G[k + 1][:, ::w], um)[1]["go_on"] for k in some]) for w in (1, -1)] if some else [1, 0]
    against = bool(met[1] > met[0])
    say(f"the {'beginning' if against else 'end'} of each grid goes on in the next winding (tried at {len(some)} seams: {max(met):.0%} of the ends of rows meet this way, {min(met):.0%} the other way round)")
    if against:
        G = [X[:, ::-1] for X in G]
    back = [q != against for q in odd]  # columns reversed?
    flip = []
    for k, X in enumerate(G):
        u, v = (quiet(np.gradient, X[::4], axis=i) for i in (1, 0))
        s = (np.cross(u, v)[..., :2] * outwards(X[::4], mid)).sum(-1)  # right x down points away from whoever looks at the page from the middle of the scroll
        flip.append(bool(np.mean(s[np.isfinite(s)] > 0) < 0.5))
        G[k] = X[::-1] if flip[-1] else X
    rise = np.array([np.sign(quiet(np.nanmedian, np.diff(X[..., 2], axis=0))) for X in G])
    sign = 1 if rise.sum() > 0 else -1
    say(
        f"the top of the page lies at {'low' if sign > 0 else 'high'} z"
        + ("" if (rise == sign).all() else f"  -- NOT for {', '.join(names[k] for k in np.flatnonzero(rise != sign))}: these fold back or are not windings of this scroll")
    )

    # 2. to 4.
    Ls = [parts(X, um) for X in G]
    S = [seam(G[k], G[k + 1], um, Ls[k], Ls[k + 1]) for k in range(len(G) - 1)]
    late = [n["gap_mm"] for q, n in S if len(q) >= 20]
    usual = max(0.0, float(np.median(late))) if len(late) >= 5 else 0.0  # windings that have all been cut a little shorter
    if usual > a.gap:
        say(f"at the seams the rows meet only {usual:.2f} mm further on: either all windings have been cut short, or every other one is missing in the list")
    known, why = {}, {}
    for k, (q, n) in enumerate(S):
        n["one_missing"], wide = False, len(q) >= 20 and n["gap_mm"] > usual + a.gap
        if len(q) < 20 or wide:
            t = times_as_far(G, k, um, known)
            n["one_missing"], n["times_as_far"] = t is not None and t > 1.5, t and round(t, 2)
            if wide and not n["one_missing"] and t is not None:
                say(f"  {names[k]} to {names[k + 1]}: they meet only {n['gap_mm']:.2f} mm further on, but no winding is missing between them: joined")
            else:
                S[k] = q[:0], n
                why[k] = f"only {n['gap_mm']:.2f} mm further on, elsewhere {usual:.2f}" if wide else f"{len(q)} of {n['ends_of_rows']} ends of rows"
    near = [v * um for v, n in (apart(G[k], G[k + 1], um) for k in some) if n >= 200]
    if near and not 80 < np.median(near) < 500:
        say(f"neighbouring windings lie {np.median(near):.0f} um apart, where 120 to 250 are usual: is a voxel of the scan in which they lie really {um:g} um large (--um)?")
    high, lean = upright(G, Ls, sign, mid)
    say(f"the scroll leans by {lean[0]:.1f} degrees in the scan and is bent by up to {lean[1]:.1f} degrees; {time.time() - t0:.0f} s")
    of, m, th, c, tears, beside = held(G, Ls, S, high, um, say, not a.as_laid)
    st, at = [steps(X) for X in G], {q: n for n, q in enumerate(of)}
    wind = np.array([k for k, _ in of] + [-1])  # winding of every piece; the last one stands for a hole

    # 5. all pieces together
    N, start, T, D, weight, H, K = nets(G, Ls, of, m, th, c, high, um)
    rows_ = [(k, k + 1, q, 3 / N.n * np.ones(len(q))) for k, (q, _) in enumerate(S)] + [(k, k, q, 3 / N.n * max(1, G[k].shape[1] // 200) / (1 + (q[:, 11] / mm) ** 2)) for k, q in enumerate(tears)]
    rows_ = [q for q in rows_ if len(q[2])]
    sides, who, firm = [], [], np.concatenate([q[3] for q in rows_]) if rows_ else np.zeros(0)
    for s in (0, 1):
        q, w, of_ = [np.zeros((0, 4), int)], [np.zeros((0, 4))], [np.zeros(0, int)]
        for r in rows_:
            k, e = r[s], r[2][:, 5 * s : 5 * s + 5]
            of_.append(np.array([at[k, int(l)] for l in e[:, 0]]))
            i, v = N.places(of_[-1], e[:, 1] / st[k][0], e[:, 2] / st[k][1], e[:, 3], e[:, 4])
            q.append(i), w.append(v)
        who.append(np.concatenate(of_))
        q, w = np.concatenate(q), np.concatenate(w)
        sides.append(csr_matrix((w.ravel(), (np.repeat(np.arange(len(q)), 4), q.ravel())), (len(q), len(start))))
    if beside is not None:
        far = []
        for q in beside[:2]:
            i, v = N.places(np.array([at[k, int(Ls[k][i, j])] for k, i, j in q]), q[:, 2], q[:, 1], q[:, 2], q[:, 1])
            far.append(csr_matrix((v.ravel(), (np.repeat(np.arange(len(q)), 4), i.ravel())), (len(q), len(start))))
        tied, beside = beside[6], (*far, beside[2], *beside[4:6])
    uv, off = together(start, T, D, weight, sides[0] - sides[1], firm, who, np.repeat(np.arange(len(of)), np.diff(N.first)), H, K, beside)
    big, small = stretch(D, uv, T)
    true = lambda f: float(weight[(big < 1 + f) & (small > 1 - f)].sum() / weight.sum())
    done = 0
    cut, open_ = [], []
    pa, pb = (s @ uv for s in sides)
    for k, (q, n) in enumerate(S):
        e = slice(done, done + len(q))
        done += len(q)
        if len(q) < 20:
            ends = [np.median(uv[N.first[p] : N.first[p + 1], 0]) for p in range(len(of)) if of[p][0] in (k, k + 1)]
            cut.append(float(np.mean(ends)))
            n["open_mm"] = None
            n["held_by_the_sheets_beside"] = beside is not None and bool({tied[p] for p in range(len(of)) if of[p][0] == k} & {tied[p] for p in range(len(of)) if of[p][0] == k + 1})
            say(
                f"  {names[k]} to {names[k + 1]}: DO NOT MEET ({why[k]}): "
                + ("how far apart they lie is known only from the sheets beside them in the roll" if n["held_by_the_sheets_beside"] else "only their order is known, not their distance")
                + (f". IS A WINDING MISSING HERE? The next sheet lies {n['times_as_far']:.1f} times as far away as at the seams around" if n["one_missing"] else "")
            )
            continue
        n["open_mm"] = round(float(np.median(off[e])), 2)
        open_.append(n["open_mm"])
        first = q[:, 10] > 0  # where A ends, and where B begins
        ends = [np.median(v) for v in (pa[e][first, 0] - q[first, 11] / mm, pb[e][~first, 0] + q[~first, 11] / mm) if len(v)]
        cut.append(float(np.mean(ends)))
        if a.talk or n["go_on"] < 0.3:
            say(f"  {names[k]} to {names[k + 1]}: {n['go_on']:.0%} of {n['ends_of_rows']} ends of rows meet the next winding, {n['gap_mm']:.2f} mm beyond its edge; {n['open_mm']:.2f} mm apart after the flattening")
    if S:
        share = np.array([n["go_on"] for _, n in S])
        say(f"{len(S)} seams: at the median one {np.median(share):.0%} of the ends of rows meet the next winding, less than 30 % at {int((share < 0.3).sum())} of them (where papyrus is missing nothing can meet)")
        doubt = int(sum(len(q) < 20 or n["go_on"] < 0.1 for q, n in S))
        if 2 * doubt > len(S):
            say(f"{doubt} of {len(S)} seams are doubtful: are the windings given in the order of the scroll, and is none missing?")
    say(
        f"laid flat together ({len(start)} nodes of the net, {N.n * st[0][0] / mm:.1f} mm apart): the rows that were matched lie {np.median(off) if len(off) else 0:.2f} mm apart at seams and tears (median; 90 %: {np.percentile(off, 90) if len(off) else 0:.2f}); {true(0.02):.0%} of the papyrus true to size within 2 % in every direction, {true(0.1):.0%} within 10 %; {time.time() - t0:.0f} s"
    )

    # 6. onto one grid
    cell = a.cell or float(round(np.median([q[0] for q in st])))
    c_mm = cell / mm
    lo, hi = np.floor(uv.min(0) / c_mm).astype(int), np.ceil(uv.max(0) / c_mm).astype(int) + 1
    cols, rows = hi - lo + 1
    long, who, back_ = np.full((rows, cols, 3), np.nan, np.float32), np.full((rows, cols), -1, np.int16), np.full((rows, cols, 2), np.nan, np.float32)
    size = [int((Ls[k] == i).sum()) for k, i in of]
    for p in sorted(range(len(of)), key=lambda p: (of[p][0], -size[p])):
        k, i = of[p]
        q, first = raster(uv[N.first[p] : N.first[p + 1]], T[N.tri[p] : N.tri[p + 1]] - N.first[p], N.at(p), c_mm)
        j0, i0 = np.round(first / c_mm).astype(int) - lo
        box = slice(i0, i0 + q.shape[0]), slice(j0, j0 + q.shape[1])
        g = [np.flatnonzero((Ls[k] == i).any(1 - d)) for d in (0, 1)]
        (r0, r1), (c0, c1) = ((v[0], v[-1] + 1) for v in g)
        on = np.isfinite(q[..., 0])
        v = np.full((*on.shape, 3), np.nan, np.float32)
        v[on] = sample(np.where((Ls[k][r0:r1, c0:c1] == i)[..., None], G[k][r0:r1, c0:c1], np.nan), q[on][:, 0] - r0, q[on][:, 1] - c0)
        ok, there = np.isfinite(v[..., 0]), who[box]
        free = there < 0
        if k:  # before the middle of the seam the winding before has the first word, after it this one
            free |= ((lo[0] + np.arange(j0, j0 + q.shape[1]))[None] * c_mm > cut[k - 1]) & (wind[there] < k)
        ok &= free
        long[box][ok], back_[box][ok], there[ok] = v[ok], q[ok], p
    closed = bridged(long, who, wind, cell)
    on = who >= 0
    (i0, i1), (j0, j1) = ((q[0], q[-1] + 1) for q in (np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))))
    long, who, on, back_ = long[i0:i1, j0:j1], who[i0:i1, j0:j1], on[i0:i1, j0:j1], back_[i0:i1, j0:j1]
    have = sum(float(np.isfinite(X[..., 0]).sum() * q[0] * q[1]) for X, q in zip(G, st)) * (um / 1e4) ** 2
    say(
        f"long surface {long.shape[1]} x {long.shape[0]} nodes, {long.shape[1] * c_mm / 1000:.2f} m long, {long.shape[0] * c_mm:.0f} mm high; {on.sum() * (cell * um / 1e4) ** 2:.0f} cm2 of papyrus (the windings {have:.0f}, what two of them hold counted twice); slits between two windings closed on {closed * (cell * um / 1e4) ** 2:.1f} cm2; {time.time() - t0:.0f} s"
    )
    far, at_ = in_space(long, wind[who], cell, um)
    if len(far):
        say(
            f"where two windings lie side by side on the surface, their papyrus is {np.median(far):.2f} mm apart (median); more than 1 mm at {(far > 1).mean():.0%} of these places: there no writing goes on over the seam"
        )
        for k, (_, n) in enumerate(S):
            n["over_1mm_apart"] = round(float((far[at_ == k] > 1).mean()), 3) if (at_ == k).sum() >= 30 else None
    R = by_turns(long, np.arange(long.shape[1]) * c_mm, um)
    say(f"{in_words(R)}; {time.time() - t0:.0f} s")
    order = np.full(len(G), np.nan)
    if R:
        k = wind[who[R["row"], R["at"]]]
        n = np.bincount(k, minlength=len(G))
        order = np.where(n >= 30, np.bincount(k, R["in_order"], len(G)) / np.maximum(n, 1), np.nan)
        if (order < 0.5).any():
            say(
                f"  in order on less than half of their places: {', '.join(f'{names[k]} ({order[k]:.0%})' for k in np.flatnonzero(order < 0.5))}: there the surface runs on through the air where papyrus is lost, crosses other sheets or lies on a wrong one"
            )
    there = np.bincount(wind[who][on], minlength=len(G)) * (cell * um / 1e4) ** 2 / np.array([np.isfinite(X[..., 0]).sum() * q[0] * q[1] * (um / 1e4) ** 2 for X, q in zip(G, st)])
    for k in np.flatnonzero([n["beside"] for _, n in S]):
        say(f"  {names[k]} to {names[k + 1]}: {S[k][1]['beside']} ends of rows touch the winding beside them instead of the one that goes on: left out")
    for k in np.flatnonzero(there < 0.7):
        say(f"  {names[k]}: only {there[k]:.0%} of its papyrus is on the long surface, the rest lies where another winding is: ITS PLACE IS NOT TO BE TRUSTED")
    (O / "long").mkdir(parents=True, exist_ok=True)
    if a.left:
        long[..., 1] *= -1
    mesh = np.where(on[..., None], long[..., :3], -1).astype(np.float32)
    for k, q in enumerate("xyz"):
        tifffile.imwrite(O / f"long/{q}.tif", mesh[..., k], compression="zlib", compressionargs=dict(level=1))
    v = mesh[on]
    keepers = {q: M[0][q] for q in ("volume", "volume_uuid", "scan", "scroll", "scale_factor") if q in M[0]}
    (O / "long/meta.json").write_text(
        json.dumps(
            dict(
                format="tifxyz", type="seg", uuid=number(O.resolve().name, mesh), name=O.resolve().name, scale=[1 / cell] * 2, bbox=[v.min(0).tolist(), v.max(0).tolist()], voxel_size_um=um, joined_from=names, **keepers
            ),
            indent=1,
        ),
        encoding="utf8",
        newline="\n",
    )
    tifffile.imwrite(O / "winding.tif", wind[who].astype(np.int16), compression="zlib")
    cv2.imencode(".png", overview(wind[who], long[..., 2] / mm, c_mm, f"{len(G)} windings, {long.shape[1] * c_mm / 1000:.2f} m"))[1].tofile(O / "look.png")
    if any(q is not None for q in sure):
        q = np.zeros(on.shape, np.uint8)
        for k, s in enumerate(sure):
            if s is not None:
                m = np.isfinite(back_[..., 0]) & (wind[who] == k) & on
                r, c_ = (np.clip(np.round(v).astype(int), 0, n - 1) for v, n in zip(back_[m].T, s.shape))
                q[m] = np.clip(s[:: -1 if flip[k] else 1, :: -1 if back[k] else 1][r, c_], 0, 255)
        tifffile.imwrite(O / "confidence.tif", q, compression="zlib")
    np.savez_compressed(
        O / "layout.npz",
        names=np.array(names),
        shape=np.array([X.shape[:2] for X in G]),
        flip_rows=np.array(flip),
        flip_columns=np.array(back),
        piece=np.array(of),
        n=N.n,
        first=np.array(N.first),
        key=np.concatenate(N.key),
        net=uv.astype(np.float32),
        x0=(lo[0] + j0) * c_mm,
        y0=(lo[1] + i0) * c_mm,
        cell_mm=c_mm,
        **{f"pieces_{k}": L.astype(np.int16) for k, L in enumerate(Ls)},
    )
    table = []
    for k in range(len(G)):
        j = np.flatnonzero((wind[who] == k).any(0))
        table.append(
            dict(
                winding=names[k],
                columns=[int(j[0]), int(j[-1])] if len(j) else None,
                pieces=int(Ls[k].max()),
                on_the_surface=round(float(there[k]), 3),
                in_order=None if np.isnan(order[k]) else round(float(order[k]), 3),
                seam_to_the_next=S[k][1] if k < len(S) else None,
            )
        )
    whole = dict(
        length_mm=round(long.shape[1] * c_mm, 1),
        height_mm=round(long.shape[0] * c_mm, 1),
        papyrus_cm2=round(float(on.sum() * (cell * um / 1e4) ** 2), 1),
        loose_pieces=len(of),
        seams_that_meet=sum(len(q) >= 20 for q, _ in S),
        apart_mm=round(float(np.median(far)), 3) if len(far) else None,  # where two windings lie side by side
        over_1mm_apart=round(float((far > 1).mean()), 3) if len(far) else None,
        **order_of(R),
        top_at="low z" if sign > 0 else "high z",
        cell_voxels=cell,
        voxel_size_um=um,
    )
    (O / "windings.json").write_text(json.dumps(dict(whole, windings=table), indent=1), encoding="utf8", newline="\n")
    if any(I):
        top = highest(f for f in I if f)
        maps = [picture(f, a.dark, top)[:: -1 if flip[k] else 1, :: -1 if back[k] else 1] if f else np.zeros((1, 1), np.uint8) for k, f in enumerate(I)]
        ink = carried(who, back_, [G[k].shape[:2] for k, _ in of], [maps[k] for k, _ in of], a.px)
        tifffile.imwrite(O / "ink.tif", ink, compression="zlib", compressionargs=dict(level=1), rowsperstrip=64)
        got = (ink.reshape(long.shape[0], a.px, long.shape[1], a.px) > 0).mean((1, 3)) >= 0.5
        say(f"ink map {ink.shape[1]} x {ink.shape[0]} px, on {got[on].mean():.1%} of the papyrus; {time.time() - t0:.0f} s")
    say(f"-> {O}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("pieces", nargs="+", metavar="MESH[=MAP]")
    ap.add_argument("--um", type=float, default=0, help="size of a voxel of the scan in which the windings lie (default: voxel_size_um of the first meta.json)")
    ap.add_argument("--cell", type=float, default=0, help="voxels between two nodes of the long surface (default: as in the windings)")
    ap.add_argument("--px", type=int, default=4, help="pixels of the ink map for every node")
    ap.add_argument("--dark", action="store_true", help="in the ink maps dark is ink")
    ap.add_argument("--gap", type=float, default=LATE, help="mm that rows may go on beyond their end, more than at the other seams, before it is asked whether a winding is missing")
    ap.add_argument("--left", action="store_true", help="the scan is stored left-handed (left_handed_coordinates in the catalogue of the open data)")
    ap.add_argument("--talk", action="store_true", help="a line for every seam")
    ap.add_argument("--as-laid", action="store_true", help="leave loose pieces as far from each other as the unrolling has laid them, whatever the turns of the scroll say")
    main(ap.parse_args())
