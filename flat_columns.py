"""From an unrolled scroll to its columns: one flat mesh and one picture for every column of writing, and a banner with the numbers of all columns

    python flat_columns.py MESH INK OUT [--um 9.6] [--columns 120-140] [--margin 5]
    python flat_columns.py MESH [--um 9.6]                                            only asks whether the surface lies right (point 6), writes nothing

MESH   the unrolled scroll, or a long piece of it, as ONE surface in the tifxyz format (x.tif, y.tif, z.tif, meta.json). Which way it is read follows from the surface; it is turned over if need be
INK    an ink map of the same surface: tif, png or jpg of any size, light = ink (--dark: dark = ink), 0 = nothing there. In a map that knows only ink and 0 (black and white) the 0 is taken for papyrus without ink.
       Without a map: write - and give the borders with --gaps
OUT    strip.npz                      the whole scroll in cells of one millimetre: ink, papyrus, winding
       gaps.json                      the gaps between the columns, how far the columns lean, whether there is a rhythm at all, and if so how sure each gap is
       column_001.tifxyz, .png, ...   the columns in the order in which they are read, each with its margins
       banner.png                     all columns side by side at their height in the scroll, with their numbers
       left_over.png                  where the papyrus has gone: in a column, left out as torn, in no column, or in a column that was not asked for (--columns)
       columns.json                   one line for every column, among it on how much of it the sheets beside it lie where they have to (in_order), and how many cm2 are in no column; if MESH was made by join_windings.py also: its windings, how well they go on in each other at the seams inside the column, and on how much of it the unrolling was sure
                                      of the sheet (confidence 80 and more)

How it works
1. Millimetres. The grid of an unrolled scroll is not true to size everywhere. Lengths are measured in space, from node to node.
2. Gaps (column_find.py). The columns of a book stand at nearly the same distance from each other. A single gap cannot be told from damage or from a place where no ink is seen; the row of all gaps can. How far the columns lean (the
   left edge of Greek columns often moves to the left from line to line) is found in the same way.
3. Cutting along the leaning gaps, with a margin on both sides.
4. Flattening, as rigid as possible: every triangle of the papyrus keeps its true shape up to a rotation, and the flat positions that fit all triangles best are sought. Tears and holes are spanned by triangles of the size they have in the
   grid that weigh a hundredth of papyrus: they hold loose pieces at their place, and they are left out afterwards. So are places where the surface is stretched to more than --tear times its size: there it leaps over several sheets. A step to the sheet
   beside it stretches the surface only 1.2 to 1.4 times and stays in.
5. The mesh of the column is laid out anew on a regular grid, and the ink map goes with it.
6. Does the surface lie right? The scroll itself says so: the next sheet further in has to lie one turn further on along the surface, and no turn can be shorter than one further in. That needs neither ink nor a known truth. Where it does not hold, the
   surface runs through the air where papyrus is lost, crosses other sheets, lies on a wrong one, or the pieces have lost their distance.
Nothing here has learned anything, and nothing is drawn by hand. An ink map is only needed to find the gaps and for the pictures: with --gaps FILE the borders can come from elsewhere. Such a file may be written by hand; gaps_mm is
enough, millimetres on the papyrus from the left end of the surface, one gap more than columns: {"gaps_mm": [12, 86, 160], "lean": 0}"""

import argparse
import hashlib
import json
import sys
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
SOFT = 0.01  # weight of a helper triangle against one of papyrus
HOLE = (198, 234, 250)  # blue, green, red
EDGE = 40  # px round every picture
WIDEST = 32000  # px of the banner: more than that many programs do not open
BOLD = 0.4  # share of ink in what an ink map holds, above which its 0 means no ink. Writing covers 5 to 20 % of the papyrus


# ------------------------------------------------------------------ reading


def surface(folder):
    """a tifxyz surface: positions (nan: hole), voxels between two nodes, its meta.json"""
    import tifffile

    folder = Path(folder)
    X = np.stack([tifffile.imread(folder / f"{q}.tif").astype(np.float32) for q in "xyz"], -1)
    X[(X[..., 2] <= 0) | ~np.isfinite(X).all(-1)] = np.nan
    meta = json.loads((folder / "meta.json").read_text(encoding="utf8"))
    return X, 1 / float(np.ravel(meta.get("scale", 0.05))[0]), meta


def number(name, V):
    """A number of its own for a mesh (a UUID made of its name and its places): the same mesh always gets the same one. The stores of VC3D know a mesh by it"""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{name} {hashlib.sha1(np.ascontiguousarray(V, np.float32).tobytes()).hexdigest()}"))


def is_tif(file):
    return str(file).lower().endswith((".tif", ".tiff"))


def size_of(file):
    """rows and columns of a picture, from its head alone"""
    import tifffile

    if is_tif(file):
        with tifffile.TiffFile(file) as t:
            return tuple(n for n in t.pages[0].shape if n > 4)[:2]
    with open(file, "rb") as f:
        b = f.read(26)
        if b[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(b[20:24], "big"), int.from_bytes(b[16:20], "big")
        f.seek(2)
        while b[:2] == b"\xff\xd8" and len(h := f.read(4)) == 4 and h[0] == 255:
            if h[1] in (0xC0, 0xC1, 0xC2, 0xC3):
                q = f.read(5)
                return int.from_bytes(q[1:3], "big"), int.from_bytes(q[3:5], "big")
            f.seek(int.from_bytes(h[2:], "big") - 2, 1)
    return picture(file).shape


def fits(file, X, name):
    """a map belongs to a grid if it has as many pixels for a node down as along"""
    (h, w), (H, W) = size_of(file), X.shape[:2]
    if max(h / H, w / W) > 1.05 * min((h + 1) / (H - 1), (w + 1) / (W - 1)):
        raise SystemExit(f"{name}: its ink map has {h} x {w} pixels, its grid {H} x {W} nodes, {h / H:.2f} pixels for a node down and {w / W:.2f} along. Is it the map of another piece, or turned?")


def highest(files):
    """highest value of maps with numbers after the point, if they go beyond 1: all of them are measured by it"""
    import tifffile

    top = 1.0
    for f in filter(is_tif, files):
        with tifffile.TiffFile(f) as t:
            if t.pages[0].dtype.kind == "f":
                top = max(top, float(np.nanmax(t.asarray())))
    return top


def picture(file, dark=False, top=None):
    """an ink map as numbers from 0 to 255, light = ink. Maps with numbers after the point go from 0 to 1, or to the highest value if that is larger (top: the highest of several maps)"""
    import tifffile

    a = tifffile.imread(file) if is_tif(file) else cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
    a = np.squeeze(a)
    a = a[..., 0] if a.ndim == 3 else a
    if a.dtype != np.uint8:
        a = np.clip(np.nan_to_num(a) / (np.iinfo(a.dtype).max if a.dtype.kind in "ui" else top or max(1.0, float(np.nanmax(a)))) * 255, 0, 255).astype(np.uint8)
    return np.where(a > 0, 255 - a + (a == 255), 0).astype(np.uint8) if dark else a


def as_read(X, left=False):
    """does the grid have to be turned over so that it lies as the page is read? The writing of a roll stands on the inner side of the sheet and goes on inwards. So, seen from the axis, the right way is the one in which the winding gets
    narrower, and then only one end of the roll can be the top. left: the scan is stored left-handed (field left_handed_coordinates of the catalogue). -> columns reversed?, rows reversed?, how sure both are (share of the papyrus that says so)
    """
    G = X[:: max(1, len(X) // 60)]
    at = np.stack([np.nanmedian(G[..., k], 1) for k in (0, 1)], -1)[:, None]  # the axis, roughly
    out = G[..., :2] - at
    r, turn = np.linalg.norm(out, axis=-1), np.arctan2(out[..., 1], out[..., 0])
    votes = []
    for row in range(len(G)):  # at one side of the scroll: does the sheet come nearer to the axis from one winding to the next?
        ok = np.flatnonzero(np.isfinite(r[row]))
        if len(ok) < 100:
            continue
        a, b = np.unwrap(turn[row, ok]), r[row, ok]
        a = a if a[-1] > a[0] else -a
        k = np.maximum.accumulate(a) <= a  # where the angle goes on
        there = np.interp(a[k] + 2 * np.pi, a[k], b[k], right=np.nan)
        votes.append(np.sign(b[k] - there)[np.isfinite(there)])
    v = np.concatenate(votes) if votes else np.zeros(0)
    if len(v) < 1000:
        return False, False, (0.0, 0.0)
    inwards = float(np.mean(v > 0))
    n = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0))[..., :2]  # right x down points away from whoever looks at the page
    away = np.sign((n * out).sum(-1) * (-1 if left else 1))
    away = float(np.mean(away[np.isfinite(away)] > 0))
    flip_c = inwards < 0.5
    return flip_c, (away < 0.5) != flip_c, (max(inwards, 1 - inwards), max(away, 1 - away))


def lengths(X, um):
    """millimetres along the scroll at every column of the grid, and the height of a row"""
    along, down = (np.linalg.norm(np.diff(X, axis=k), axis=-1) for k in (1, 0))
    full = np.isfinite(along).sum(0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        step = np.nanmedian(np.where(full >= max(5, 0.05 * len(X)), along, np.nan), 0)
    k = np.isfinite(step)
    step = median_filter(np.interp(np.arange(len(step)), np.flatnonzero(k), step[k]), 5, mode="nearest")
    return np.r_[0, np.cumsum(step)] * um / 1000, float(np.nanmedian(down)) * um / 1000


def windings(X, mm):
    """how many times the scroll has gone round at every column of the grid (mm: millimetres along the scroll): how often the direction of the rows turns round. That asks for no middle, so a core that sits beside the middle of the scroll
    or a squashed one is counted too; all rows have a say. Over holes the papyrus is taken to have gone on at the same distance from the middle"""
    P = X[::4].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        way = P[:, 4:, :2] - P[:, :-4, :2]
        way = np.nanmean(way / np.linalg.norm(way, axis=-1, keepdims=True), 0)
        away = P[..., :2] - np.nanmedian(P[..., :2], (0, 1))
        voxel = np.median(np.diff(mm)) / np.nanmedian(np.linalg.norm(np.diff(P, axis=1), axis=-1))  # mm
        r = np.nanmedian(np.linalg.norm(away, axis=-1), 0)[2:-2] * voxel
    c = np.flatnonzero((np.isfinite(P[:, 2:-2, 0]).sum(0) >= 3) & (np.hypot(way[:, 0], way[:, 1]) > 0.5) & np.isfinite(r))
    if len(c) < 5:
        return np.zeros(X.shape[1])
    d = np.diff(np.arctan2(way[c, 1], way[c, 0])) / 2 / np.pi  # turns from one column to the next
    d -= np.round(d)
    gap = np.diff(mm[c + 2])
    hole = gap > 2
    if hole.any():
        r = median_filter(r[c], 301, mode="nearest")
        most = (np.sign(np.sum(d[~hole])) or 1) * gap / (np.pi * (r[1:] + r[:-1]))
        d[hole] += np.round(most - d)[hole]
    return np.interp(np.arange(X.shape[1]), c + 2, np.r_[0, np.cumsum(d)])


def sheets_beside(G, um, heights=16, each=3500, far=1500):
    """what lies beside a place in a rolled-up scroll? G: surfaces as the page is read, one long surface or all windings. At HEIGHTS heights up to EACH places are asked for the sheet next further in and for the one next further out (at most FAR um)
    -> for both a row for every place: its surface, row, column; surface, row, column of what lies there; how far away that is, voxels (nan: nothing is there)"""
    z = [X[..., 2] for X in G]
    cell = float(np.nanmedian(np.concatenate([np.linalg.norm(np.diff(X[:: max(1, len(X) // 40)], axis=1), axis=-1).ravel() for X in G])))
    rows, cols = np.array([X.shape[:2] for X in G]).T
    rng, out = np.random.default_rng(1), []
    for z0 in np.nanpercentile(np.concatenate([v[::9, ::9].ravel() for v in z]), np.linspace(4, 96, heights)):
        at = [np.argwhere(np.abs(v - z0) < 2.5 * cell) for v in z]
        P = np.concatenate([X[tuple(q.T)] for X, q in zip(G, at)]).astype(float)
        g, (r, c) = np.repeat(np.arange(len(G)), [len(q) for q in at]), np.concatenate(at).T
        i = rng.permutation(np.flatnonzero((np.abs(P[:, 2] - z0) < 0.6 * cell) & (r > 0) & (r < rows[g] - 1) & (c > 0) & (c < cols[g] - 1)))[:each]
        n = np.full((len(i), 3), np.nan)  # towards whoever looks at the page, and he stands further in
        for k in np.unique(g[i]):
            m, X = g[i] == k, G[k]
            u, v = r[i[m]], c[i[m]]
            n[m] = np.cross(X[u + 1, v] - X[u - 1, v], X[u, v + 1] - X[u, v - 1])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        k = np.isfinite(n[:, 0])
        i, n = i[k], n[k]
        if len(i) < 50:
            continue
        T, row = cKDTree(P), np.full((2, len(i), 7), np.nan)
        for side, sign in enumerate((1, -1)):
            row[side, :, :3] = np.stack([g[i], r[i], c[i]], 1)
            left = np.arange(len(i))
            for t in np.arange(40 / um + 0.2 * cell, far / um, 0.4 * cell):  # step by step along the normal until a sheet is met
                D, J = T.query(P[i[left]] + sign * t * n[left], k=4, distance_upper_bound=1.05 * cell, workers=-1)
                V = P[np.where(np.isfinite(D), J, 0)] - P[i[left]][:, None]
                off = (V * n[left][:, None]).sum(-1) * sign
                ok = np.isfinite(D) & (off > 40 / um) & (np.sqrt(np.maximum((V**2).sum(-1) - off**2, 0)) < 0.95 * cell)
                off = np.where(ok, off, np.inf)
                j, m = off.argmin(1), np.arange(len(left))
                got = np.isfinite(off[m, j])
                q = J[m, j][got]
                row[side, left[got], 3:] = np.stack([g[q], r[q], c[q], off[m, j][got]], 1)
                left = left[~got]
                if not len(left):
                    break
        out.append(row)
    return np.concatenate(out, 1) if out else np.zeros((2, 0, 7))


def next_sheets(X, mm, um, heights=16, each=3500, far=1500):
    """the same for one long surface: row and column of every place asked; how many mm further on the next sheet further in lies there, how many mm back the next one further out; how far away both are, voxels"""
    a, b = sheets_beside([X], um, heights, each, far)
    r, c = a[:, 1:3].astype(int).T
    at = lambda q: np.where(np.isfinite(q[:, 5]), mm[np.nan_to_num(q[:, 5]).astype(int)], np.nan)
    return np.stack([r, c, at(a) - mm[c], mm[c] - at(b), a[:, 6], b[:, 6]])


def turn_lengths(begin, d, end, step=25, leaps=False):
    """how long is a turn? begin: mm along the scroll where a pair of sheets begins that lie beside each other, d: how many mm further on the inner one lies. The value on which most of them agree is followed to both ends from the place where the most of them do
    leaps: a turn may also be much shorter all at once (papyrus is missing there) and as long as before again, if more than half of the pairs of a stretch say so
    -> middles of the stretches asked (mm), length of the turn that begins there, the pairs of every stretch; None: too little to say"""
    ok = np.isfinite(d) & (d > 3)
    mid = np.arange(step / 2, end, step)
    places = [np.flatnonzero(ok & (np.abs(begin - m) < step)) for m in mid]

    def most(v, wide=0.03):
        e = np.histogram(np.log(v), np.arange(np.log(v.min()) - wide, np.log(v.max()) + 2 * wide, wide))
        m = np.exp(e[1][e[0].argmax()] + wide / 2)
        near = np.abs(v / m - 1) < 0.06
        return float(np.median(v[near])), near.mean()

    def follow(first):
        turn, last, held = np.full(len(mid), np.nan), None, 0
        for q in (first, *range(first + 1, len(mid)), None, *range(first - 1, -1, -1)):
            if q is None:
                last = turn[first]
                continue
            v = d[places[q]]
            near = v if last is None else v[np.abs(np.log(v / last)) < 0.26]
            if last is None or (len(near) >= 30 and most(near)[1] > 0.25):
                last, share = most(near)
            elif leaps and len(v) >= 30:
                near = v
                to, share = most(v)
                if not (share > 0.5 and (to < 1.5 * last or np.nanmin(np.abs(np.log(turn / to))) < 0.1)):  # twice as long is no leap: there the next sheet is torn away, and the one after it answers
                    continue
                last = to
            else:
                continue
            turn[q], held = last, held + share * len(near)
        return held, turn

    # not where the largest share agrees: that may be a stretch at the inner end of which only a few heights have anything left
    firsts = sorted(((most(d[k])[1] * len(k), q) for q, k in enumerate(places) if len(k) >= 60), reverse=True)
    if not firsts:
        return None
    if leaps:  # the best place to begin may lie just where papyrus is missing, and from there the way back is not always found: so begin at several, and the answer that the most pairs agree with counts
        far = []
        for v, q in firsts:
            if len(far) < 8 and all(abs(q - p) > 8 for _, p in far):
                far.append((v, q))
        turn = max((follow(q) for _, q in far), key=lambda a: a[0])[1]
    else:
        turn = follow(firsts[0][1])[1]
    k = np.isfinite(turn)
    if k.sum() < 4:
        return None
    return mid, np.interp(mid, mid[k], median_filter(turn[k], 5, mode="nearest")), places


def turns_on(begin, d, h, mid, turn, places, least=1):
    """by how many mm does a pair of sheets miss the place where the inner one has to lie? One turn further on; or, if the sheets between are torn away, several turns, but then it is as many times as far away (h).
    least: more than one for the pairs between which whole windings are missing. How many turns that makes is said by how far away they are, and not by where they lie now"""
    one, on, off = np.interp(begin, mid, turn), begin, np.full(len(d), np.inf)
    for n in range(1, 9):
        on = on + np.interp(on, mid, turn)
        e = d - (on - begin)
        if n == 1:
            near = np.abs(e) < 0.1 * one
            usual = np.array([np.median(h[k[near[k]]]) if near[k].sum() >= 20 else np.nan for k in places])  # how far away the next sheet is
            k = np.isfinite(usual)
            usual = np.interp(begin, mid[k], usual[k]) if k.any() else np.inf
            off, told = np.where(np.isfinite(e), e, off), np.where(np.asarray(least) > 1, np.clip(np.round(h / usual), least, 8), 0)
        else:
            off = np.where((n == told) | ((told == 0) & (np.abs(e) < np.abs(off)) & (h > (n - 0.6) * usual)), e, off)
    return off, one


def by_turns(X, mm, um, step=25):
    """does a long surface go round the scroll once a turn? The next sheet further in has to lie one turn further on along the papyrus, the next one further out one turn back. And papyrus keeps its length however crushed the scroll is:
    a turn is always shorter than the one round it. That asks for no ink and for no truth. (Where the next sheet is torn away, the one after it lies two turns further on, and twice as far away.)
    -> dict: row and at (row and column of every place that has a sheet beside it), in_order (does one of the two sheets say so?), mm and turn (how long the turn is that begins there), short (how much longer than that a turn further in is). None: less than two turns
    """
    near = sheets_beside([X], um)
    there = np.isfinite(near[..., 6])
    s, on = mm[near[0, :, 2].astype(int)], np.where(there, mm[np.where(there, near[..., 5], 0).astype(int)], np.nan)
    begin, d = np.r_[s, on[1]], np.r_[on[0] - s, s - on[1]]  # where the turn begins that this pair of sheets measures
    T = turn_lengths(begin, d, mm[-1], step, leaps=True)
    if T is None:
        return None
    off, one = turns_on(begin, d, near[..., 6].ravel(), *T)
    has, good = there.any(0), (np.abs(off) < 0.1 * one).reshape(2, -1).any(0)
    r, c, turn = near[0, :, 1].astype(int), near[0, :, 2].astype(int), T[1]
    return dict(row=r[has], at=c[has], in_order=good[has], mm=T[0], turn=turn, short=np.maximum.accumulate(turn[::-1])[::-1] - turn)


def too_short(R):
    """from where to where the turns of a surface are shorter than a turn further in, and by how much at most (mm); None: nowhere. Two millimetres and three in a hundred are left to the measure"""
    bad = np.flatnonzero(R["short"] > np.maximum(2, 0.03 * R["turn"]))
    return (float(R["mm"][bad[0]] - R["mm"][0]), float(R["mm"][bad[-1]] + R["mm"][0]), float(R["short"].max())) if len(bad) else None


def order_of(R):
    """the same for the tables"""
    if R is None:
        return dict(in_order=None, a_turn_mm=None, turns_too_short=None)
    bad = too_short(R)
    return dict(
        in_order=round(float(R["in_order"].mean()), 3), a_turn_mm=[round(float(R["turn"][k]), 1) for k in (0, -1)], turns_too_short=bad and dict(from_mm=round(bad[0]), to_mm=round(bad[1]), up_to_mm=round(bad[2], 1))
    )


def in_words(R):
    if R is None:
        return "the surface goes round the scroll less than twice, so no sheet beside it can say whether it lies right"
    t = f"the sheets beside it: at {R['in_order'].mean():.0%} of {len(R['at'])} places the next one lies where it has to, one turn further on (or back); a turn is {R['turn'][0]:.0f} mm long at the outer end, {R['turn'][-1]:.0f} at the inner one"
    if bad := too_short(R):
        t += f". FROM {bad[0]:.0f} TO {bad[1]:.0f} MM THE TURNS ARE UP TO {bad[2]:.0f} MM TOO SHORT: turns further in are longer, which no roll allows. The pieces lie too close together there, over papyrus that is missing"
    return t


def strip(X, ink, mm, high, limit):
    """the whole scroll in cells of one millimetre: ink and papyrus (share of the cell), winding"""
    size = X.shape[1] * 2, X.shape[0] * 2  # half a node
    I, P = (cv2.resize((ink > t).astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for t in (limit, 0))
    if not I.any():
        raise SystemExit(f"no ink in the ink map (nothing above the grey value {limit}, see --limit and --dark): the gaps between the columns cannot be looked for. Borders can come from elsewhere: --gaps FILE")
    if I.sum() > BOLD * P.sum():  # nearly all that the map holds is ink: its 0 is no hole but papyrus without ink
        print(f"the ink map holds hardly anything but ink ({I.sum() / P.sum():.0%} of what is not 0): its 0 is taken for papyrus without ink", flush=True)
        P = np.maximum(I, cv2.resize(np.isfinite(X[..., 0]).astype(np.float32), size, interpolation=cv2.INTER_NEAREST))
    at = np.interp((np.arange(size[0]) + 0.5) / 2 - 0.5, np.arange(X.shape[1]), mm)
    wide, tall = int(mm[-1]) + 1, int(X.shape[0] * high) + 1
    x, y = np.clip(at.astype(int), 0, wide - 1), np.clip(((np.arange(size[1]) + 0.5) / 2 * high).astype(int), 0, tall - 1)
    dx, dy = np.gradient(at), high / 2
    out = []
    for q in (I, P):
        a = np.zeros((tall, size[0]), np.float32)
        np.add.at(a, y, q * dy)
        b = np.zeros((tall, wide), np.float32)
        np.add.at(b.T, x, (a * dx).T)
        out.append(b)
    return *out, np.interp(np.arange(wide), mm, windings(X, mm))


# ------------------------------------------------------------------ flattening


def shapes(a, b, c):
    """triangles in space laid flat one by one: 2D positions of their corners, the first at 0"""
    e, f = b - a, c - a
    L = np.linalg.norm(e, axis=1)
    u = e / np.maximum(L, 1e-9)[:, None]
    x = (f * u).sum(1)
    y = np.linalg.norm(f - x[:, None] * u, axis=1)
    return np.stack([np.zeros((len(a), 2)), np.stack([L, 0 * L], 1), np.stack([x, y], 1)], 1)


def flatten(S, T, weight, start, rounds=80, enough=0.02):
    """flat positions that let every triangle T keep its shape S as well as possible, up to a rotation of its own (Liu et al. 2008): rotations and positions in turn"""
    n, m = len(start), len(T)
    rows, cols, bx, by, li, lj, lw = [], [], [], [], [], [], []
    for k in range(3):
        i, j, o = (k + 1) % 3, (k + 2) % 3, k
        u, v = S[:, i] - S[:, o], S[:, j] - S[:, o]
        w = weight * np.clip((u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-9), 0.05, 5)
        e = (S[:, i] - S[:, j]) * w[:, None]
        for a, sign in ((T[:, i], 1), (T[:, j], -1)):
            rows.append(a), cols.append(np.arange(m)), bx.append(sign * e[:, 0]), by.append(sign * e[:, 1])
        li.append(T[:, i]), lj.append(T[:, j]), lw.append(w)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    Bx, By = (coo_matrix((np.concatenate(b), (rows, cols)), (n, m)).tocsr() for b in (bx, by))
    i, j, w = map(np.concatenate, (li, lj, lw))
    pin = np.full(n, 1e-6)
    A = coo_matrix((np.r_[w, w, -w, -w, pin], (np.r_[i, j, i, j, np.arange(n)], np.r_[i, j, j, i, np.arange(n)])), (n, n))
    lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
    Cx, Cy, uv = Bx.T.tocsr(), By.T.tocsr(), start.copy()
    for _ in range(rounds):
        t = np.arctan2(Cx @ uv[:, 1] - Cy @ uv[:, 0], Cx @ uv[:, 0] + Cy @ uv[:, 1])
        c, s = np.cos(t), np.sin(t)
        new = lu.solve(np.stack([Bx @ c - By @ s, Bx @ s + By @ c], 1) + pin[:, None] * start)
        far = np.abs(new - uv).max()
        uv = new
        if far < enough:
            break
    return uv


def true_to_size(S, uv, T):
    """share of the papyrus that has its true size within a tenth in every direction, share that is folded over"""
    a, b = uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]
    area = 0.5 * np.abs(S[:, 1, 0] * S[:, 2, 1])
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    ok = (np.abs(det) > 1e-9) & (area > 1e-9)
    p, q, a, b, d = S[ok, 1], S[ok, 2], a[ok], b[ok], det[ok]  # the map from the picture to the papyrus, and its largest and smallest stretch
    j00, j01, j10, j11 = ((p[:, 0] * b[:, 1] - q[:, 0] * a[:, 1]) / d, (q[:, 0] * a[:, 0] - p[:, 0] * b[:, 0]) / d, (p[:, 1] * b[:, 1] - q[:, 1] * a[:, 1]) / d, (q[:, 1] * a[:, 0] - p[:, 1] * b[:, 0]) / d)
    m, n = np.hypot(j00 + j11, j10 - j01) / 2, np.hypot(j00 - j11, j10 + j01) / 2
    good = (m + n < 1.1) & (np.abs(m - n) > 0.9) & (d > 0)
    return float(area[ok][good].sum() / area.sum()), float(area[ok][det[ok] < 0].sum() / area.sum())


def raster(uv, T, V, cell):
    """values V of the corners on a regular grid over the flat picture, nan outside the triangles; the place of its first node"""
    lo = np.floor(uv[np.unique(T)].min(0) / cell) * cell
    W, H = (np.ceil((uv[np.unique(T)].max(0) - lo) / cell)).astype(int) + 1
    out = np.full((H * W, V.shape[1]), np.nan, np.float32)
    p = ((uv - lo) / cell)[T]
    first, last = np.ceil(p.min(1) - 1e-6).astype(int), np.floor(p.max(1) + 1e-6).astype(int)
    d = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    for dy in range(int((last - first)[:, 1].max()) + 1):
        for dx in range(int((last - first)[:, 0].max()) + 1):
            x, y = first[:, 0] + dx, first[:, 1] + dy
            k = np.flatnonzero((x <= last[:, 0]) & (y <= last[:, 1]) & (np.abs(d) > 1e-9))
            q, x, y = p[k], x[k], y[k]
            b = ((x - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (y - q[:, 0, 1])) / d[k]
            c = ((q[:, 1, 0] - q[:, 0, 0]) * (y - q[:, 0, 1]) - (x - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])) / d[k]
            i = (b > -1e-6) & (c > -1e-6) & (b + c < 1 + 1e-6)
            t = T[k[i]]
            out[y[i] * W + x[i]] = (1 - b - c)[i, None] * V[t[:, 0]] + b[i, None] * V[t[:, 1]] + c[i, None] * V[t[:, 2]]
    return out.reshape(H, W, -1), lo


def corners(ok):
    """two triangles for every cell of a grid: their corners, and whether all four corners of the cell are there"""
    R, C = ok.shape
    ix = np.arange(R * C).reshape(R, C)
    a, b, c, d = (q.reshape(-1) for q in (ix[:-1, :-1], ix[:-1, 1:], ix[1:, :-1], ix[1:, 1:]))
    there = ok.reshape(-1)[np.stack([a, b, c, d])].all(0)
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)]), np.tile(there, 2)


def column(X, mm, high, inside, cell_mm, every=2, tear=1.6, smooth=0.0, rounds=80):
    """one column: a piece of the grid (X, mm: its millimetres along the scroll, inside: which nodes belong to it) -> positions and old places on a regular grid true to size, the place of its first node (mm), which nodes it holds, numbers"""
    R, C = X.shape[:2]
    P = X.astype(np.float64)
    ok = np.isfinite(P[..., 0]) & inside
    if smooth:  # noise adds length
        w = np.isfinite(P[..., 0]).astype(float)
        P = np.stack([gaussian_filter(np.nan_to_num(P[..., k]) * w, smooth) for k in range(3)], -1) / np.maximum(gaussian_filter(w, smooth), 1e-6)[..., None]
        P[w == 0] = np.nan
    flat0 = np.stack(np.broadcast_arrays(mm[None], np.arange(R)[:, None] * high), -1).astype(np.float64)

    def parts(p, on, f):
        T, there = corners(on)
        q, g = np.nan_to_num(p.reshape(-1, 3)), f.reshape(-1, 2)
        S = shapes(*(q[T[:, k]] for k in range(3)))
        G = np.concatenate([g[T], np.zeros((len(T), 3, 1))], 2)
        nominal = shapes(G[:, 0], G[:, 1], G[:, 2])
        size = lambda s: np.stack([np.linalg.norm(s[:, 1], axis=1), np.linalg.norm(s[:, 2], axis=1), np.linalg.norm(s[:, 1] - s[:, 2], axis=1)], 1)
        real = there & (size(S) < tear * size(nominal)).all(1) & (S[:, 2, 1] * S[:, 1, 0] > 0.2 * nominal[:, 2, 1] * nominal[:, 1, 0])
        return T, np.where(real[:, None, None], S, nominal), real

    # coarse nodes first: the flat positions are smooth, so those between them follow
    k = [np.unique(np.r_[np.arange(0, n - 1, every), n - 1]) for n in (R, C)]
    T, S, real = parts(P[np.ix_(*k)] * column.unit, ok[np.ix_(*k)], flat0[np.ix_(*k)])
    uv = flatten(S, T, np.where(real, 1.0, SOFT), flat0[np.ix_(*k)].reshape(-1, 2), rounds)
    at = [np.interp(np.arange(n), q, np.arange(len(q))) for n, q in zip((R, C), k)]
    fine = np.stack([map_coordinates(uv[:, j].reshape(len(k[0]), len(k[1])), np.meshgrid(*at, indexing="ij"), order=1) for j in range(2)], -1)
    T, S, real = parts(P * column.unit, ok, flat0)
    T, S = T[real], S[real]
    if len(T) < 100:
        return None
    used = np.zeros(R * C, bool)
    used[T] = True
    before, now = flat0.reshape(-1, 2), fine.reshape(-1, 2)
    n = np.unique(T)  # turned and moved as a whole back to where it lies in the scroll
    a, b = now[n] - now[n].mean(0), before[n] - before[n].mean(0)
    t = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(t), np.sin(t)
    now = (now - now[n].mean(0)) @ np.array([[c, s], [-s, c]]) + before[n].mean(0)
    rr, cc = np.mgrid[:R, :C]
    V, lo = raster(now, T, np.concatenate([np.nan_to_num(P.reshape(-1, 3)), rr.reshape(-1, 1), cc.reshape(-1, 1)], 1), cell_mm)
    good0, _ = true_to_size(S, before, T)
    good, over = true_to_size(S, now, T)
    area = 0.5 * (S[:, 1, 0] * S[:, 2, 1]).sum() / 100
    return (
        V,
        lo,
        used.reshape(R, C),
        dict(papyrus_cm2=round(float(area), 1), true_to_size_before=round(good0, 3), true_to_size=round(good, 3), folded_over=round(over, 4), left_out_as_torn=round(float(1 - real[corners(ok)[1]].mean()), 4)),
    )


column.unit = 1.0  # mm of a voxel; set by the program


# ------------------------------------------------------------------ pictures


def words(P, text, x, y, size):
    cv2.putText(P, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), max(1, round(2 * size)), cv2.LINE_AA)


def write(f, P):
    ok, data = cv2.imencode(".png", P, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    Path(f).write_bytes(data.tobytes())


def show(V, ink, shape, cell_mm, px_mm):
    """the ink map on the new layout: V holds the old row and column of every new node; dark = ink"""
    H, W = (int(np.ceil((n - 1) * cell_mm / px_mm)) for n in V.shape[:2])
    y, x = (np.arange(n) * px_mm / cell_mm for n in (H, W))
    on = np.isfinite(V[..., 3]).astype(np.float32)
    my, mx = np.meshgrid(y.astype(np.float32), x.astype(np.float32), indexing="ij")
    there = cv2.remap(on, mx, my, cv2.INTER_LINEAR)
    old = [cv2.remap(np.nan_to_num(V[..., k]) * on, mx, my, cv2.INTER_LINEAR) / np.maximum(there, 1e-6) for k in (3, 4)]
    scale = [ink.shape[k] / shape[k] for k in range(2)]
    q = [(o * s + (s - 1) / 2).astype(np.float32) for o, s in zip(old, scale)]
    x0, x1 = int(max(0, q[1][there > 0.5].min() - 4)), int(min(ink.shape[1], q[1][there > 0.5].max() + 5))
    g = cv2.remap(ink[:, x0:x1], q[1] - x0, q[0], cv2.INTER_LINEAR)
    P = cv2.cvtColor((244 - np.round(g.astype(np.float32) * 232 / 255)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    P[there <= 0.5] = HOLE
    return P


def framed(P, px_mm, text):
    h, w = P.shape[:2]
    F = np.full((h + 2 * EDGE + 50, w + 2 * EDGE, 3), 255, np.uint8)
    F[EDGE : EDGE + h, EDGE : EDGE + w] = P
    n, y = round(10 / px_mm), h + 2 * EDGE
    F[y : y + 7, EDGE : EDGE + n] = 0
    words(F, "1 cm", EDGE + n + 12, y + 12, 0.7)
    words(F, text, EDGE + n + 110, y + 12, 0.7)
    return F


def banner(O, table, scroll, px_mm, high):
    """all columns side by side, each at its height in the scroll"""
    P = [cv2.imdecode(np.fromfile(O / f"{t['name']}.png", np.uint8), cv2.IMREAD_COLOR)[EDGE : -EDGE - 50, EDGE:-EDGE] for t in table]
    top = min(t["top_mm"] for t in table)
    y0 = [round((t["top_mm"] - top) / px_mm) for t in table]
    tall, gap = max(y + p.shape[0] for y, p in zip(y0, P)), 16
    s = min(high / tall, WIDEST / sum(p.shape[1] + gap for p in P), 1.0)
    B = np.full((round(tall * s) + 90, round(sum(p.shape[1] + gap for p in P) * s) + 20, 3), 255, np.uint8)
    x = gap
    for t, y, p in zip(table, y0, P):
        q = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        a, b = 40 + round(y * s), round(x * s)
        q = q[: B.shape[0] - a, : B.shape[1] - b]
        B[a : a + q.shape[0], b : b + q.shape[1]] = q
        words(B, str(t["column"]), b + 4, 30, 0.8)
        x += p.shape[1] + gap
    n = max(1, round(10 / px_mm * s))
    B[-24:-18, 12 : 12 + n] = 0
    words(B, f"1 cm   {scroll}, {len(table)} columns", 12 + n + 10, B.shape[0] - 14, 0.6)
    write(O / "banner.png", B)
    return B.shape


def areas(X, state, um):
    """cm2 of papyrus in every state, measured in space"""
    out = np.zeros(5)
    for c in range(0, X.shape[1], 4000):
        a, b = max(0, c - 1), min(X.shape[1], c + 4001)
        with np.errstate(all="ignore"):
            q = np.linalg.norm(np.cross(np.gradient(X[:, a:b], axis=1), np.gradient(X[:, a:b], axis=0)), axis=-1)[:, c - a : c - a + 4000]
        s = state[:, c : c + 4000]
        if (s > 0).any():
            ok = np.isfinite(q)
            usual = np.median(q[ok]) if ok.any() else 0  # at the edge of a hole, and where the grid leads over to another sheet
            out += np.bincount(s.ravel(), weights=np.where(ok, np.minimum(q, 2 * usual), usual).ravel(), minlength=5)
    return out * (um / 1e4) ** 2


def balance(state, mm, text, wide=2400):
    """where the papyrus has gone: the whole surface in a few rows, small"""
    H, W = state.shape
    n = int(np.clip(round((W / H / 4) ** 0.5), 1, 8))
    w = -(-W // n)
    P = np.full((H, w * n, 3), 255, np.uint8)
    P[:, :W] = np.array([(255, 255, 255), (90, 200, 240), (60, 60, 210), (205, 205, 205), (240, 220, 190)], np.uint8)[state]
    s, rows = wide / w, []
    for i in range(n):
        rows += [cv2.resize(P[:, i * w : (i + 1) * w], (wide, max(1, round(H * s))), interpolation=cv2.INTER_AREA), np.full((12, wide, 3), 255, np.uint8)]
    foot = np.full((40, wide, 3), 255, np.uint8)
    foot[8:14, 10 : 10 + round(100 / mm * s)] = 0
    words(foot, "10 cm   " + text, 22 + round(100 / mm * s), 20, 0.6)
    return np.concatenate([*rows, foot])


# ------------------------------------------------------------------ all of it


def numbers(text, n):
    if not text:
        return list(range(1, n + 1))
    out = []
    for q in text.split(","):
        a, _, b = q.partition("-")
        out += range(int(a), int(b or a) + 1)
    if any(not 1 <= k <= n for k in out):
        print(f"columns {', '.join(str(k) for k in out if not 1 <= k <= n)}: there are only {n}", flush=True)
    return [k for k in out if 1 <= k <= n]


def main(a):
    import tifffile

    from column_find import look, verdict

    if a.ink and not a.out:
        raise SystemExit("MESH INK OUT; or MESH alone, to ask only whether the surface lies right")
    t0, O = time.time(), Path(a.out or ".")
    O.mkdir(parents=True, exist_ok=True)
    X, spacing, meta = surface(a.mesh)
    um = a.um or float(meta.get("voxel_size_um") or 0)
    if not um:
        raise SystemExit("how large is a voxel of the scan in which the mesh lies? --um 9.6")
    column.unit = um / 1000
    scroll = a.scroll or str(meta.get("scroll") or Path(a.mesh).resolve().name)
    if a.ink and a.ink != "-":
        fits(a.ink, X, Path(a.mesh).resolve().name)
    if a.ink == "-" and not a.gaps:
        raise SystemExit("without an ink map the gaps between the columns cannot be looked for: --gaps FILE")
    ink = picture(a.ink, a.dark) if a.ink and a.ink != "-" else np.zeros(X.shape[:2], np.uint8)
    c, r, sure = as_read(X, a.left)
    over = (1, 1)
    if min(sure) < 0.65:
        print(f"which way the page is read cannot be told from the surface ({sure[0]:.0%}, {sure[1]:.0%}): it is taken as it lies, the text has to run to the right with the top of the page above", flush=True)
    elif a.as_it_lies:
        print("the page is taken as it lies" + (", although the surface says that it should be turned over" if c or r else ""), flush=True)
    elif c or r:
        over = (-1 if r else 1, -1 if c else 1)
        X, ink = X[:: over[0], :: over[1]].copy(), ink[:: over[0], :: over[1]].copy()
        print(f"{'turned by 180 degrees' if c and r else 'MIRRORED'}: only so the text goes on inwards and stands on the inner side ({sure[0]:.0%} and {sure[1]:.0%} of the papyrus say so)", flush=True)
    here = Path(a.mesh).resolve().parent  # what join_windings.py has written beside the mesh
    made = {q: tifffile.imread(here / f"{q}.tif") for q in ("winding", "confidence") if (here / f"{q}.tif").exists()}
    made = {q: v[:: over[0], :: over[1]] for q, v in made.items() if v.shape == X.shape[:2]}
    seams = json.loads((here / "windings.json").read_text(encoding="utf8"))["windings"] if "winding" in made and (here / "windings.json").exists() else None
    mm, high = lengths(X, um)
    print(
        f"{scroll}: {X.shape[1]} x {X.shape[0]} nodes, {mm[-1] / 1000:.2f} m long (its grid says {X.shape[1] * spacing * um / 1e6:.2f} m), {X.shape[0] * high:.0f} mm high; {f'ink map {ink.shape[1]} x {ink.shape[0]} px' if a.ink and a.ink != '-' else 'no ink map'}; {time.time() - t0:.0f} s",
        flush=True,
    )
    R = by_turns(X, mm, um)
    print(f"{in_words(R)}; {time.time() - t0:.0f} s", flush=True)
    if not a.out:
        if R and seams:
            k = made["winding"][R["row"], R["at"]]
            few = [f"{w['winding']} {R['in_order'][k == q].mean():.0%}" for q, w in enumerate(seams) if (k == q).sum() >= 30 and R["in_order"][k == q].mean() < 0.7]
            print("windings with less than 70 % in order: " + (", ".join(few) or "none"))
        return
    if a.gaps:
        G = json.loads(Path(a.gaps).read_text(encoding="utf8"))
        if len(G["gaps_mm"]) < 2 or np.any(np.diff(G["gaps_mm"]) <= 0):
            raise SystemExit(f"{a.gaps}: gaps_mm needs two numbers or more, each larger than the one before")
        G = dict(sure=[1.0] * len(G["gaps_mm"]), every_mm=round(float(np.median(np.diff(G["gaps_mm"]))), 1)) | G
    else:
        I, P, turn = strip(X, ink, mm, high, a.limit)
        np.savez_compressed(O / "strip.npz", ink=I, on=P, turn=turn)
        G = look(I, P, turn, times=a.times)
        if not G["rhythm"]:
            G["sure"] = None
        (O / "gaps.json").write_text(json.dumps(G, indent=1), encoding="utf8", newline="\n")
        print(f"a column every {G['every_mm']} mm, {len(G['gaps_mm'])} gaps, leaning by {G['lean']:+.2f} mm for every mm downwards; {verdict(G)}; {time.time() - t0:.0f} s", flush=True)
    gaps, sure, lean = np.array(G["gaps_mm"], float), G["sure"], G.get("lean", 0.0)
    guess = not G.get("rhythm", True)
    height = (np.arange(X.shape[0]) - (X.shape[0] - 1) / 2) * high
    n, digits, table = len(gaps) - 1, max(2, len(str(len(gaps) - 1))), []
    cell_mm = a.cell * um / 1000
    state = np.isfinite(X[..., 0]).astype(np.uint8)  # 0 hole, 1 papyrus in no column, 2 inside the borders of a column, but left out as torn, 3 in a column, 4 in a column that was not asked for
    for k in numbers(a.columns, n):
        l, r = gaps[k - 1] - a.margin, gaps[k] + a.margin
        reach = abs(lean) * abs(height).max()
        c0, c1 = max(0, np.searchsorted(mm, l - reach) - 2), min(X.shape[1], np.searchsorted(mm, r + reach) + 3)
        line = lean * height[:, None]
        inside = (mm[None, c0:c1] >= l + line) & (mm[None, c0:c1] <= r + line)
        got = column(X[:, c0:c1], mm[c0:c1], high, inside, cell_mm, a.every, a.tear, a.smooth)
        if got is None:
            print(f"column {k}: hardly any papyrus", flush=True)
            continue
        V, lo, used, N = got
        state[:, c0:c1] = np.maximum(state[:, c0:c1], np.where(used, 3, np.where(inside & np.isfinite(X[:, c0:c1, 0]), 2, 0)))
        V[..., 4] += c0
        name = f"column_{k:0{digits}d}"
        D = O / f"{name}.tifxyz"
        D.mkdir(exist_ok=True)
        ok = np.isfinite(V[..., 0])
        there = np.where(ok[..., None], V[..., :3], -1).astype(np.float32)
        for i, q in enumerate("xyz"):
            tifffile.imwrite(D / f"{q}.tif", there[..., i], compression="zlib")
        v = V[ok][:, :3]
        (D / "meta.json").write_text(
            json.dumps(
                dict(
                    format="tifxyz",
                    type="seg",
                    uuid=number(f"{scroll} {name}", there),
                    name=name,
                    scroll=scroll,
                    scale=[1 / a.cell] * 2,
                    bbox=[v.min(0).tolist(), v.max(0).tolist()],
                    area_cm2=N["papyrus_cm2"],
                    voxel_size_um=um,
                    cut_from=meta.get("name") or Path(a.mesh).resolve().name,
                    between_mm=[round(float(gaps[k - 1]), 1), round(float(gaps[k]), 1)],
                    margin_mm=a.margin,
                    **{q: meta[q] for q in ("volume", "volume_uuid", "scale_factor", "scan") if q in meta},
                ),
                indent=1,
            ),
            encoding="utf8",
            newline="\n",
        )
        P = show(V, ink, X.shape[:2], cell_mm, a.px / 1000)
        write(O / f"{name}.png", framed(P, a.px / 1000, f"{scroll}  {name}"))
        t = dict(
            column=k,
            name=name,
            from_mm=round(float(gaps[k - 1])),
            to_mm=round(float(gaps[k])),
            borders_sure=None if guess else [sure[k - 1], sure[k]],
            top_mm=round(float(lo[1]), 1),
            z=[round(float(v[:, 2].min())), round(float(v[:, 2].max()))],
            **N,
        )
        more = ""
        if seams:
            at = tuple(np.round(V[ok][:, 3:5]).astype(int).T)
            w = made["winding"][at]
            n_ = np.bincount(w[w >= 0], minlength=len(seams)) / max((w >= 0).sum(), 1)
            t["windings"] = {seams[i]["winding"]: round(float(n_[i]), 3) for i in np.flatnonzero(n_ >= 0.01)}
            t["seams_go_on"] = {f"{seams[i]['winding']}-{seams[i + 1]['winding']}": seams[i]["seam_to_the_next"]["go_on"] for i in range(len(seams) - 1) if min(n_[i], n_[i + 1]) >= 0.01}
            more = f"; {len(t['windings'])} winding{'s' if len(t['windings']) > 1 else ''}" + (f", worst seam {min(t['seams_go_on'].values()):.0%}" if t["seams_go_on"] else "")
            if "confidence" in made:
                s = made["confidence"][at]
                t["sure_of_the_sheet"] = round(float((s[s > 0] >= 80).mean()), 3) if (s > 0).any() else None
                more += f", sure of the sheet on {t['sure_of_the_sheet'] or 0:.0%}"
        if R:
            along = mm[R["at"]] - lean * height[R["row"]]
            here_ = (along >= gaps[k - 1]) & (along < gaps[k])
            t["in_order"] = round(float(R["in_order"][here_].mean()), 3) if here_.sum() >= 30 else None  # share of the places whose neighbours in the scroll lie one turn on or back
            if t["in_order"] is not None and t["in_order"] < 0.7:
                more += f"; IN ORDER WITH THE SHEETS BESIDE IT ON {t['in_order']:.0%} ONLY: the rest runs through the air where papyrus is lost, crosses other sheets or lies on a wrong one"
        wide = float(gaps[k] - gaps[k - 1])
        if abs(wide - G["every_mm"]) > 0.25 * G["every_mm"]:
            more += f"; {wide:.0f} MM WIDE WHERE {G['every_mm']:.0f} ARE USUAL: a gap may be missing or one too many, or the surface goes over to another winding"
        table.append(t)
        print(
            f"{name}: {t['from_mm']} to {t['to_mm']} mm, {'borders not known' if guess else f'borders sure to {sure[k - 1]:.2f} and {sure[k]:.2f}'}; {N['papyrus_cm2']:.0f} cm2; true to size within a tenth: {N['true_to_size_before']:.0%} before the flattening, {N['true_to_size']:.0%} after it; folded over {N['folded_over']:.2%}, torn {N['left_out_as_torn']:.2%}{more}; {time.time() - t0:.0f} s",
            flush=True,
        )
    if not table:
        raise SystemExit("no column")
    b = banner(O, table, scroll + (", BORDERS NOT KNOWN: no rhythm" if guess else ""), a.px / 1000, a.high)
    asked = {t["column"] for t in table}
    for k in [k for k in range(1, n + 1) if a.columns and k not in asked]:
        c0, c1 = np.searchsorted(mm, [gaps[k - 1] - abs(lean) * abs(height).max(), gaps[k] + abs(lean) * abs(height).max()])
        line = lean * height[:, None]
        state[:, c0:c1][(state[:, c0:c1] == 1) & (mm[None, c0:c1] >= gaps[k - 1] + line) & (mm[None, c0:c1] <= gaps[k] + line)] = 4
    cm2 = areas(X, state, um).round(1)
    left = dict(papyrus=round(float(cm2[1:].sum()), 1), in_columns=float(cm2[3]), torn=float(cm2[2]), in_no_column=float(cm2[1]), in_columns_not_asked_for=float(cm2[4]))
    write(
        O / "left_over.png",
        balance(
            state,
            float(np.median(np.diff(mm))),
            f"{left['in_columns']:.0f} of {left['papyrus']:.0f} cm2 in columns (grey), {left['torn']:.0f} left out as torn (red), {left['in_no_column']:.0f} in no column (yellow)"
            + (f", {left['in_columns_not_asked_for']:.0f} in columns that were not asked for (blue)" if a.columns else ""),
        ),
    )
    w = np.array([t["papyrus_cm2"] for t in table])
    mean = lambda q: float((np.array([t[q] for t in table]) * w).sum() / w.sum())
    (O / "columns.json").write_text(
        json.dumps(
            dict(
                scroll=scroll,
                voxel_size_um=um,
                every_mm=G["every_mm"],
                lean=lean,
                rhythm=G.get("rhythm"),
                evidence=G.get("evidence"),
                reached_by_chance=G.get("reached_by_chance"),
                **order_of(R),
                area_cm2=left,
                columns=table,
            ),
            indent=1,
        ),
        encoding="utf8",
        newline="\n",
    )
    old = sorted({f.stem.split(".")[0] for f in O.glob("column_*.*")} - {t["name"] for t in table})
    if old:
        print(f"{old[0]}{f' to {old[-1]}' if len(old) > 1 else ''} in this folder ({len(old)}) {'are' if len(old) > 1 else 'is'} from an earlier run", flush=True)
    others = f", {left['in_columns_not_asked_for']:.0f} in columns that were not asked for" if a.columns else ""
    print(
        f"{len(table)} columns, {w.sum():.0f} cm2 of papyrus with their margins; of {left['papyrus']:.0f} cm2 on the surface {left['in_columns']:.0f} are in columns, {left['torn']:.0f} left out as torn, {left['in_no_column']:.0f} in no column{others}; true to size within a tenth in every direction: {mean('true_to_size_before'):.1%} before the flattening, {mean('true_to_size'):.1%} after it; banner {b[1]} x {b[0]} px; {time.time() - t0:.0f} s -> {O}"
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("ink", nargs="?", help="its ink map; - if there is none (then --gaps)")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--um", type=float, default=0, help="size of a voxel of the scan in which the mesh lies (default: voxel_size_um of meta.json)")
    ap.add_argument("--scroll", default="", help="name of the scroll, for the pictures")
    ap.add_argument("--dark", action="store_true", help="in the ink map dark is ink")
    ap.add_argument("--left", action="store_true", help="the scan is stored left-handed (left_handed_coordinates in the catalogue of the open data)")
    ap.add_argument("--as-it-lies", action="store_true", help="never turn the page over")
    ap.add_argument("--limit", type=int, default=128, help="grey value above which the ink map counts as ink when the gaps are sought")
    ap.add_argument("--gaps", default="", help="take the gaps from this file instead of looking for them: gaps_mm, and if known lean, sure, every_mm")
    ap.add_argument("--columns", default="", help="only these columns: 1-20 or 3,5,120-140")
    ap.add_argument("--margin", type=float, default=5, help="mm of papyrus on both sides of a column beyond the middle of its gaps")
    ap.add_argument("--cell", type=float, default=20, help="voxels between two nodes of the new meshes")
    ap.add_argument("--every", type=int, default=2, help="flatten with every n-th node, the others follow")
    ap.add_argument("--tear", type=float, default=1.6, help="papyrus stretched more than this is taken for a leap over several sheets and left out; a step to the sheet beside it stretches only 1.2 to 1.4 times")
    ap.add_argument("--smooth", type=float, default=0, help="nodes over which the positions are smoothed before lengths are measured (for noisy surfaces)")
    ap.add_argument("--pixel-um", "--px", dest="px", type=float, default=50, help="um of a pixel of the pictures")
    ap.add_argument("--high", type=int, default=900, help="px of the banner from top to bottom, at most")
    ap.add_argument("--times", type=int, default=200, help="how often the strip is laid together by lot to see what chance finds, at most (20 are enough where the answer is clear)")
    main(ap.parse_args())
