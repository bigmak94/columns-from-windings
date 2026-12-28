"""Test of join_windings.py on a made-up damaged scroll whose truth is known

    python tests/test_join.py [FOLDER]       FOLDER: any empty folder (340 MB; without it a temporary one); SEED=4 in front of it: another scroll of the same kind

A sheet 1.7 m long and 130 mm high is rolled up, one winding 125 um from the next; the roll is squashed, waves a little, leans by nine degrees in the scan and is bent by three to either side. It is cut into windings as an unrolling program
does it: from one seam line to the next, some overlap, some leave a gap. In the core only a band 28 mm high is left, and there the sheet is stretched, now above, now below, by up to two in a hundred: laid flat by itself such a band does not
run straight. Papyrus is missing: holes, ragged edges, and tears from side to side, so that a winding falls into pieces that hang by nothing; each of them has been laid down by itself, turned by some degrees and shifted, as unrolling
programs do it. Two windings have lost the far half of some rows, and there the torn edge is bent onto the winding beside it: whoever leads these rows on meets the wrong turn. At one of the two that is so for most of the rows that meet
anything, because its true end has survived over 12 mm of the height only. Some windings are stored mirrored, some upside down; they are
numbered from the inside to the outside. Each winding has an ink map with dots every 5 mm (and a small mark right of each dot).
Asked: does every place of the long surface lie on the sheet; how far are places on the long surface from where they are on the sheet, near by (over seams and tears) and far away; is the ink where it belongs; does to_long() find places again?
And once more with one winding left out of the list and papyrus cut away at another seam: does the program say where one is missing, does the real gap stay joined, and do the windings beyond the missing one lie where they belong?
And a third time as if one side of the scroll had broken away: from the outer four windings 30 mm of papyrus are cut out from top to bottom, and the two halves of each are stored 8 to 20 mm too close together. Nothing joins them any more but the
sheets beside them. Does the program find how far apart they were? And three millimetres outside the scroll there is a scrap beside which lies nothing: does it stay outside when the halves are moved?
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, label, map_coordinates

ROOT, O = Path(__file__).resolve().parents[1], Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="join_"))
sys.path.insert(0, str(ROOT))
from join_windings import to_long  # noqa: E402

UM, STEP, WALL, HIGH = 9.362, 18, 13.4, 130.0  # um a voxel, voxels a node, voxels from winding to winding, mm
mm = 1000 / UM
rng = np.random.default_rng(int(os.environ.get("SEED", 3)))

# the cross section: a squashed spiral with waves, read from the outside to the inside; s: voxels along it
t = np.linspace(0, 13, 400001)  # turns
r = (2150 - WALL * t) * (1 + 0.16 * np.cos(4 * np.pi * t + 0.4) + 0.012 * np.sin(2 * np.pi * 9 * t))
x, y = r * np.cos(2 * np.pi * t), -r * np.sin(2 * np.pi * t)
s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
lean = np.radians(9)
turn = np.array([[np.cos(lean), 0, np.sin(lean)], [0, 1, 0], [-np.sin(lean), 0, np.cos(lean)]])
back = lambda P: (P - [4000, 4000, 7000]) @ turn  # scan -> upright scroll
core = np.interp(9.5, t, s)  # voxels along the sheet at which the narrow part begins
TALL, LEANS = HIGH * mm, np.tan(np.radians(3))  # voxels; how steeply the axis leans at the top and at the bottom
bent, slope = lambda h: LEANS * (h - TALL / 2) ** 2 / TALL, lambda h: 2 * LEANS * (h - TALL / 2) / TALL  # how far the axis lies beside a straight line at height h, how steeply it leans there
BITTEN = {1: 0.33, 7: 0.42}  # windings in which a band of the height is torn off after this share of the turn; its torn edge lies on the winding beside it


def wide(a, h, rho):
    """how much wider than the spiral the sheet runs: it waves from top to bottom, and the core is a cone, now one way, now the other"""
    return 1 + 4 * np.sin(h / 150) / np.maximum(rho, 1) + np.clip((a - core) / (40 * mm), 0, 1) * 0.04 * np.sin((a - core) / mm / 80) * (h / mm - (HIGH - 14)) / 28


def place(a, h, down=0.0):
    """voxels along the sheet and down the page -> place in the scan. down: voxels by which the papyrus is pressed towards the middle of the scroll"""
    x_, y_ = np.interp(a, s, x), np.interp(a, s, y)
    rho = np.hypot(x_, y_)
    x_, y_ = (q * (wide(a, h, rho) - down / rho) for q in (x_, y_))
    n = np.hypot(1, slope(h))  # the cross section stands upright on the bent axis
    return np.stack([bent(h) + x_ / n, y_, TALL / 2 - h + x_ * slope(h) / n], -1) @ turn.T + [4000, 4000, 7000]


def height(Q):
    """place in the upright scroll -> place in its cross section, height"""
    h = TALL / 2 - Q[:, 2]
    for _ in range(12):
        n = np.hypot(1, slope(h))
        x_ = (Q[:, 0] - bent(h)) * n
        h = TALL / 2 - Q[:, 2] + x_ * slope(h) / n
    return np.stack([x_, Q[:, 1]], 1), h


def dots(a, h):
    u, v = a / mm, h / mm
    i, j = np.round(u / 5), np.round(v / 5)
    return (np.hypot(u - 5 * i, v - 5 * j) < 0.45) | (np.hypot(u - 5 * i - 1.2, v - 5 * j) < 0.25)


names, truth = [], {}
ends = np.interp(np.arange(0, 13.01, 1.0), t, s)
for k, (s0, s1) in enumerate(zip(ends, ends[1:])):
    before, after = rng.uniform(-60, 250, 2)  # voxels: some gaps, some that overlap
    h, w = int(HIGH * mm / STEP) + 30, int((s1 - s0 + before + after) / STEP) + 30
    rr, cc = np.mgrid[:h, :w].astype(float)
    A = B = np.zeros((h, w))
    # tears: bands that hang by nothing
    cuts = np.sort(rng.uniform(0.2, 0.8, rng.integers(0, 4))) * h if k not in BITTEN else np.array([0.33, 0.66]) * h
    band = np.zeros((h, w), int)
    tear = np.zeros((h, w), bool)
    for q in cuts:
        line = q + 6 * np.sin(cc[0] / 40 + rng.uniform(0, 6))
        slit = rng.uniform(2, 14)
        band += rr > line
        tear |= np.abs(rr - line) < slit / 2 * (1 + 0.5 * np.sin(cc / 25))
    A, B = np.zeros((h, w)), np.zeros((h, w))
    for b in range(band.max() + 1):
        m = band == b
        f, dx, dy = np.radians(rng.normal(0, 2.5)), rng.normal(0, 0.8) * mm, rng.normal(0, 0.8) * mm
        u, v = (cc - w / 2) * STEP, (rr - rr[m].mean()) * STEP
        a_, b_ = np.cos(f) * u - np.sin(f) * v + dx, np.sin(f) * u + np.cos(f) * v + dy
        A[m], B[m] = a_[m] + (s0 - before + s1 + after) / 2, b_[m] + (rr[m].mean() - 15) * STEP
    ok = (A > s0 - before + 30 * np.sin(rr / 9)) & (A < s1 + after + 30 * np.sin(rr / 7 + 2)) & (B > 40 + 90 * (1 + np.sin(cc / 33))) & (B < HIGH * mm - 40 - 90 * (1 + np.cos(cc / 41)))
    ok &= (A > 0) & (A < s[-1]) & ~tear & ((k < 9) | (B > (HIGH - 28) * mm))
    n = gaussian_filter(rng.standard_normal((h, w)), 6)
    ok &= n < np.quantile(n, 0.94)
    down = np.zeros((h, w))
    if k in BITTEN:  # the last centimetre before the edge sinks onto the winding beside it and goes on along it
        edge = s0 + BITTEN[k] * (s1 - s0) + 60 * np.sin(rr / 11)
        down = np.where(band == 1, WALL * (lambda v: v * v * (3 - 2 * v))(np.clip(1 - (edge - A) / (10 * mm), 0, 1)), 0)
        ok &= (band != 1) | (A < edge)
        if k == 1:
            ok &= (A < s1 - 8 * mm) | (np.abs(B - 0.2 * HIGH * mm) < 6 * mm)
    X = np.where(ok[..., None], place(A, B, down) + rng.normal(0, 0.25, (h, w, 3)), -1).astype(np.float32)
    px = 5
    q = lambda n_: (np.arange(n_ * px) + 0.5) / px - 0.5
    yy, xx = np.meshgrid(q(h), q(w), indexing="ij")
    Af, Bf = (map_coordinates(v, [yy, xx], order=1, mode="nearest") for v in (A, B))
    same = map_coordinates(band.astype(float), [yy, xx], order=1, mode="nearest")
    paper = (map_coordinates(ok.astype(float), [yy, xx], order=1, mode="nearest") > 0.5) & (np.abs(same - np.round(same)) < 1e-6)
    I = np.where(paper, np.where(dots(Af, Bf), 230, 12), 0).astype(np.uint8)
    fr, fc = k % 5 == 2, k % 4 != 3  # stored: columns against the reading direction, some along it, some upside down
    X, I, A, B, ok = (v[:: -1 if fr else 1, :: -1 if fc else 1] for v in (X, I, A, B, ok))
    name = f"w{13 - k:03d}"  # numbered from the inside
    d = O / name
    d.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(d / f"{c}.tif", X[..., i])
    (d / "meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid=name, scale=[1 / STEP] * 2, volume_uuid="made up")))
    tifffile.imwrite(d / "ink.tif", I)
    names.append(name)
    truth[name] = (A, B, ok)
print(f"13 windings are made in {O}; joining them takes a few minutes", flush=True)
P = subprocess.run(
    [sys.executable, "-W", "ignore", str(ROOT / "join_windings.py"), str(O / "out"), *[f"{O / n}={O / n / 'ink.tif'}" for n in names[::-1]], "--um", str(UM), "--talk"],
    capture_output=True,
    encoding="utf8",
    env={**__import__("os").environ, "PYTHONUTF8": "1"},
)
print(P.stdout[-7000:], P.stderr[-3000:])
if P.returncode:
    raise SystemExit("FAILED: the program stopped")

# where is every node of the long surface on the sheet?
L = np.stack([tifffile.imread(O / f"out/long/{q}.tif") for q in "xyz"], -1).astype(float)
W, on = tifffile.imread(O / "out/winding.tif"), None
on = L[..., 2] > 0
Q, h = height(back(L[on]))
from scipy.spatial import cKDTree  # noqa: E402

along, off = np.zeros(len(Q)), np.zeros(len(Q))
for k in range(13):  # winding by winding, so that no place is looked for on the sheet beside it
    m, fine = W[on] == k, np.arange(max(0, ends[k] - 700), min(s[-1], ends[k + 1] + 700), 2.0)
    tree = cKDTree(np.stack([np.interp(fine, s, x), np.interp(fine, s, y)], 1))
    a_, rho = fine[tree.query(Q[m, :2])[1]], np.hypot(Q[m, 0], Q[m, 1])
    for _ in range(4):
        d, j = tree.query(Q[m, :2] / wide(a_, h[m], rho / wide(a_, h[m], rho))[:, None])
        a_ = fine[j]
    along[m], off[m] = a_, d
a = np.full(on.shape, np.nan)
b = a.copy()
a[on], b[on] = along / mm, h / mm
meta = json.loads((O / "out/long/meta.json").read_text())
c = UM / 1000 / meta["scale"][0]
yy, xx = np.mgrid[: on.shape[0], : on.shape[1]] * c
bad = []


def ask(what, value, limit, more=False):
    """one question: is the value below the limit (more: above it)?"""
    good = value >= limit if more else value <= limit
    print(f"  {what}: {value:.2f} ({'at least' if more else 'at most'} {limit:g}){'' if good else '  FAILED'}", flush=True)
    bad.extend([] if good else [what])


print("asked of the long surface")
ask("places off the sheet, voxels, 95 %", np.percentile(off, 95), 2)
have = np.zeros(on.shape, bool)
area = on.sum() * c * c / 100
cells = set()
for A, B, ok in truth.values():
    cells |= set(zip((A[ok] / mm / 0.5).astype(int).tolist(), (B[ok] / mm / 0.5).astype(int).tolist()))
ask("papyrus that is there, share of the sheet", area / (len(cells) * 0.0025), 0.96, True)
# one turn and shift for all, then: how far is every place from its true one? (drift), and distances over 10 mm (what a reader sees)
e = np.stack([xx - a, yy - b], -1)
e -= np.nanmedian(e, (0, 1))
ask("off the true place over the whole length, along, mm, 95 %", np.nanpercentile(np.abs(e[..., 0]), 95), 1.0)
ask("the same up and down, mm, 95 %", np.nanpercentile(np.abs(e[..., 1]), 95), 1.3)
inner = e[..., 1][a > core / mm + 40]
ask("up and down in the narrow core, mm, 95 %", np.percentile(np.abs(inner), 95), 2.0)
k = round(10 / c)
near, seams = [], []
for d in ((0, k), (k, 0)):
    f = e[d[0] :, d[1] :] - e[: on.shape[0] - d[0], : on.shape[1] - d[1]]
    g = np.linalg.norm(f, axis=-1)
    q = W[d[0] :, d[1] :] != W[: on.shape[0] - d[0], : on.shape[1] - d[1]]
    near.append(g[np.isfinite(g)]), seams.append(g[np.isfinite(g) & q])
near, seams = np.concatenate(near), np.concatenate(seams)
ask("two places 10 mm apart: how far their distance is off, mm, median", np.median(near), 0.25)
ask("the same, 95 %", np.percentile(near, 95), 0.6)
ask("the same over a seam, 95 %", np.percentile(seams, 95), 0.8)
# the ink
M = tifffile.imread(O / "out/ink.tif")
px = M.shape[1] // on.shape[1]
count = np.zeros(6)  # with a map, papyrus; ink there and wanted, wanted; ink there and not wanted, ink there
for r0 in range(0, on.shape[0], 40):  # in strips of the height, the whole map would need 20 GB
    y_ = (np.arange(r0 * px, min(on.shape[0], r0 + 40) * px) + 0.5) / px - 0.5
    yf, xf = np.meshgrid(y_.astype(np.float32), ((np.arange(M.shape[1]) + 0.5) / px - 0.5).astype(np.float32), indexing="ij")
    m = M[r0 * px : (r0 + 40) * px]
    w = map_coordinates(on.astype(np.float32), [yf, xf], order=1, mode="nearest") > 0.999
    paper = w | (map_coordinates(on.astype(np.float32), [yf, xf], order=0) > 0.5)
    i0, j0 = np.floor(yf).astype(int).clip(0, on.shape[0] - 2), np.floor(xf).astype(int).clip(0, on.shape[1] - 2)
    same = np.max([np.abs(np.nan_to_num(a[i0 + u, j0 + v], nan=1e9) - np.nan_to_num(a[i0, j0], nan=-1e9)) for u in (0, 1) for v in (0, 1)], 0) < 0.6
    af, bf = (map_coordinates(np.nan_to_num(v).astype(np.float32), [yf, xf], order=1, mode="nearest") for v in (a, b))
    want, got, w = dots(af * mm, bf * mm), m > 128, w & same & (m > 0)
    count += [(m > 0)[paper].sum(), paper.sum(), (want & got & w).sum(), (want & w).sum(), (got & ~want & w).sum(), (got & w).sum()]
ask("papyrus with an ink map, share", count[0] / count[1], 0.95, True)
ask("ink that is where it belongs, share", count[2] / count[3], 0.85, True)
ask("ink that does not belong where it is, share (edges of the dots count)", count[4] / count[5], 0.15)
# places found again
far = []
for n, (A, B, ok) in truth.items():
    r_, c_ = np.nonzero(ok)
    i = rng.choice(len(r_), 300)
    y_, x_ = to_long(O / "out/layout.npz", n, r_[i], c_[i])
    v = np.stack([map_coordinates(np.nan_to_num(q, nan=-1e6), [y_, x_], order=1, cval=-1e6) for q in (a, b)], 1) - np.stack([A[r_[i], c_[i]], B[r_[i], c_[i]]], 1) / mm
    far.append(np.linalg.norm(v[np.abs(v).max(1) < 50], axis=1))
far = np.concatenate(far)
ask(f"to_long finds places again ({len(far)} of {300 * len(truth)}), mm off, 90 %", np.percentile(far, 90), 0.5)
whole = json.loads((O / "out/windings.json").read_text())
table = whole["windings"]
ask("the winding of which least is on the surface, share", min(q["on_the_surface"] for q in table), 0.85, True)
ask("rows that touch the winding beside them, found at the two torn windings, the fewer", min(q["seam_to_the_next"]["beside"] for q in table if q["winding"] in [names[k] for k in BITTEN]), 20, True)
ask("windings asked for that are not missing", sum(q["seam_to_the_next"]["one_missing"] for q in table[:-1]), 0)
# what the sheets beside a place say: how long is a turn? And when papyrus is lost, 30 mm or 45, and nobody has noticed?
from flat_columns import by_turns, too_short  # noqa: E402

L[~on] = np.nan
R = by_turns(L, xx[0], UM)
at = R["mm"] + np.nanmedian(a - xx)  # mm along the sheet
keep = (at > 10) & (at < np.nanmax(a) - 60)
true = np.interp(np.interp(at * mm, s, t) + 1, t, s) / mm - at
ask("the length of a turn, mm off, 95 %", np.percentile(np.abs(R["turn"] - true)[keep], 95), 1.0)
ask("places in order with the sheets beside them, share", whole["in_order"], 0.95, True)
ask("turns said to be too short that are not, mm", (whole["turns_too_short"] or {"up_to_mm": 0})["up_to_mm"], 0)
for lost, least in ((30, 24), (45, 38)):
    j, n = round(400 / c), round(lost / c)
    R = too_short(by_turns(np.delete(L, slice(j, j + n), 1), xx[0][: on.shape[1] - n], UM)) or (0, 0, 0)
    ask(f"{lost} mm of papyrus taken out 400 mm from the outer end: the turns are said to be too short by, mm", R[2], least, True)
    ask("up to where, mm off", abs(R[1] - 400), 40)


def laid(folder, stored):
    """how many mm along and up from their true place do the windings lie on another long surface? stored: name of a winding -> where its truth stands"""
    c = UM / 1000 / json.loads((O / folder / "long/meta.json").read_text())["scale"][0]
    out = {}
    for n, q in stored.items():
        A, B, ok = truth[q]
        r_, c_ = np.nonzero(ok)
        i = rng.choice(len(r_), 1500)
        y_, x_ = to_long(O / folder / "layout.npz", n, r_[i], c_[i])
        out[n] = np.stack([x_ * c - A[r_[i], c_[i]] / mm, y_ * c - B[r_[i], c_[i]] / mm], 1)
    return out


# once more: w007 is left out, and between w010 and w009 half a millimetre of papyrus is cut away on purpose
for n, side in (("w010", 1), ("w009", -1)):
    A, B, ok = truth[n]
    edge = ends[4] - side * 27  # voxels along the sheet
    (O / "cut" / n).mkdir(parents=True, exist_ok=True)
    (O / f"cut/{n}/meta.json").write_text((O / n / "meta.json").read_text())
    for c in "xyz":
        tifffile.imwrite(O / f"cut/{n}/{c}.tif", np.where(side * (A - edge) < 0, tifffile.imread(O / n / f"{c}.tif"), -1).astype(np.float32))
less = [str(O / ("cut" if n in ("w010", "w009") else ".") / n) for n in names[::-1] if n != "w007"]
P = subprocess.run(
    [sys.executable, "-W", "ignore", str(ROOT / "join_windings.py"), str(O / "less"), *less, "--um", str(UM)], capture_output=True, encoding="utf8", env={**__import__("os").environ, "PYTHONUTF8": "1"}
)
said = [q.strip() for q in P.stdout.splitlines() if "no winding is missing" in q or "DO NOT MEET" in q]
print("w007 left out, half a millimetre of papyrus cut away between w010 and w009:", *(said or [P.stdout[-1500:], P.stderr[-1500:]]), sep="\n  ")
bad += ["the missing winding"] if [q.split(":")[0] for q in said if "NOT MEET" in q] != ["w008 to w006"] or not any("MISSING" in q for q in said) else []
bad += ["a real gap taken for a missing winding"] if not any(q.startswith("w010 to w009") and "joined" in q for q in said) else []
far = laid("less", {n: n for n in names if n != "w007"})
before, beyond = (np.nanmedian(np.concatenate([far[n] for n in names if (n > "w007") == side and n != "w007"]), 0) for side in (True, False))
ask("the windings beyond the missing one: off their true place along, mm", abs(beyond[0] - before[0]), 3)
# a third time: one side of the scroll has broken away
pushed = []
for k in range(4):
    A, B, ok = truth[names[k]]
    a0 = ends[k] + 0.62 * (ends[k + 1] - ends[k])
    there = ok & ~((A > a0) & (A < a0 + 30 * mm))
    inside = np.flatnonzero(~there.any(0) & ((A > a0) & (A < a0 + 30 * mm)).any(0))  # columns of the grid that lie in the hole at every height
    gone = inside[: min(len(inside) - 1, round(rng.uniform(8, 20) * mm / STEP))]
    pushed.append(len(gone) * STEP / mm)
    (O / "side" / names[k]).mkdir(parents=True, exist_ok=True)
    (O / f"side/{names[k]}/meta.json").write_text((O / names[k] / "meta.json").read_text())
    for c in "xyz":
        tifffile.imwrite(O / f"side/{names[k]}/{c}.tif", np.delete(np.where(there, tifffile.imread(O / names[k] / f"{c}.tif"), -1), gone, 1).astype(np.float32))
    truth["half " + names[k]] = [np.delete(v, gone, 1) for v in (A, B, there)]
i, j = np.mgrid[:40, :40]
(O / "side/w014").mkdir(exist_ok=True)
(O / "side/w014/meta.json").write_text((O / names[0] / "meta.json").read_text())
for c, v in zip("xyz", np.moveaxis(place(30 * mm + j * STEP, 60 * mm + i * STEP, -3 * mm), -1, 0)):
    tifffile.imwrite(O / f"side/w014/{c}.tif", v.astype(np.float32))
P = subprocess.run(
    [sys.executable, "-W", "ignore", str(ROOT / "join_windings.py"), str(O / "halves"), *[str(O / ("side" if n in names[:4] else ".") / n) for n in names[::-1]], str(O / "side/w014"), "--um", str(UM)],
    capture_output=True, encoding="utf8", env={**__import__("os").environ, "PYTHONUTF8": "1"},
)  # fmt: skip
print(
    "30 mm cut out of the outer four windings, their halves stored",
    ", ".join(f"{v:.0f}" for v in pushed),
    "mm too close together:",
    *([q for q in P.stdout.splitlines() if "fall into" in q] or [P.stdout[-1500:], P.stderr[-1500:]]),
    sep="\n  ",
)
far = laid("halves", {n: ("half " if n in names[:4] else "") + n for n in names})
halves = np.concatenate([far[n] for n in names[:4]]) - np.nanmedian(np.concatenate([far[n] for n in names[5:]]), 0)
ask("the halves that hang by nothing but the sheets beside them: off their true place along, mm, 95 %", np.nanpercentile(np.abs(halves[:, 0]), 95), 3)
ask("up and down, mm, 95 %", np.nanpercentile(np.abs(halves[:, 1]), 95), 3)
ends_ = [
    to_long(O / "halves/layout.npz", n, *q)[1] * UM / 1000 / json.loads((O / "halves/long/meta.json").read_text())["scale"][0]
    for n, q in (("w014", (i.ravel(), j.ravel())), (names[0], np.nonzero(truth["half " + names[0]][2])))
]
ask("the scrap outside: how far inside the outermost winding it lies, mm", max(np.nanmax(ends_[0]) - np.nanmin(ends_[1]), 0), 10)
print(f"{O}: {sum(f.stat().st_size for f in O.rglob('*') if f.is_file()) / 1e6:.0f} MB, may be deleted")
print("ALL GOOD" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(bool(bad))
