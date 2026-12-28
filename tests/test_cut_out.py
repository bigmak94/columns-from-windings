"""Papyrus cut out of real windings from top to bottom, and the halves stored too close together or too far apart: does join_windings.py find out from the sheets beside them where they belong?

    python tests/test_cut_out.py OUT WINDING [WINDING ...] --um 9.362 [--outer 8] [--wide 30] [--push -25 -5] [--place 0.42] [--seed 1]

WINDING  some 40 neighbouring windings of one scroll whose papyrus hangs together all the way round, in the order of the scroll (for PHerc. 846A in ArcheyChen's unrolling: w023 to w065). Shape only, no ink
OUT      a new folder: sound/ the windings joined as they are, cut/ the damaged ones, held/ and laid/ these joined, with the sheets beside them and with --as-laid

From each of the --outer outermost windings a strip --wide mm wide is taken out over the whole height, at --place of its length, so that nothing joins the two halves any more, and the second half is stored --push mm (by lot between the two numbers) too close to the
first one (below 0) or too far from it. That is what an unrolling does with a scroll of which one side has broken away: what it leaves free for lost papyrus is a guess. The true places are those of the same nodes on the surface joined from the sound windings.
Asked: how far from there do the loose halves lie, measured from the sound windings further in; and how much too wide or too narrow is every single gap? Three joinings, some minutes each"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from join_windings import to_long  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", type=Path)
ap.add_argument("windings", nargs="+", type=Path)
ap.add_argument("--um", type=float, required=True)
ap.add_argument("--outer", type=int, default=8)
ap.add_argument("--wide", type=float, default=30)
ap.add_argument("--push", type=float, nargs=2, default=(-25, -5))
ap.add_argument("--place", type=float, default=0.42)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
given = {p.resolve().name: p for p in a.windings}


def join(name, folders, *more):
    P = subprocess.run(
        [sys.executable, "-W", "ignore", str(ROOT / "join_windings.py"), str(a.out / name), *map(str, folders), "--um", str(a.um), *more],
        capture_output=True,
        encoding="utf8",
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    if P.returncode:
        sys.exit(P.stdout[-2000:] + P.stderr[-3000:])
    print(f"{name}:", *[q for q in P.stdout.splitlines() if "fall into" in q or q.startswith("long surface")], sep="\n  ", flush=True)


def grid(folder):
    return np.stack([tifffile.imread(folder / f"{c}.tif") for c in "xyz"], -1).astype(np.float32)


if not (a.out / "sound/windings.json").exists():  # else from an earlier trial with the same windings
    join("sound", given.values())
order = [w["winding"] for w in json.loads((a.out / "sound/windings.json").read_text(encoding="utf8"))["windings"]]  # from the outside to the inside
order = [n for n in order if n in given]
holes, now = {}, dict(given)
for n in order[: a.outer]:
    X = grid(given[n])
    there = (X[..., 0] > 0) & np.isfinite(X[..., 0])
    X[~there] = np.nan
    step = float(np.nanmedian(np.linalg.norm(np.diff(X, axis=1), axis=-1))) * a.um / 1000  # mm a column
    first, wide = int(X.shape[1] * a.place), round(a.wide / step)
    push = round(rng.uniform(*a.push) / step)
    X[:, first : first + wide] = np.nan
    free = max(wide + push, 0)  # empty columns that are left between the halves
    Y = np.concatenate([X[:, :first], np.full((len(X), free, 3), np.nan, np.float32), X[:, first + wide :]], 1)
    d = a.out / "cut" / n
    d.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(d / f"{c}.tif", np.where(np.isfinite(Y[..., 0]), Y[..., i], -1))
    (d / "meta.json").write_text((given[n] / "meta.json").read_text())
    holes[n], now[n] = (first, wide, free - wide, step), d
join("held", now.values())
join("laid", now.values(), "--as-laid")


def places(folder, n, r, c):
    k = a.um / 1000 / json.loads((a.out / folder / "long/meta.json").read_text())["scale"][0]
    y, x = to_long(a.out / folder / "layout.npz", n, r, c)
    return np.stack([x, y], 1) * k


off, gap = {f: {} for f in ("held", "laid")}, {f: {} for f in ("held", "laid")}
for n in order[: a.outer + 8]:
    X = grid(given[n])
    r, c = np.nonzero((X[..., 0] > 0) & np.isfinite(X[..., 0]))
    first, wide, moved, step = holes.get(n, (X.shape[1], 0, 0, 1))
    ok = (c < first) | (c >= first + wide)
    r, c = r[ok], c[ok]
    i = rng.choice(len(r), 3000)
    true = places("sound", n, r[i], c[i])
    ends = []  # the last node before the hole and the first one after it, row by row
    if n in holes:
        near = 12
        for q in np.unique(r)[:: max(1, len(np.unique(r)) // 80)]:
            m = c[r == q]
            m = m[(m >= first - near) & (m < first + wide + near)]
            if (m < first).any() and (m >= first).any():
                ends.append((q, m[m < first].max(), m[m >= first].min()))
        ends = np.array(ends).reshape(-1, 3)
        open_ = places("sound", n, ends[:, 0], ends[:, 2]) - places("sound", n, ends[:, 0], ends[:, 1])
    for f in off:
        e = places(f, n, r[i], c[i] + np.where(c[i] >= first, moved, 0)) - true
        off[f][n] = [e[c[i] < first], e[c[i] >= first]] if n in holes else [e]
        if n in holes and len(ends):
            gap[f][n] = np.median(places(f, n, ends[:, 0], ends[:, 2] + moved) - places(f, n, ends[:, 0], ends[:, 1]) - open_, 0) * [np.sign(np.median(open_[:, 0])), 1]  # a grid may run against the writing

print(
    f"\nout of the outer {a.outer} windings {a.wide:g} mm were cut from top to bottom; mm by which their two halves (first / second) lie beside their true place along the scroll, and by which each gap is too wide (+) or too narrow (-)"
)
print(f"  {'':10s}{'stored':>8s}   {'with the sheets beside them':^44s}   {'as laid by the unrolling':^44s}")
worst = {}
for f in off:
    rest = np.median(np.concatenate([np.concatenate(off[f][n]) for n in order[a.outer : a.outer + 8]]), 0)
    off[f] = {n: [np.median(e - rest, 0) for e in off[f][n]] for n in order[: a.outer]}
    worst[f] = max(np.abs(e[0]) for v in off[f].values() for e in v)
for n in order[: a.outer]:
    say = [
        f"{off[f][n][0][0]:7.1f} /{off[f][n][1][0]:7.1f}   gap {gap[f][n][0]:+6.1f}, up {gap[f][n][1]:+5.1f}" if n in gap[f] else f"{off[f][n][0][0]:7.1f} /{off[f][n][1][0]:7.1f}   gap     ?          "
        for f in ("held", "laid")
    ]
    print(f"  {n:10s}{holes[n][2] * holes[n][3]:+8.1f}   {say[0]:44s}   {say[1]:44s}")
g = {f: np.abs([v[0] for v in gap[f].values()]) for f in gap}
print(
    f"farthest from its true place along the scroll: {worst['held']:.1f} mm with the sheets beside them, {worst['laid']:.1f} mm as laid; gaps off by {np.median(g['held']):.1f} mm in the middle and {g['held'].max():.1f} at most, as laid {np.median(g['laid']):.1f} and {g['laid'].max():.1f}"
)
print("ALL GOOD" if worst["held"] < 15 and np.median(g["held"]) < 3 else "FAILED")
