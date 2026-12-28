"""Where are the columns of a scroll whose writing nobody can read yet?

    python column_find.py find STRIP.npz OUT.json           the gaps between the columns along an unrolled strip, how sure each one is, and whether there is a rhythm at all
    python column_find.py rehearse STRIP.npz [--shares 1 .3 .1]       the same on a scroll whose columns can be seen (the public unrolling of PHercParis4), with more and more false marks and less and less real ink

STRIP.npz, one cell a millimetre, reading direction to the right: `ink` (rows x mm: share of the cell that an ink map calls ink), `on` (share of the cell that is papyrus); optional `turn` (winding of every mm).
How it works. Columns of a book stand at nearly the same distance from each other (PHercParis4: 76 mm, PHerc0172: 68 mm). On a faint scroll a single gap cannot be seen among the false marks, but all gaps of a scroll
share one rhythm. So: (1) in every belt of 5 mm of height, how much emptier is a window of 12 mm than 26 mm on both sides of it? Each belt counts by how sure its answer is (few marks: little; clumps of marks: never more than a
fixed amount, so that one damaged spot decides nothing). (2) The best row of gaps along the whole strip is sought, whose distances may vary by some 2.5 mm; one distance fits the whole book, and it is found as well.
(3) The same sum over all other rows says how sure every single gap is. (4) Is there a rhythm at all? The evidence is the natural logarithm of how many times likelier the marks are with a row of
nearly evenly spaced gaps than with no gap anywhere. The strip is cut into pieces of 40 to 100 mm that are laid together by lot: gaps, clumps and damage stay as they are, a rhythm that holds through the scroll does not; what the search
still finds then is chance. There is a rhythm if none of these strips reaches the evidence, probably one if at most one
in twenty does (20 of them are asked, 200 if it is not clear at once). So of twenty strips without any columns one is taken for a strip that probably has some.
Columns are sought 36 to 130 mm apart, middle of a gap to the middle of the next.
The strip has to be true to size: lengths measured on the surface from node to node, not counted in columns of the mesh's grid.
How surely gaps are found again when the ink is made fainter on purpose is what `rehearse` tells. Where the evidence is no better than chance finds, the numbers mean nothing, and the program says so.
Nothing here reads, and nothing has learned anything: it needs the amount of ink only, not letters. The damaged side of a scroll comes back once in every winding and makes false gaps; its rhythm is another one and changes with every
winding, the columns' does not."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, uniform_filter1d

BELT, GAP, SIDE = 5, 12, 26  # mm: height of a belt, width of the empty window, papyrus on each side of it
LOOSE, NEXT, JUMP = 2.5, (20, 140), 0.02  # mm: usual spread of a distance; the shortest and the longest one; share of distances that follow no rhythm
CLUMP = 0.45  # false marks come in clumps: no belt is surer of its answer than this
BLOB = 1.5  # mm2: a mark of an ink map
PERIODS = (*range(36, 50, 4), *range(50, 96, 2), *range(98, 131, 4))  # mm: distances that are tried
CHANCE, FAR = 0.05, 10.0  # share of strips laid together by lot that may reach the evidence; so far above the best of the first 20 of them no more are asked
LEANS = tuple(round(k * 0.02, 2) for k in range(-6, 4))  # mm to the right for every mm downwards: how far the columns may lean (Greek columns often move to the left from line to line)
GAINS = (0.15, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5)  # how far a gap may stand out


def belts(ink, on):
    n = ink.shape[0] // BELT
    cut = lambda a: a[: n * BELT].reshape(n, BELT, -1).sum(1).astype(np.float64)
    return cut(ink), cut(on)


def leaning(a, lean):
    """every belt moved along a line that leans by `lean`, so that columns which lean like that stand upright; the middle of the height stays where it is"""
    x, mid = np.arange(a.shape[1]), (len(a) - 1) / 2
    return np.stack([np.interp(x + lean * (k - mid) * BELT, x, a[k], left=0, right=0) for k in range(len(a))]) if lean else a


def empty(e, o, rows=None):
    """for every mm: how surely the window round it is emptier than its sides, in units of chance"""
    W, wide = e.shape[1], GAP + 2 * SIDE
    top, var = np.zeros(W), np.zeros(W)
    for k in range(len(e)) if rows is None else rows:
        ge, go = (uniform_filter1d(a[k], GAP, mode="constant") * GAP for a in (e, o))
        ae, ao = (uniform_filter1d(a[k], wide, mode="constant") * wide - g for a, g in ((e, ge), (o, go)))
        r = ae / np.maximum(ao, 1)
        m = r * go  # ink to be expected in the window, mm2
        ok = (go > 0.4 * GAP * BELT) & (ao > 0.4 * 2 * SIDE * BELT) & (m > 0)
        d = np.clip(1 - ge / np.maximum(m, 1e-6), -1.5, 1)
        w = np.where(ok, 1 / (BLOB / np.maximum(m, 1e-6) + CLUMP**2), 0)
        top += w * d
        var += w
    s = np.where(var > 0, top / np.sqrt(np.maximum(var, 1e-9)), 0)
    at = var > 0
    s[at] -= s[at].mean()
    return s / max(s[at].std(), 1e-9) if at.any() else s


def steps(p, jump=JUMP):
    """how likely the next gap is at every distance NEXT[0], NEXT[0] + 1 ...: near p, or, seldom, anywhere (a winding that goes over to the next sheet moves the rhythm)"""
    d = np.arange(NEXT[0], NEXT[1] + 1)
    g = np.exp(-((d - p) ** 2) / 2 / LOOSE**2)
    return (1 - jump) * g / g.sum() + jump / len(d)


@njit(cache=True, nogil=True)
def evidence(u, p, gain, g, lo):
    """all rows of gaps with these steps at once: log of the chance of the marks if there is such a row, against no gap anywhere. gain: how far a true gap stands out, in units of chance.
    Also the forward sums and their scale (plain products, scaled when they leave the range)"""
    W, n = len(u), len(g)
    F, scale, now, Z = np.zeros(W), np.zeros(W), 0.0, 0.0
    for x in range(W):
        t = 1 / p * np.exp(-now) if x < p else 0.0
        for i in range(min(n, x - lo + 1)):
            t += F[x - lo - i] * g[i]
        F[x] = t * np.exp(min(gain * u[x] - gain**2 / 2, 50.0))
        if x % 20 == 0:
            a = max(0, x - lo - n)
            k = F[a : x + 1].max()
            if k > 0 and (k > 1e60 or k < 1e-60):
                for j in range(a, x + 1):
                    F[j] /= k
                now += np.log(k)
    for x in range(max(0, W - lo - n), W):
        for i in range(max(0, W - x - lo), n):
            Z += F[x] * g[i]
    return np.log(Z) + now


@njit(cache=True, nogil=True)
def sums(u, p, gain, g, lo):
    """the chance that a gap lies at every mm, over all rows of gaps (forward and backward sums, in logarithms)"""
    W, n = len(u), len(g)
    G, b = np.log(g), gain * u - gain**2 / 2
    F, B, v = np.full(W, -1e300), np.full(W, -1e300), np.empty(n + 1)
    rest = np.zeros(n + lo + 1)  # chance that the next gap is farther than this
    for k in range(n + lo + 1):
        for i in range(max(0, k - lo + 1), n):
            rest[k] += g[i]
    Z = -1e300
    for back in (False, True):
        for x in range(W - 1, -1, -1) if back else range(W):
            m, c = -1e300, 0
            for i in range(n):
                j = x + lo + i if back else x - lo - i
                if 0 <= j < W:
                    v[c] = G[i] + (b[j] + B[j] if back else F[j])
                    m, c = max(m, v[c]), c + 1
            end = W - 1 - x
            if back and end < len(rest) and rest[end] > 0:
                v[c] = np.log(rest[end])
                m, c = max(m, v[c]), c + 1
            if not back and x < p:
                v[c] = -np.log(p)
                m, c = max(m, v[c]), c + 1
            t = 0.0
            for i in range(c):
                t += np.exp(v[i] - m)
            r = m + np.log(t) if c else -1e300
            if back:
                B[x] = r
            else:
                F[x] = b[x] + r
    q = F + B
    m = q[:p].max()
    Z = m + np.log(np.exp(q[:p] - m).sum())
    # every row has exactly one first gap within the first distance, or, seldom, none there: normalised over the first distance is good to the share of jumps
    return np.exp(np.minimum(q - Z, 0.0))


@njit(cache=True, nogil=True)
def row(u, p, gain, g, lo):
    """the best single row of gaps"""
    W, n = len(u), len(g)
    G, b = np.log(g / g.max()), gain * u - gain**2 / 2
    V, back = b.copy(), np.full(W, -1)
    for x in range(W):
        best, at = (0.0, -1) if x < p else (-1e300, -1)
        for i in range(min(n, x - lo + 1)):
            v = V[x - lo - i] + G[i]
            if v > best:
                best, at = v, x - lo - i
        V[x], back[x] = b[x] + best, at
    x = W - p + int(V[W - p :].argmax())
    P = [x]
    while back[x] >= 0:
        x = back[x]
        P.append(x)
    return np.array(P[::-1])


def rhythm(u, periods, gains=GAINS):
    """the distance and the strength of a gap that explain the marks best"""
    best = (-1e300, 0, 0.0)
    for p in periods:
        for g in gains:
            z = evidence(u, p, g, steps(p), NEXT[0])
            if z > best[0]:
                best = (z, p, g)
    return best


def without_damage(u, turn, gap):
    """what is empty at the same side of the scroll in the windings before and after is damage and not a gap; windings that have a gap there themselves (chance `gap` of a gap within 9 mm) have no say"""
    t = np.maximum.accumulate(turn * np.sign(turn[-1] - turn[0]))
    t = t + np.arange(len(t)) * 1e-9
    x, top, var = np.arange(len(u)), np.zeros(len(u)), np.zeros(len(u))
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        at = np.interp(t + k, t, x, left=np.nan, right=np.nan)
        ok = np.isfinite(at)
        w = np.where(ok, (1 - np.interp(np.nan_to_num(at), x, gap)) * np.exp(-abs(k) / 3), 0)
        top += w * np.interp(np.nan_to_num(at), x, u)
        var += w
    v = u - top / (var + 0.5)
    return v / v.std()


def find(e, o, periods=PERIODS, rows=None, turn=None, again=3):
    u = empty(e, o, rows)
    z, p, g = rhythm(u, periods)
    if turn is not None:
        first = u
        for _ in range(again):
            q = sums(u, p, g, steps(p), NEXT[0])
            u = without_damage(first, turn, np.clip(uniform_filter1d(q, 19) * 19, 0, 1))
            z, p, g = rhythm(u, periods)
    x = row(u, p, g, steps(p), NEXT[0])
    q = sums(u, p, g, steps(p), NEXT[0])
    return dict(u=u, p=p, gain=g, evidence=z, gaps=x, sure=np.array([min(q[max(0, i - 6) : i + 7].sum(), 1.0) for i in x]))


def at_once(do, things):
    """on all cores: the loops above let go of Python while they run"""
    with ThreadPoolExecutor() as pool:
        return list(pool.map(do, things))


def laid_by_lot(W, rng):
    """the strip cut into pieces of 40 to 100 mm and laid together by lot: the order of its millimetres"""
    cut = np.cumsum(rng.integers(40, 101, W // 40 + 1))
    P = np.split(np.arange(W), cut[cut < W])
    return np.concatenate([P[i] for i in rng.permutation(len(P))])


def by_chance(U, times, rng, periods=PERIODS):
    """the evidence for a rhythm that the search finds in the same strip laid together by lot: gaps, clumps and damage stay as they are, a rhythm that holds through the scroll does not.
    U: one row for every lean that was tried; the same lot for all of them, the best one counts, as in the search"""
    U = np.atleast_2d(U)
    lots = [laid_by_lot(U.shape[1], rng) for _ in range(times)]
    return np.array(at_once(lambda at: max(rhythm(u[at], periods)[0] for u in U), lots))


def upright(e, o, periods=PERIODS, turn=None, leans=LEANS):
    """the search for every lean. Many of them do nearly as well, so the lean is their mean, weighed by how likely each one makes the marks; the search once more at that lean, and what all of them saw (for by_chance)"""
    R = at_once(lambda s: find(leaning(e, s), leaning(o, s), periods, turn=turn), leans)
    z = np.array([r["evidence"] for r in R])
    w = np.exp(z - z.max())
    s = round(float((w * np.array(leans)).sum() / w.sum()), 3)
    r = find(leaning(e, s), leaning(o, s), periods, turn=turn) if len(leans) > 1 else R[0]
    return r, s, np.stack([q["u"] for q in [*R, r]])


def look(ink, on, turn=None, times=200, leans=LEANS):
    """all that `find` writes down: the gaps at the middle of the height, how sure each one is, how far the columns lean, the evidence and what chance finds"""
    e, o = belts(ink, on)
    r, lean, U = upright(e, o, turn=turn, leans=leans)
    rng = np.random.default_rng(0)
    c = by_chance(U, min(times, 20), rng)
    if r["evidence"] < c.max() + FAR and times > 20:
        c = np.r_[c, by_chance(U, times - 20, rng)]
    e, o, n = leaning(e, lean), leaning(o, lean), len(e)
    halves = lambda e, o, turn: near(*[find(e, o, [r["p"]], range(*q), turn)["gaps"] for q in ((0, n // 2), (n // 2, n))], 6)
    lots = [laid_by_lot(e.shape[1], rng) for _ in range(20)]
    return dict(
        rhythm=bool((c >= r["evidence"]).mean() <= CHANCE and r["evidence"] > 0),
        every_mm=int(r["p"]),
        lean=lean,
        gaps_mm=[int(x) for x in r["gaps"]],
        sure=[round(float(q), 2) for q in r["sure"]],
        evidence=round(float(r["evidence"]), 2),
        by_chance=[round(float(x), 2) for x in c],
        reached_by_chance=round(float((c >= r["evidence"]).mean()), 3),
        halves_agree=round(halves(e, o, turn), 2),
        halves_agree_by_chance=round(float(np.mean([halves(e[:, q], o[:, q], None) for q in lots])), 2),
    )


def verdict(g):
    c, p = g["by_chance"], g["reached_by_chance"]
    lots = f"reached by {p:.1%} of {len(c)} strips laid together by lot" if p else f"the best of {len(c)} strips laid together by lot reaches {max(c):+.0f}"
    return f"evidence {g['evidence']:+.0f}, {lots}: " + (
        "NO RHYTHM THAT CAN BE TOLD FROM CHANCE, the borders are not known" if not g["rhythm"] else "there is a rhythm" if not p else f"probably a rhythm, but one strip in {round(1 / p)} without columns looks like this"
    )


def near(a, b, mm):
    return float(np.mean([np.abs(b - q).min() <= mm for q in a])) if len(a) and len(b) else 0.0


def run(a):
    z = np.load(a.strip)
    g = look(z["ink"], z["on"], z["turn"] if "turn" in z.files else None, a.times)
    sure = np.array(g["sure"])
    print(f"{z['on'].shape[1]} mm of papyrus, {len(sure)} gaps, one column every {g['every_mm']} mm, leaning by {g['lean']:+.2f} mm for every mm downwards; {verdict(g)}")
    print(
        f"upper and lower half of the height by themselves put a gap at the same place (6 mm) in {g['halves_agree']:.0%}, in strips laid together by lot in {g['halves_agree_by_chance']:.0%}"
        + (f"; surer than .9: {np.mean(sure > 0.9):.0%} of the gaps" if g["rhythm"] else "")
    )
    Path(a.out).write_text(json.dumps(g, indent=1), encoding="utf8")


def rehearse(a):
    z = np.load(a.strip)  # written by flat_columns.py, its millimetres measured on the surface
    ink, on, turn = z["ink"], z["on"], None if a.plain else z["turn"]
    truth, lean, _ = upright(*belts(ink, on), turn=turn)
    g = truth["gaps"]
    H, W = ink.shape
    gap = np.zeros((H, W), bool)
    for y in range(H):
        for x in g + round(lean * (y - H / 2)):
            gap[y, max(0, x - 5) : max(0, x + 6)] = True
    t, b = ink[~gap].sum() / on[~gap].sum(), ink[gap].sum() / on[gap].sum()
    n = H // BELT
    h = [find(*(leaning(q, lean) for q in belts(ink, on)), [truth["p"]], range(*q), turn)["gaps"] for q in ((0, n // 2), (n // 2, n))]
    known = np.array([x for x in g if all(np.abs(q - x).min() <= 6 for q in h)])  # only gaps that the upper and the lower half of the height find by themselves count as known
    print(
        f"{a.strip}: {W} mm, {len(g)} gaps, one column every {truth['p']} mm, leaning by {lean:+.2f}, a gap stands out by {truth['gain']}; ink on {t:.3f} of the written papyrus, {b:.3f} in the gaps; upper and lower half by themselves agree in {near(*h, 6):.0%}; {len(known)} gaps are confirmed by both and count as known",
        flush=True,
    )
    print("share of real marks | marks in the columns to marks in the gaps | distance | evidence; by chance: mean, highest | gaps found within 6 mm, by seeds | of those surer than .9: how many, right", flush=True)
    for q in a.shares:
        P, A, S, N, C, far, sure, right = [], [], [], [], [], [], [], []
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            keep = np.kron(rng.random((H // 2 + 1, W // 2 + 1)) < q, np.ones((2, 2)))[:H, :W]  # real marks thinned mark by mark
            patchy = np.exp(sum(0.5 * (lambda f: f / f.std())(gaussian_filter(rng.standard_normal((H, W)), s)) for s in (4, 20)))
            patchy /= (patchy * on).sum() / on.sum()
            lots = rng.poisson(patchy * on * ink.sum() * (1 - q) / on.sum() / BLOB)  # false marks of the same size, as many as real ones were taken
            fake = ink * keep + gaussian_filter(lots * BLOB, 0.6)
            r, s, U = upright(*belts(fake, on), turn=turn, leans=a.leans)
            P.append(int(r["p"])), A.append(s), S.append(r["evidence"]), N.append(near(known, r["gaps"], 6)), C.extend(by_chance(U, a.times, rng))
            far.append(fake[~gap].sum() / on[~gap].sum() / (fake[gap].sum() / on[gap].sum()))
            s = r["sure"] > 0.9
            sure.append(s.mean()), right.append(near(r["gaps"][s & (np.abs(r["gaps"][:, None] - known).min(1) < 40)], known, 6) if s.any() else np.nan)
        print(
            f"{q:5.2f} | {np.mean(far):.2f} | {P} mm, leaning {A} | "
            + " ".join(f"{x:+.0f}" for x in S)
            + f"; {np.mean(C):+.0f}, {np.max(C):+.0f} | "
            + " ".join(f"{x:.0%}" for x in N)
            + f" | {np.mean(sure):.0%}, {np.nanmean(right):.0%}",
            flush=True,
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="do", required=True)
    p = s.add_parser("find")
    p.add_argument("strip")
    p.add_argument("out")
    p.add_argument("--times", type=int, default=200, help="how many strips laid together by lot are asked, at most")
    p = s.add_parser("rehearse")
    p.add_argument("strip", help="strip.npz of a scroll whose columns can be seen")
    p.add_argument("--shares", type=float, nargs="+", default=[1, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--times", type=int, default=10)
    p.add_argument("--plain", action="store_true", help="without the comparison with the windings before and after")
    p.add_argument("--leans", type=float, nargs="+", default=list(LEANS), help="how far the columns may lean; 0: upright only")
    a = ap.parse_args()
    (run if a.do == "find" else rehearse)(a)
