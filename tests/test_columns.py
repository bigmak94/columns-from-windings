"""Test of flat_columns.py on a made-up scroll whose truth is known

    python tests/test_columns.py [FOLDER]       FOLDER: any empty folder (without it a temporary one)

A sheet is rolled up as a spiral. Its columns lean to the left, 70 mm from one to the next (sometimes a little more or less). The grid that is handed over is bent and stretched by up to a sixth, has torn places and pieces that hang by
nothing. On the sheet stand dots every 5 mm: in a right picture of a column their distances are right again. Right of the first dot of every line stands a smaller one.
Asked: are the gaps found, do the new meshes lie on the spiral, are the pictures true to size and not mirrored? Does the program say so when a map has no rhythm, no ink, or belongs to another surface?
"""

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy.ndimage import center_of_mass, gaussian_filter, label

ROOT, O = Path(__file__).resolve().parents[1], Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="columns_"))
UM, STEP, WALL, LEAN = 9.6, 20, 40.0, -0.07  # um a voxel, voxels a node, voxels from winding to winding, lean of the columns
rng = np.random.default_rng(1)
R, C, mm = 420, 5200, UM / 1000

# the sheet: s (mm along it) -> the spiral r = r0 - WALL * turn; read from the outside to the inside
turn = np.linspace(0, 40, 400001)
r = 1900 - WALL * turn
s = np.r_[0, np.cumsum(np.hypot(np.diff(r), 0.5 * (r[1:] + r[:-1]) * np.diff(turn) * 2 * np.pi))] * mm
where = lambda q: (np.interp(q, s, r), -np.interp(q, s, turn) * 2 * np.pi)
yy, xx = np.mgrid[:R, :C].astype(float)
bend = [gaussian_filter(rng.standard_normal((R, C)), (110, 110)) for _ in range(2)]
bend = [b / np.abs(b).max() * 4.0 for b in bend]  # mm by which the grid is off
S = xx * STEP * mm + bend[0] + 6 * np.sin(xx / 260)
H = yy * STEP * mm + bend[1]
rad, phi = where(S)
X = np.stack([4000 + rad * np.cos(phi), 4000 + rad * np.sin(phi), 9000 - H / mm], -1)  # top of the page at high z
holes = gaussian_filter(rng.standard_normal((R, C)), 9)
ok = (holes < np.quantile(holes, 0.93)) & (np.abs(yy - R / 2 + 30 * np.sin(xx / 60)) < R / 2 - 25)
ok[:, 2000:2004] = False  # a tear from top to bottom
X[~ok] = -1

# the writing: dots of .9 mm every 5 mm between the gaps, and a small mark right of the first dot of every line so that a mirror image would be seen
high = H.max()
first, gaps = 23.0, [23.0]
while gaps[-1] < S.max() - 80:
    gaps.append(gaps[-1] + 70 + rng.normal(0, 1.5))
gaps = np.array(gaps)
fine = 4  # px of the ink map a node
yf, xf = np.mgrid[: R * fine, : C * fine] / fine - 0.375
from scipy.ndimage import map_coordinates

sf, hf = (map_coordinates(q, [yf, xf], order=1, mode="nearest") for q in (S, H))
line = np.round(hf / 5) * 5  # every line of dots begins where the leaning border of its column is
u = sf - LEAN * (line - R * STEP * mm / 2)
k = np.clip(np.searchsorted(gaps, u) - 1, 0, len(gaps) - 2)
v, wide = u - gaps[k] - 7, np.diff(gaps)[k] - 14
nth = np.round(v / 5)
dot = (np.hypot(v - nth * 5, hf - line) < 0.45) & (nth >= 0) & (nth * 5 <= wide) & (u > gaps[0]) & (u < gaps[-1])
paper = map_coordinates(ok.astype(np.float32), [yf, xf], order=0) > 0.5
dot |= (np.hypot(v - 1.3, hf - line) < 0.27) & (u > gaps[0]) & (u < gaps[-1])  # right of the first dot of every line a smaller one
ink = np.where(paper, np.where(dot, 230, 12), 0).astype(np.uint8)
(O / "scroll.tifxyz").mkdir(parents=True, exist_ok=True)
for i, q in enumerate("xyz"):
    tifffile.imwrite(O / f"scroll.tifxyz/{q}.tif", X[..., i].astype(np.float32))
(O / "scroll.tifxyz/meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid="made_up", scale=[1 / STEP] * 2, volume_uuid="made up", scale_factor=1.0)))
tifffile.imwrite(O / "ink.tif", ink)
P = subprocess.run(
    [
        sys.executable,
        "-W",
        "ignore",
        str(ROOT / "flat_columns.py"),
        str(O / "scroll.tifxyz"),
        str(O / "ink.tif"),
        str(O / "out"),
        "--um",
        str(UM),
        "--scroll",
        "made up",
        "--times",
        "5",
        "--columns",
        "2,5,8,11",
        *sys.argv[2:],
    ],
    capture_output=True,
    encoding="utf8",
)
print(P.stdout[-6000:], P.stderr[-3000:])
if P.returncode:
    raise SystemExit("FAILED: the program stopped")

G = json.loads((O / "out/gaps.json").read_text())
found = np.array(G["gaps_mm"])
# the strip's millimetres are lengths along the middle of the scroll: compare there
true = lambda q: np.interp(q, S[R // 2], np.r_[0, np.cumsum(np.abs(np.diff(S[R // 2])))])
off = np.array([np.abs(found - true(g)).min() for g in gaps[1:-1]])
print(f"gaps: {len(gaps)} there, {len(found)} found; {np.mean(off <= 3):.0%} within 3 mm, the farthest {off.max():.1f} mm; lean {G['lean']:+.2f} (true {LEAN:+.2f})")
bad = [] if np.mean(off <= 3) >= 0.9 and abs(G["lean"] - LEAN) < 0.021 else ["gaps"]
whole = json.loads((O / "out/columns.json").read_text())
table = whole["columns"]
far, scale, straight, marks = [], [], [], []
for t in table:
    D = O / f"out/{t['name']}.tifxyz"
    Y = np.stack([tifffile.imread(D / f"{q}.tif") for q in "xyz"], -1).astype(float)
    on = Y[..., 2] > 0
    y = Y[on]
    rr, ph = np.hypot(y[:, 0] - 4000, y[:, 1] - 4000), -np.arctan2(y[:, 1] - 4000, y[:, 0] - 4000) / 2 / np.pi
    n = np.round((1900 - rr) / WALL - ph)
    far.append(np.abs(1900 - WALL * (n + ph) - rr).max())  # voxels off the spiral
    p = cv2.imread(str(O / f"out/{t['name']}.png"), 0)[40:-90, 40:-40]
    L, m = label(p < 100)
    c = np.array(center_of_mass(255.0 - p, L, np.arange(1, m + 1)))
    size = np.bincount(L.ravel())[1:]
    small, c = (c[q] * 0.05 for q in ((size > 0.15 * np.median(size)) & (size < 0.6 * np.median(size)), size > 0.7 * np.median(size)))  # mm
    beside = small[:, None] - c[None]
    j = np.linalg.norm(beside, axis=-1).argmin(1)
    marks.append(beside[np.arange(len(small)), j])
    d = c[None] - c[:, None]
    for v in ((0, 5), (5, 5 * LEAN)):  # down, right: the next dot of the line, the same dot of the next line
        e = np.linalg.norm(d - v, axis=-1)
        j = e.argmin(1)
        good = e[np.arange(len(c)), j] < 1.5
        step = d[np.arange(len(c)), j][good]
        scale.append(np.linalg.norm(step, axis=1) / np.linalg.norm(v))
        straight.append(np.degrees(np.arctan2(step @ np.array([v[1], -v[0]]) / 5, step @ np.array(v) / 5)))
scale, straight = np.concatenate(scale), np.concatenate(straight)
print(
    f"{len(table)} columns; new meshes at most {max(far):.2f} voxels off the spiral; {len(scale)} distances between dots: middle {np.median(scale):.4f} of the truth, 5 to 95 % {np.quantile(scale, 0.05):.3f} to {np.quantile(scale, 0.95):.3f}; lines turned by {np.median(straight):+.2f} degrees (5 to 95 %: {np.quantile(straight, 0.05):+.1f} to {np.quantile(straight, 0.95):+.1f})"
)
bad += ["meshes off the spiral"] if max(far) > 1.5 else []
bad += ["not true to size"] if abs(np.median(scale) - 1) > 0.01 or np.quantile(scale, 0.95) - np.quantile(scale, 0.05) > 0.08 else []
marks = np.concatenate(marks)
right = marks[np.linalg.norm(marks, axis=1) < 2]
print(f"the smaller dots stand {np.median(right[:, 1]):+.2f} mm to the right of the first dots of the lines and {np.median(right[:, 0]):+.2f} mm below them (true: +1.30, +0.00; {len(right)} of them)")
bad += ["mirrored or upside down"] if len(right) < 20 or np.abs(np.median(right, 0) - [0, 1.3]).max() > 0.1 or abs(np.median(straight)) > 1 else []
own = [json.loads((O / f"out/{t['name']}.tifxyz/meta.json").read_text()) for t in table]
named = len({str(uuid.UUID(m["uuid"])) for m in own}) == len(own) and all((m["volume_uuid"], m["scale_factor"]) == ("made up", 1) for m in own)
print("every mesh has a number of its own and says in which scan it lies" if named else "A MESH HAS NO NUMBER OF ITS OWN OR DOES NOT SAY IN WHICH SCAN IT LIES")
bad += ["numbers of the meshes"] if not named else []
bad += ["share true to size"] if np.median([t["true_to_size"] for t in table]) < 0.98 else []
outer = np.interp(np.interp(max(S.min(), 0), s, turn) + 1, turn, s) - max(S.min(), 0)  # mm, the first turn
print(f"in order with the sheets beside it {whole['in_order']:.1%}, the column that is so least {min(t['in_order'] for t in table):.0%}; the first turn {whole['a_turn_mm'][0]:.1f} mm long (true {outer:.1f})")
bad += ["the sheets beside it"] if whole["in_order"] < 0.95 or abs(whole["a_turn_mm"][0] - outer) > 2 or whole["turns_too_short"] else []
# a map that knows only ink and 0 has to give the same gaps; an empty one has to say so; borders written by hand need no map
tifffile.imwrite(O / "black.tif", np.where(ink > 128, 255, 0).astype(np.uint8))
tifffile.imwrite(O / "empty.tif", np.zeros((R, C), np.uint8))
(O / "hand.json").write_text(json.dumps(dict(gaps_mm=G["gaps_mm"][3:6])))
go = lambda *q: subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "flat_columns.py"), str(O / "scroll.tifxyz"), *q, "--um", str(UM)], capture_output=True, encoding="utf8")
P = go(str(O / "black.tif"), str(O / "out_black"), "--times", "2", "--columns", "5")
same = json.loads((O / "out_black/gaps.json").read_text())["gaps_mm"] if P.returncode == 0 else []
black = np.mean([np.abs(np.array(same) - g).min() <= 3 for g in found]) if same else 0.0
P = go(str(O / "empty.tif"), str(O / "out_empty"))
empty = P.returncode != 0 and "no ink" in P.stderr
P = go("-", str(O / "out_hand"), "--gaps", str(O / "hand.json"))
hand = P.returncode == 0 and len(json.loads((O / "out_hand/columns.json").read_text())["columns"]) == 2
print(f"black and white map: {black:.0%} of the same gaps within 3 mm; empty map: {'says so' if empty else 'DOES NOT SAY SO'}; no map, three borders by hand: {'two columns' if hand else 'FAILS ' + P.stderr[-300:]}")
# a map without columns, one of another surface, and columns that do not exist
rough = gaussian_filter(np.random.default_rng(5).standard_normal((R * 2, C * 2)), 3)
tifffile.imwrite(O / "noise.tif", np.where(cv2.resize(ok.astype(np.uint8), (C * 2, R * 2), interpolation=cv2.INTER_NEAREST) > 0, np.where(rough > np.quantile(rough, 0.92), 230, 12), 0).astype(np.uint8))
tifffile.imwrite(O / "turned.tif", np.rot90(ink[::4, ::4]))
P = go(str(O / "noise.tif"), str(O / "out_noise"), "--columns", "3,999")
none = P.returncode == 0 and "NO RHYTHM" in P.stdout and json.loads((O / "out_noise/gaps.json").read_text())["rhythm"] is False and "999" in P.stdout
said = [q for q in P.stdout.splitlines() if "evidence" in q]
P = go(str(O / "turned.tif"), str(O / "out_turned"))
other = P.returncode != 0 and "map of another piece" in P.stderr
print(f"a map without columns: {'says so' if none else 'DOES NOT SAY SO'} ({said[0].strip() if said else P.stderr[-300:]}); a map that does not belong: {'says so' if other else 'DOES NOT SAY SO'}")
sys.path.insert(0, str(ROOT))
from column_find import look  # noqa: E402

claims = []
for k in range(10):
    q = np.random.default_rng(100 + k)
    marks = gaussian_filter(q.standard_normal((80, 1000)), 1.2)
    claims.append(look(np.clip((marks - np.quantile(marks, 0.85)) * 8, 0, 1).astype(np.float32), np.ones((80, 1000), np.float32), times=40)["reached_by_chance"])
print(f"ten strips of marks without columns: reached by chance in {', '.join(f'{q:.0%}' for q in sorted(claims))} (one strip in twenty may stay under 5 %)")
bad += ["rhythms where there is none"] if sum(q <= 0.05 for q in claims) > 2 else []
bad += ["no rhythm"] if not none else []
bad += ["a map that does not belong"] if not other else []
bad += ["black and white map"] if black < 0.9 else []
bad += ["empty map"] if not empty else []
bad += ["borders by hand"] if not hand else []
print("ALL GOOD" if not bad else "FAILED: " + ", ".join(bad))
sys.exit(bool(bad))
