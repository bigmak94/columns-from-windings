"""Test of carry_ink.py on a made-up scroll whose ink is known at every place

    python tests/test_carry.py [FOLDER]       FOLDER: any empty folder (without it a temporary one)

A spiral of two turns and a half, sheets 24 voxels apart, is the long surface. Its pieces: single windings with grids of their own (another distance between nodes, shifted, one mirrored, one upside down) and an ink map each, made from a pattern
that is known in space. One stretch has no piece; beside it lies a piece of the next sheet only, which must not be taken. Asked: is the ink at every place of the long surface that of the pattern there, and is there none where no piece lies?
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import tifffile

R = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="carry_"))
PITCH, R0, HIGH = 24.0, 260.0, 1400.0  # voxels


def at(t, z):
    """place on the spiral: t turns from the outside, height z; the sheet waves a little"""
    r = R0 - PITCH * t + 3 * np.sin(5 * t * 2 * np.pi) + 2 * np.sin(z / 90)
    return np.stack([2000 + r * np.cos(2 * np.pi * t), 2000 + r * np.sin(2 * np.pi * t), 500 + z], -1)


def ink(t, z):
    """the pattern: spots of 25 to 60 voxels, 40 to 250"""
    return 145 + 100 * np.sin(2 * np.pi * t * 23) * np.sin(z / 21) + 5 * np.sin(z / 7)


def save(name, t, z, scale, flip=(), px=0):
    T, Z = np.meshgrid(t, z)
    X = at(T, Z).astype(np.float32)[tuple(slice(None, None, -1 if k in flip else 1) for k in (0, 1))]
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for k, q in enumerate("xyz"):
        tifffile.imwrite(d / f"{q}.tif", X[..., k])
    (d / "meta.json").write_text(json.dumps(dict(format="tifxyz", scale=[scale, scale], volume_uuid="made")), encoding="utf8")
    if px:  # node k has its middle at (k + .5) px of its own size
        u = lambda v: np.interp((np.arange(len(v) * px) + 0.5) / px - 0.5, np.arange(len(v)), v, left=None, right=None)
        T, Z = np.meshgrid(u(t), u(z))
        M = np.clip(np.round(ink(T, Z)), 1, 255).astype(np.uint8)[tuple(slice(None, None, -1 if k in flip else 1) for k in (0, 1))]
        cv2.imwrite(str(d / "ink.png"), M)
    return f"{d}={d / 'ink.png'}"


t = np.linspace(0, 2.5, 200)  # some 20 voxels from node to node
z = np.arange(0, HIGH, 20.0)
save("long", t, z, 0.05)
fine = lambda a, b, step: np.linspace(a, b, int((b - a) * 2 * np.pi * 235 / step))
P = [
    save("w1", fine(-0.02, 0.8, 13), np.arange(-15, HIGH, 13.0), 1 / 13, px=5),
    save("w2", fine(0.78, 1.45, 20), np.arange(3, HIGH, 20.0), 0.05, (1,), 8),  # mirrored
    save("w3", fine(1.44, 1.9, 17), np.arange(5, HIGH, 17.0), 1 / 17, (0, 1), 6),  # upside down
    save("far", fine(1.0, 1.4, 20), np.arange(0, HIGH, 20.0), 0.05, (), 4),  # lies on w2 again
]  # nothing from 1.9 turns on: the sheet beside it (0.9 to 1.45, 24 voxels away) must not be taken
r = subprocess.run(
    [sys.executable, "-W", "ignore", str(R / "carry_ink.py"), str(OUT / "long"), str(OUT / "map.png"), *P, "--px", "4"],
    capture_output=True,
    text=True,
    encoding="utf8",
    env={**__import__("os").environ, "PYTHONUTF8": "1"},
)
print(r.stdout + r.stderr)
assert r.returncode == 0
M = cv2.imread(str(OUT / "map.png"), 0)
u = lambda v: np.interp((np.arange(len(v) * 4) + 0.5) / 4 - 0.5, np.arange(len(v)), v)
T, Z = np.meshgrid(u(t), u(z))
want, has, inside = ink(T, Z), M > 0, (T < 1.88) & (Z > 12) & (Z < HIGH - 40)
off = np.abs(M.astype(float) - want)[inside & has]
print(f"where pieces lie: {has[inside].mean():.2%} have ink, off by {np.median(off):.1f} of 200 in the middle, {np.percentile(off, 95):.1f} at most in 95 %")
print(f"where none lies: {has[T > 1.92].mean():.2%} have ink")
good = has[inside].mean() > 0.995 and np.median(off) < 3 and np.percentile(off, 95) < 12 and not has[T > 1.92].any()
print("ALL GOOD" if good else "WRONG")
sys.exit(not good)
