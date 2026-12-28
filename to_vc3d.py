"""The finished columns as a project of VC3D: made, filled and opened without a click

    python to_vc3d.py MESHES SCAN --vc3d VC3D [--project FILE.vcproj] [--show column_01] [--picture FILE.png] [--close] [--same]

MESHES   a folder with meshes in the tifxyz format, for example the OUT of flat_columns.py; or one such mesh
SCAN     the scan in whose voxels the meshes lie: a .zarr on the disk or its web address
--vc3d   the program itself (VC3D.exe, VC3D, or the .AppImage); ready-made ones: https://github.com/ScrollPrize/villa/releases
--project  the project file, by default MESHES.vcproj; the store with the meshes (.vcobj) lies beside it. If the file is there already, it is opened, and only meshes it does not know are taken in
--show   the mesh that is on the screen first, by default the first by name
--picture  lets VC3D photograph its own window
--close  ends VC3D afterwards; without it the window stays open
--same   SCAN is the scan of the meshes although its address does not show their number

VC3D does the work itself, through the interface it has for programs (its option --agent-bridge): it writes the project and the store and says of every mesh whether it can take it. Nothing is computed here, and the meshes stay as they are.
Every mesh is tied to SCAN. Public windings, and what join_windings.py and flat_columns.py make of them, say in which scan they lie (volume_uuid in meta.json): if that number does not stand in the address of SCAN, the program stops, unless
--same says that SCAN is only another copy of it."""

import argparse
import contextlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NAMES = "6f0c1c1e-8c1e-4b53-9d2e-1d3a5b7c9e01"  # meshes without a number of their own (uuid) get one made of this and their name


class Talk:
    """one line of JSON there, one line of JSON back"""

    def __init__(self, program):
        name = f"columns-{os.getpid()}"
        self.where = rf"\\.\pipe\{name}" if os.name == "nt" else os.path.join(tempfile.mkdtemp(), name)
        self.program = subprocess.Popen(
            [str(program), "--agent-bridge-name", name if os.name == "nt" else self.where], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=os.name != "nt"
        )
        self.n, self.rest, self.line = 0, b"", None
        for _ in range(240):
            time.sleep(0.5)
            if self.program.poll() is not None:
                sys.exit(f"{program} ended by itself (code {self.program.returncode}): a version without --agent-bridge, or no screen?")
            try:
                if os.name == "nt":
                    self.line = open(self.where, "r+b", buffering=0)
                else:
                    self.line = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.line.connect(self.where)
                return
            except OSError:
                pass
        self.program.kill()
        sys.exit(f"{program} does not answer")

    def ask(self, method, **what):
        self.n += 1
        text = (json.dumps(dict(jsonrpc="2.0", id=self.n, method=method, params=what)) + "\n").encode()
        self.line.write(text) if os.name == "nt" else self.line.sendall(text)
        while True:
            while b"\n" not in self.rest:
                more = self.line.read(1 << 16) if os.name == "nt" else self.line.recv(1 << 16)
                if not more:
                    sys.exit(f"VC3D has gone during {method}")
                self.rest += more
            line, self.rest = self.rest.split(b"\n", 1)
            said = json.loads(line)
            if said.get("id") == self.n:  # everything else is news that nobody asked for
                if "error" in said:
                    sys.exit(f"VC3D refuses {method}: {said['error'].get('message')} {json.dumps(said['error'].get('data') or {})[:600]}")
                return said["result"]

    def end(self):
        """ends it at once: everything asked for is written by then, and asked politely it can take half a minute"""
        self.program.terminate()
        try:
            self.program.wait(30)
        except subprocess.TimeoutExpired:
            self.program.kill()
            self.program.wait(30)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("meshes")
    p.add_argument("scan")
    p.add_argument("--vc3d", required=True)
    p.add_argument("--project")
    p.add_argument("--show")
    p.add_argument("--picture")
    p.add_argument("--close", action="store_true")
    p.add_argument("--same", action="store_true")
    a = p.parse_args()
    F = Path(a.meshes).resolve()
    M = [F] if (F / "meta.json").exists() else sorted(q.parent for q in F.glob("*/meta.json") if (q.parent / "x.tif").exists())
    if not M:
        sys.exit(f"no mesh (a folder with x.tif, y.tif, z.tif, meta.json) in {F}")
    scan = a.scan if "://" in a.scan else str(Path(a.scan).resolve())
    if "://" not in scan and not Path(scan).exists():
        sys.exit(f"{scan} is not there")
    P = Path(a.project).resolve() if a.project else F.with_name(F.name.removesuffix(".tifxyz") + ".vcproj")
    meta = [json.loads((m / "meta.json").read_text(encoding="utf8")) for m in M]
    foreign = sorted({str(q["volume_uuid"]) for q in meta if q.get("volume_uuid") and str(q["volume_uuid"]) not in scan})
    if foreign and not a.same:
        sys.exit(f"some of the meshes lie in the scan {', '.join(foreign)}, and that is not in the address {scan}. If it is the same scan all the same: --same")
    T = Talk(Path(a.vc3d).resolve() if Path(a.vc3d).exists() else a.vc3d)
    done = False
    try:
        fill(T, M, meta, scan, P, a.show, a.picture)
        done = True
    finally:
        if a.close or not done:
            T.end()
        if a.close and done:
            with contextlib.closing(sqlite3.connect(P.with_suffix(".vcobj"))) as s:  # what still stands in its journal goes into the store: the one file is enough to pass on
                s.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    if not a.close:
        print("VC3D stays open")


def fill(T, M, meta, scan, P, show, picture):
    if not P.exists():
        T.ask("project.create", path=str(P), name=P.stem, volume=scan)
    T.ask("volume.open", path=str(P))
    names, new, old = [q.get("name") or m.stem for m, q in zip(M, meta)], 0, 0
    with tempfile.TemporaryDirectory() as room:
        for m, q, name in zip(M, meta, names):  # one after the other, so that every mesh gets its own answer
            # VC3D numbers a scan after its address, not after the number in the open data: a mesh that insists on that number would be taken in but never seen
            d = Path(room) / m.name
            d.mkdir()
            for f in m.glob("*.tif"):
                try:
                    os.link(f, d / f.name)
                except OSError:
                    shutil.copy(f, d)
            (d / "meta.json").write_text(json.dumps({k: v for k, v in q.items() if k not in ("volume_uuid", "scale_factor", "coordinates")}), encoding="utf8")
            job = T.ask("objects.import", kind="surface", path=str(d), tags=[P.stem], uuidNamespace=NAMES, bind={"scale": float(q.get("scale_factor") or 1)})
            while (state := T.ask("job.status", jobId=job["jobId"]))["state"] == "running":
                time.sleep(0.2)
            got = state.get("result") or {}
            new, known = new + (got.get("ingested") or 0), len(got.get("existing") or [])
            old += known
            if not known:
                for w in got.get("problems") or ([state.get("message")] if state["state"] != "succeeded" else []):
                    print(f"  {name}: {w if isinstance(w, str) else json.dumps(w)}")
    print(f"{P}: {new} of {len(M)} meshes taken in" + (f", {old} were there already" if old else ""))
    for _ in range(60):  # its list is filled by and by
        said = T.ask("segments.list")
        there = {q["name"]: q["id"] for q in said["segments"]}
        if not said.get("loading") and set(names) & set(there):
            break
        time.sleep(0.5)
    first = show or min(set(names) & set(there), default="")
    if first not in there:
        sys.exit(f"VC3D shows {len(there)} meshes in this scan" + (f", {show} is not among them" if show else "") + ("" if there else ": NONE OF THEM CAN BE SEEN"))
    T.ask("segments.activate", segmentId=there[first])
    if picture:
        time.sleep(10)  # the pictures of the scan come in by and by
        T.ask("screenshot.capture", target="window", filePath=str(Path(picture).resolve()))
        print(f"-> {picture}")


if __name__ == "__main__":
    main()
