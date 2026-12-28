"""Fetches the public scrolls that the README shows and runs the programs on them.

    python showcases.py list                     what there is
    python showcases.py fetch 1667 [172 ...]     only fetch
    python showcases.py run 1667 [172 ...]       fetch what is missing, then run; results in showcases/NAME/out

Surfaces and ink maps come from the open data store of the Vesuvius Challenge, the windings of PHerc. 846A from the unrolling that ArcheyChen has published (both CC BY-NC 4.0). Every file is
compared with the checksum of the one we used when it is downloaded; files that are there already are known by their size.
"""

import hashlib
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = json.loads((HERE / "showcases.json").read_text(encoding="utf8"))


def checksum(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def get(url, file, size, want):
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(file.name + ".part")
    for go in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as o:
                while block := r.read(1 << 20):
                    o.write(block)
            if part.stat().st_size < size:
                raise OSError(f"broke off after {part.stat().st_size} of {size} bytes")
            break
        except OSError as e:
            if go == 3:
                raise SystemExit(f"{url}: {e}")
            time.sleep(5 * (go + 1))
    if (got := checksum(part)) != want:
        raise SystemExit(f"{url}: not the file we used (SHA-256 {got}); nothing was put in place")
    part.replace(file)
    print(f"  {file.relative_to(HERE).as_posix()}  {size / 1e6:.1f} MB", flush=True)


def fetch(name):
    for key in LIST["showcases"][name]["files"]:
        if key in LIST["archives"]:  # a packed folder: unpacked beside the others, then removed
            url, size, want, n = LIST["archives"][key]
            if len(list((HERE / "showcases" / key).glob("w*"))) < n:
                file = HERE / "showcases" / f"{key}.tar.xz"
                get(url, file, size, want)
                with tarfile.open(file) as t:
                    t.extractall(
                        HERE / "showcases", [m for m in t.getmembers() if m.name.split("/")[0] == key], **(dict(filter="data") if hasattr(tarfile, "data_filter") else {})
                    )  # older versions of Python 3.10 and 3.11 know no filter
                file.unlink()
            continue
        for file, (path, size, want) in LIST["files"][key].items():
            f = HERE / "showcases" / key / file
            if not f.exists() or f.stat().st_size != size:
                get(f"{LIST['store']}/{path}", f, size, want)
    print(f"{name}: all files are there", flush=True)


def run(name):
    fetch(name)
    s, base = LIST["showcases"][name], HERE / "showcases"
    out = base / name / "out"
    out.mkdir(parents=True, exist_ok=True)
    for c in s["runs"]:
        c = [q.replace("{data}", str(base)).replace("{out}", str(out)) for q in c]
        line = " ".join(c).replace(str(base), "showcases").replace("\\", "/")
        print("\n$ python " + (line if len(line) < 300 else line[:200] + " ... " + line[-60:]), flush=True)
        t = time.time()
        if subprocess.run([sys.executable, "-W", "ignore", str(HERE / c[0]), *c[1:]], env={**__import__("os").environ, "PYTHONUTF8": "1"}).returncode:
            raise SystemExit(f"{c[0]} stopped with an error")
        print(f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what, names = (sys.argv[1] if len(sys.argv) > 1 else "list"), sys.argv[2:]
    if what == "list" or not names:
        for n, s in LIST["showcases"].items():
            mb = sum(LIST["archives"][k][1] if k in LIST["archives"] else sum(v[1] for v in LIST["files"][k].values()) for k in s["files"]) / 1e6
            print(f"{n:12s} {s['what']} ({mb:.0f} MB to download, then about {s['minutes']} min)")
        sys.exit(0)
    for n in names:
        if n not in LIST["showcases"]:
            raise SystemExit(f"{n}: not one of {', '.join(LIST['showcases'])}")
        (fetch if what == "fetch" else run)(n)
