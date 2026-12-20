"""A model's training runs, for the screen and the command line: starting one on a card, asking it to pause, go
on, stop or save, and reading where it is. No PyTorch in here: the training itself is train.py, a program of its
own, so closing the screen or losing the connection never stops it.

Which card: one BitScryer's rules allow (never a card kept for other work, a lent card only while it's free, no
card another program has open), with tensor cores first, then the most free memory. `card = 1` at the top of the
stack, or --card, asks for one (by its number or UUID), and is still refused if the rules say no.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIVE = ("starting", "running", "checking", "paused")
STALE_S = 120                     # a run that says it's running but hasn't written for this long has gone


def runs_dir(folder: Path) -> Path:
    return Path(folder) / "runs"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def read_lines(path: Path, last: int = 0) -> list[dict]:
    """A .jsonl file's lines (the last `last`, if given), skipping a line still being written."""
    try:
        with open(path, "rb") as f:
            if last:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - last * 400))
                raw = f.read().split(b"\n")[1 if size > last * 400 else 0:]
            else:
                raw = f.read().split(b"\n")
    except OSError:
        return []
    out = []
    for line in raw:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out[-last:] if last else out


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def status(run: Path) -> dict:
    """state.json, with "status" corrected when the program behind it has gone (a crash, or the machine restarted)."""
    st = read_json(run / "state.json", {}) or {}
    st.setdefault("status", "starting" if (run / "model").exists() else "?")
    if st["status"] in LIVE and not alive(st.get("pid")):
        if time.time() - float(st.get("updated") or 0) > 5:
            st["status"] = "gone"
            st["reason"] = st.get("reason") or "the program stopped without saying why (out.log may tell)"
    return st


def all_runs(folder: Path) -> list[dict]:
    out = []
    for run in sorted(runs_dir(folder).glob("*/"), key=lambda p: p.stat().st_mtime):
        if (run / "model").is_dir():
            st = status(run)
            out.append({"name": run.name, "path": run, **st})
    return out


def live_run(folder: Path) -> dict | None:
    """The run that is going now (at most one at a time for a model), if any."""
    for r in reversed(all_runs(folder)):
        if r["status"] in LIVE:
            return r
    return None


def ask(run: Path, what: str) -> None:
    """pause, go, stop or save: train.py reads it before its next step."""
    tmp = run / "ask.json.writing"
    tmp.write_text(json.dumps({"ask": what, "time": time.time()}))
    tmp.replace(run / "ask.json")


# -- which card

def pick_card(want: str | None = None, need_bytes: float = 0) -> tuple[object | None, list[str]]:
    """The card to train on and, for the screen, a line for every card saying why it was or wasn't picked."""
    from ..bitscryer import cards
    found = cards.read_cards()
    world = cards.World.read()
    notes, ok = [], []
    for c in found:
        why = cards.why_not(c, world)
        free = (c.mem_total - c.mem_used) * 1024 * 1024
        if not why and need_bytes and free < need_bytes:
            why = f"{free / 1e9:.1f} GB free; this model needs about {need_bytes / 1e9:.1f} GB to train"
        if not why and c.cc < (6, 0):
            why = f"too old for PyTorch's fp16 ({c.sm})"
        notes.append(f"{c.short()}: {why or 'free'}")
        if not why:
            ok.append(c)
    if not found:
        notes.append("nvidia-smi shows no cards here")
    if want not in (None, ""):
        w = str(want).removeprefix("GPU")
        pick = next((c for c in found if c.uuid == want or str(c.index) == w), None)
        if pick is None:
            return None, notes + [f"there's no card {want}"]
        return (pick, notes) if pick in ok else (None, notes)
    ok.sort(key=lambda c: (not c.tensor_cores, -(c.mem_total - c.mem_used)))
    return (ok[0] if ok else None), notes


def start(folder: Path, run_name: str | None = None, steps: int | None = None, want: str | None = None,
          need_bytes: float = 0) -> tuple[Path | None, str]:
    """train.py started on a card, as a program of its own that outlives the screen. (the run's folder, what
    happened in a line)."""
    from ..bitscryer import cards
    folder = Path(folder).resolve()
    going = live_run(folder)
    if going:
        return None, f"{going['name']} is training already: one run at a time for a model"
    card, notes = pick_card(want, need_bytes)
    if card is None:
        return None, "no card to train on: " + "; ".join(notes)
    runs = runs_dir(folder)
    runs.mkdir(parents=True, exist_ok=True)
    if run_name:
        run = runs / run_name
    else:
        from .train import new_run_name
        run = runs / new_run_name(runs)
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cards.visible_uuid(card)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    argv = [sys.executable, "-m", "thaumaturge.artificer.train", str(folder), "--run", run.name,
            "--card-uuid", card.uuid]
    if steps:
        argv += ["--steps", str(steps)]
    log = open(run / "out.log", "ab")
    subprocess.Popen(cards.gentle(argv), env=env, cwd=str(folder), stdin=subprocess.DEVNULL, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
    log.close()
    return run, f"{run.name} started on {card.short()}"


# -- reading for the screen

def fmt_time(s: float | None) -> str:
    if s is None or s != s:
        return "–"
    s = int(s)
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    if s >= 60:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s} s"


def summary(r: dict) -> str:
    """A run in a line, for the list of runs."""
    bits = [f"{r['name']:<8} {r['status']:<8} step {r.get('step', 0)}/{r.get('steps', '?')}"]
    if r.get("valid") is not None:
        bits.append(f"checked loss {r['valid']:.3f}")
    if r.get("reason") and r["status"] not in LIVE:
        bits.append(r["reason"])
    return "  ".join(bits)
