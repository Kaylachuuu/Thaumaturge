"""The screen of a training run: where it is, the loss as it falls, the story it writes at each check, and every
block's numbers as it learns (train.py says what each one means). It only reads the run's files, so opening and
closing it never touches the training.

    p  pause / go on      x  stop (it saves first)      k  save now      ↑ ↓  the blocks      Esc  back
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from ..common.screen import COL, box, keyed
from . import runs as R

LEVELS = " ▁▂▃▄▅▆▇█"
COLUMNS = [("size", 8), ("change", 8), ("room", 7), ("learn", 8), ("step", 8)]


def num(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if kind == "room":
        return "×" + (f"{v:.0f}" if v < 1e4 else f"{v:.0e}".replace("e+0", "e"))
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 0.01:
        return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
    return f"{v:.1e}"


def colour_for(kind: str, v) -> str:
    if v is None:
        return COL["muted"]
    if kind == "room":
        return COL["bad"] if v < 4 else COL["warn"] if v < 16 else COL["text"]
    return COL["text"]


def chart(cv, y: int, x: int, rows: int, cols: int, vals: list[float], marks: list[tuple[float, float]],
          lo: float, hi: float) -> None:
    """Values as columns of blocks, newest on the right; marks (x share 0..1, value) as dots in the check colour."""
    if not vals or cols <= 0 or rows <= 0:
        return
    per = max(1, math.ceil(len(vals) / cols))
    cut = [sum(vals[i:i + per]) / len(vals[i:i + per]) for i in range(0, len(vals), per)][-cols:]
    if len(cut) * 2 <= cols:                       # few so far: each one wider, so the chart fills its room
        wide = cols // len(cut)
        cut = [v for v in cut for _ in range(wide)]
    span = (hi - lo) or 1.0
    for c, v in enumerate(cut):
        filled = max(0.0, min(1.0, (v - lo) / span)) * rows * 8
        for r in range(rows):
            part = max(0, min(8, int(round(filled - r * 8))))
            if part:
                cv.put(y + rows - 1 - r, x + c, LEVELS[part], COL["attn"])
    for share, v in marks:
        c = min(cols - 1, int(share * (len(cut) - 1))) if len(cut) > 1 else 0
        r = int(max(0.0, min(0.999, (v - lo) / span)) * rows)
        cv.put(y + rows - 1 - r, x + c, "●", COL["ok"])


class RunView:
    def __init__(self, folder: Path, run: Path | None = None):
        self.folder = Path(folder)
        self.run = run
        self.scroll = 0
        self.read_at = 0.0
        self.state: dict = {}
        self.log: list[dict] = []
        self.checks: list[dict] = []
        self.watch: dict = {}
        self.pick_latest()

    def pick_latest(self) -> None:
        if self.run is None:
            every = R.all_runs(self.folder)
            self.run = every[-1]["path"] if every else None

    def refresh(self, force: bool = False) -> None:
        if self.run is None:
            self.pick_latest()
        if self.run is None or (not force and time.time() - self.read_at < 1.0):
            return
        self.read_at = time.time()
        self.state = R.status(self.run)
        self.log = R.read_lines(self.run / "log.jsonl", last=2000)
        self.checks = R.read_lines(self.run / "checks.jsonl")
        self.watch = R.read_json(self.run / "watch.json", {}) or {}

    # -- keys: a message for the screen, or "" (None: not ours)

    def key(self, k) -> str | None:
        if self.run is None:
            return None
        live = self.state.get("status") in R.LIVE
        if k == "p":
            if not live:
                return "It isn't running: t on the stack starts it again, from where it stopped."
            paused = self.state.get("status") == "paused"
            R.ask(self.run, "go" if paused else "pause")
            return "Going on." if paused else "Pausing (it keeps the card until it goes on or stops)."
        if k == "k":
            if not live:
                return "It isn't running; what it learned is in last.pt already."
            R.ask(self.run, "save")
            return "Saving (last.pt)."
        if k in ("j", 258):                               # down
            self.scroll += 1
            return ""
        if k == 259:                                      # up
            self.scroll = max(0, self.scroll - 1)
            return ""
        if k == 338:                                      # page down
            self.scroll += 10
            return ""
        if k == 339:
            self.scroll = max(0, self.scroll - 10)
            return ""
        return None

    def stop(self) -> str:
        if self.run is None or self.state.get("status") not in R.LIVE:
            return "It isn't running."
        R.ask(self.run, "stop")
        return "Stopping: it saves, then gives the card back. t carries on from there."

    # -- drawing

    def draw(self, cv, y: int, x: int, h: int, w: int) -> None:
        self.refresh()
        if self.run is None:
            box(cv, y, x, h, w, "training")
            cv.put(y + 2, x + 3, "No runs yet. t on the stack trains this model on a card.", COL["muted"])
            return
        st = self.state
        status = st.get("status", "?")
        colour = {"running": COL["ok"], "checking": COL["ok"], "paused": COL["warn"], "done": COL["ok"],
                  "starting": COL["muted"]}.get(status, COL["bad"])
        box(cv, y, x, h, w, f"training · {self.run.name}")
        step, steps = st.get("step", 0), st.get("steps") or 1
        line = f" {status} · step {step} of {steps}"
        cv.put(y + 1, x + 2, line, colour)
        bar_w = max(10, min(40, w - len(line) - 50))
        done = int(bar_w * min(1.0, step / steps))
        cv.put(y + 1, x + 3 + len(line), "█" * done + "░" * (bar_w - done), COL["attn"])
        more = []
        if st.get("words_s"):
            more.append(f"{st['words_s']:,.0f} words/s")
        if status in ("running", "checking") and st.get("left_s") is not None:
            more.append(f"{R.fmt_time(st['left_s'])} left")
        cv.put(y + 1, x + 4 + len(line) + bar_w, "  ".join(more), COL["muted"])
        card = st.get("card_name", "")
        if st.get("card_memory"):
            card += f" · {st['card_memory'] / 2**30:.1f} GiB in use"
        cv.put(y + 2, x + 3, card[: w - 6], COL["muted"])
        row = y + 3
        if st.get("reason") and status not in ("running", "checking", "done"):
            why = st["reason"] + (f" ({st['file']}:{st['line']})" if st.get("file") else "")
            cv.put(row, x + 3, why[: w - 6], COL["bad"] if status in ("failed", "gone") else COL["muted"])
            row += 1
        inner = h - (row - y) - 1
        wide = w >= 110
        lw = (w - 2) // 2 if wide else w - 2
        top_h = inner if wide else max(8, inner // 2)
        self.draw_learning(cv, row, x + 1, top_h, lw)
        if wide:
            self.draw_blocks(cv, row, x + 1 + lw, inner, w - 2 - lw)
        else:
            self.draw_blocks(cv, row + top_h, x + 1, inner - top_h, w - 2)

    def draw_learning(self, cv, y, x, h, w) -> None:
        losses = [l["loss"] for l in self.log if isinstance(l.get("loss"), (int, float)) and math.isfinite(l["loss"])]
        last = self.checks[-1] if self.checks else {}
        title = "the loss"
        if losses:
            title += f"  now {losses[-1]:.3f}"
        if last.get("valid") is not None:
            best = min(c["valid"] for c in self.checks if c.get("valid") is not None)
            title += f"  checked {last['valid']:.3f} (best {best:.3f})"
        cv.put(y, x + 1, title[: w - 2], COL["text"])
        rows = max(3, min(10, h // 2 - 1))
        steps = max(1, self.state.get("step") or 1)
        marks = [(c["step"] / steps, c["valid"]) for c in self.checks if c.get("valid") is not None]
        vals = losses + [v for _, v in marks]
        if vals:
            lo, hi = min(vals), max(vals[: max(1, len(vals))])
            hi = min(hi, lo + 3 * (sorted(vals)[len(vals) // 2] - lo + 1e-3))    # a few wild first steps don't flatten it
            cv.put(y + 1, x + 1, f"{hi:.2f}", COL["dim"])
            cv.put(y + rows, x + 1, f"{lo:.2f}", COL["dim"])
            chart(cv, y + 1, x + 7, rows, w - 9, losses, marks, lo, hi)
        else:
            cv.put(y + 2, x + 2, "(the first numbers come after a few steps)", COL["muted"])
        sy = y + rows + 2
        if last:
            cv.put(sy, x + 1, f"its story at step {last.get('step', '?')} (● on the chart: the checks)", COL["text"])
            text = (last.get("story") or "(no story: the tokenizer file isn't there)").replace("\n", " ")
            n = 0
            while text and sy + 1 + n < y + h:
                cut = text.rfind(" ", 0, w - 3) if len(text) > w - 3 else len(text)
                cut = cut if cut > 0 else w - 3
                cv.put(sy + 1 + n, x + 2, text[:cut], COL["muted"])
                text = text[cut:].lstrip()
                n += 1

    def draw_blocks(self, cv, y, x, h, w) -> None:
        blocks = self.watch.get("blocks") or []
        head = f"every block, at step {self.watch.get('step', '–')}"
        cv.put(y, x + 1, head[: w - 2], COL["text"])
        name_w = max(12, min(30, w - 2 - sum(c for _, c in COLUMNS) - 5))
        hdr = "".ljust(name_w) + "".join(n.rjust(c) for n, c in COLUMNS) + "  bad"
        cv.put(y + 1, x + 1, hdr[: w - 2], COL["muted"])
        room = h - 2 if len(blocks) <= h - 2 else h - 3      # one line kept for "↑↓ 1-20 of 51"
        if not blocks:
            cv.put(y + 2, x + 2, "(after the first watched step)", COL["muted"])
            return
        self.scroll = max(0, min(self.scroll, len(blocks) - room))
        repeated = {b["path"] for b in blocks if b.get("copy", 1) > 1}
        for i, b in enumerate(blocks[self.scroll:self.scroll + room]):
            # inside a repeat, each copy's number leads: 3 attention is the third time round
            lead = f"{b.get('copy', 1):>2} " if b["path"] in repeated else "   " if repeated else ""
            label = (lead + b["name"])[:name_w - 1]
            yy = y + 2 + i
            cv.put(yy, x + 1, label.ljust(name_w), COL["text"])
            cx = x + 1 + name_w
            for kind, cw in COLUMNS:
                v = b.get(kind)
                cv.put(yy, cx, num(v, kind).rjust(cw), colour_for(kind, v))
                cx += cw
            bad = b.get("bad") or 0
            cv.put(yy, cx + 2, "✗" if bad else "·", COL["bad"] if bad else COL["dim"])
        if len(blocks) > room:
            cv.put(y + h - 1, x + w - 22, f"↑↓ {self.scroll + 1}-{min(len(blocks), self.scroll + room)} of "
                   f"{len(blocks)}", COL["dim"])

    def keys_line(self) -> str:
        paused = self.state.get("status") == "paused"
        return (f"‹p› {'go on' if paused else 'pause'}  ‹x› stop  ‹k› save now  ‹↑↓› blocks  ‹Esc› back to the "
                f"stack  ‹?› what the numbers mean")


ABOUT = """The run's numbers

The loss: how surprised the model is by the next word, on average (lower is better). It starts near 10.8 for
50,304 words, which is guessing at random. The blue columns are each step's batch; the green dots are the checks,
on text it never learns from: if those stop falling while the blue keeps falling, it is learning its text by heart.

Its story: at each check it writes on from "Once upon a time". Watch it go from noise, to words, to sentences.

Every block, each copy of it (a block inside repeat 12 has twelve), on the latest watched step:
  size    how big what it gives is (the root of the mean of its squares)
  change  that, against how big what it took was. Inside a shortcut, how much it adds to the row: a block whose
          change stays near 0 is doing little; one near or above 1 is rewriting the row
  room    how far its biggest number is from fp16's ceiling (65504): amber under ×16, red under ×4. fp16 is all
          the V100 has, so a block that runs out of room gives inf, and then NaN
  learn   how big its gradients are, against its weights: how hard the loss is pulling on it
  step    how much Adam actually changed its weights this step, against the weights (around 1e-3 is usual)
  bad     ✗ if anything it gave was inf or NaN

p pauses (it keeps the card), x stops (it saves first; t on the stack carries on from there), k saves now."""
