"""Training a model on a card: a program of its own, started by the screen (t) or by `artificer train`.

    artificer train FOLDER [--steps N] [--card GPU] [--run NAME]     a new run (or carry on with NAME's)
    artificer runs FOLDER                                             the model's runs, and where each one is

A run lives in the model's runs/NAME/ folder:

    model/        the stack and blocks as they were when the run began: changing the model while it trains, or
                  after, never changes the run (a new run uses the new blocks)
    state.json    where it is: running, paused, stopped, done or failed, the step, the card, words a second
    log.jsonl     one line every few steps: the loss, how fast it learns (lr), the fp16 loss scale
    watch.json    every block's latest numbers (see below), every watch_every steps
    checks.jsonl  every check_every steps: the loss on text it never learns from, and a story it writes
    last.pt       everything to carry on from: the weights, Adam's averages, the step (saved at every check)
    best.pt       the weights with the lowest checked loss so far
    ask.json      what the screen asks of it: pause, go on, stop, save now (it reads it and takes it away)

Every block's numbers, for each copy (a block inside `repeat 12` has twelve):

    size    how big what it gives is (the root of the mean of its squares)
    change  how big what it gives is, against what it took: a block in a shortcut adds this much to the row
    room    how far its biggest number is from fp16's ceiling (65504): under ×16 it's getting close
    learn   how big its weights' gradients are, against the weights
    step    how much one step of Adam changed its weights, against the weights
    bad     inf or NaN in what it gave

The settings it uses are at the top of the stack (`steps = 2000`), else these: steps 2000, lr 6e-4 (the most it
learns at once; it climbs to it over `warmup` steps and eases down to a tenth by the end), batch 8 stories of
`context` words each step, micro (how many of them go through at once; fewer use less card memory and give the same
result) = batch, check_every 250, watch_every 25, data tinystories, weight_decay 0.1, seed 0.

It runs in fp16 with fp32 master weights (autocast and a loss scale), which the V100 needs: it has no bf16. It
only uses a card that BitScryer's rules allow (thaumaturge/bitscryer/settings.py), and checks again every
twenty seconds: when a card it was lent is wanted back, it saves and stops.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import check as C
from . import data as D
from . import stack as S

DEFAULTS = {"steps": 2000, "lr": 6e-4, "warmup": 100, "batch": 8, "micro": 0, "context": 512,
            "check_every": 250, "watch_every": 25, "data": "tinystories", "weight_decay": 0.1, "seed": 0}
LOG_EVERY = 5                          # steps between log lines
STATE_EVERY = 2.0                      # seconds between state.json writes
RULES_EVERY = 20.0                     # seconds between checks that the card is still ours to use
VALID_BATCHES = 20                     # micro-batches the check's loss is worked out on
STORY_WORDS = 120
STORY_START = "Once upon a time"
FP16_MAX = 65504.0
NAN_LIMIT = 25                         # steps in a row with inf/NaN before it gives up


def settings(st: S.Stack) -> dict:
    s = dict(DEFAULTS)
    for k in DEFAULTS:
        if k in st.settings:
            s[k] = st.settings[k]
    for k in ("steps", "warmup", "batch", "micro", "context", "check_every", "watch_every", "seed"):
        s[k] = int(s[k])
    for k in ("lr", "weight_decay"):
        s[k] = float(s[k])
    s["micro"] = s["micro"] if 0 < s["micro"] <= s["batch"] else s["batch"]
    if s["batch"] % s["micro"]:
        s["micro"] = math.gcd(s["batch"], s["micro"])
    return s


def lr_at(step: int, s: dict) -> float:
    if step < s["warmup"]:
        return s["lr"] * (step + 1) / max(1, s["warmup"])
    p = (step - s["warmup"]) / max(1, s["steps"] - s["warmup"])
    return s["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def snapshot(folder: Path, run: Path) -> Path:
    """The model's stack and blocks, copied into the run."""
    stack_path, blocks = C.where(folder)
    dst = run / "model"
    (dst / "blocks").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(stack_path, dst / stack_path.name)
    for f in blocks.glob("*.py"):
        shutil.copyfile(f, dst / "blocks" / f.name)
    return dst


def assemble(folder: Path):
    """The model from a folder, as the check builds it: (stack, top-level modules, block copies by path)."""
    res = C.check(folder)
    if not res["ok"]:
        raise SystemExit("The model doesn't check out:\n" + C.report(res))
    stack_path, blocks = C.where(folder)
    st = S.parse(stack_path.read_text())
    classes = {}
    for _, _, nd in S.rows(st):
        if nd.kind == "block" and nd.name not in classes:
            classes[nd.name] = C.load_class(C.block_file(blocks, nd.name))
    top, made, copies, problems = C.build(st, classes, blocks)
    if problems:
        raise SystemExit("The model doesn't check out: " + "; ".join(p.msg for p in problems))
    return st, list(top), copies


def through(mods, x):
    """The modules in order; a shortcut adds what its blocks make to what went in (as check.run, without its
    bookkeeping)."""
    for m in mods:
        inner = getattr(m, "inner", None)
        x = x + through(inner, x) if inner is not None else m(x)
    return x


def watched(top) -> list:
    """Every block module (each copy), in the order words go through them, with a label for the screen."""
    out, seen = [], {}
    for m in C.top_modules(top):
        if getattr(m, "inner", None) is not None:
            continue
        path, name = m._artificer
        seen[path] = seen.get(path, 0) + 1
        out.append((m, C.key(path), name, seen[path]))
    return out


class Watch:
    """Every block's numbers on the steps that are watched (forward hooks, the gradients after unscaling, and the
    weights before and after Adam's step)."""

    def __init__(self, blocks: list):
        self.blocks = blocks
        self.on = False
        self.found: dict[int, dict] = {}
        self.before: dict[int, list] = {}
        for i, (m, *_rest) in enumerate(blocks):
            m.register_forward_hook(self.hook(i))

    def hook(self, i):
        def f(mod, args, out):
            if not self.on:
                return
            import torch
            with torch.no_grad():
                y = out.detach()
                d = self.found.setdefault(i, {})
                if not torch.is_floating_point(y):
                    return
                yf = y.float()
                finite = torch.isfinite(yf)
                d["bad"] = int((~finite).sum().item())
                yf = torch.where(finite, yf, torch.zeros_like(yf))
                d["size"] = yf.pow(2).mean().sqrt().item()
                top = yf.abs().max().item()
                d["room"] = FP16_MAX / top if top > 0 else None
                x = args[0] if args else None
                if x is not None and torch.is_floating_point(x):
                    xs = x.detach().float().pow(2).mean().sqrt().item()
                    d["change"] = d["size"] / xs if xs > 0 else None
        return f

    def own(self, m):
        return [p for p in m.parameters(recurse=True) if p.requires_grad]

    def grads(self) -> None:
        for i, (m, *_rest) in enumerate(self.blocks):
            ps = [p for p in self.own(m) if p.grad is not None]
            if not ps:
                continue
            g = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ps))
            w = math.sqrt(sum(float(p.detach().float().pow(2).sum()) for p in ps))
            self.found.setdefault(i, {})["learn"] = g / w if w > 0 else None
            self.before[i] = [p.detach().clone() for p in ps]

    def steps(self) -> None:
        for i, (m, *_rest) in enumerate(self.blocks):
            old = self.before.get(i)
            if not old:
                continue
            ps = [p for p in self.own(m) if p.grad is not None]
            dw = math.sqrt(sum(float((p.detach() - o).float().pow(2).sum()) for p, o in zip(ps, old)))
            w = math.sqrt(sum(float(o.float().pow(2).sum()) for o in old))
            self.found.setdefault(i, {})["step"] = dw / w if w > 0 else None
        self.before.clear()

    def rows(self) -> list[dict]:
        out = []
        for i, (m, k, name, copy) in enumerate(self.blocks):
            out.append({"path": k, "name": name, "copy": copy, **self.found.get(i, {})})
        return out


class Trainer:
    def __init__(self, folder: Path, run: Path, steps: int | None = None, card_uuid: str = ""):
        import torch
        self.torch = torch
        self.folder, self.run = folder, run
        self.model_dir = run / "model"
        self.st, top, self.copies = assemble(self.model_dir)
        self.s = settings(self.st)
        if steps:
            self.s["steps"] = steps
        self.card_uuid = card_uuid
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        torch.manual_seed(self.s["seed"])
        self.top = torch.nn.ModuleList(top).to(self.device)
        self.blocks = watched(top)
        self.watch = Watch(self.blocks)
        decay = [p for p in self.top.parameters() if p.dim() >= 2]
        rest = [p for p in self.top.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.s["weight_decay"]},
                                      {"params": rest, "weight_decay": 0.0}],
                                     lr=self.s["lr"], betas=(0.9, 0.95), fused=self.cuda)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.cuda)
        self.step = 0
        self.best = float("inf")
        self.state = {"status": "starting", "step": 0, "steps": self.s["steps"], "pid": os.getpid(),
                      "card": card_uuid, "card_name": torch.cuda.get_device_name(0) if self.cuda else "the CPU",
                      "started": time.time(), "settings": self.s}
        self.data = D.folder_for(self.s["data"])
        missing = D.ready(self.data)
        if missing:
            raise SystemExit(f"No text to learn from: {missing}. `artificer data {self.s['data']}` makes it.")
        self.train_ids = np.memmap(self.data / "train.bin", dtype=np.uint16, mode="r")
        self.valid_ids = np.memmap(self.data / "valid.bin", dtype=np.uint16, mode="r")
        need = self.s["context"] + 1
        if len(self.train_ids) <= need or len(self.valid_ids) <= need:
            raise SystemExit(f"{self.data}: too little text for {self.s['context']} words at a time")
        vocab = int(self.st.settings.get("vocab", 0) or 0)
        if vocab and vocab < D.EOT + 1:
            raise SystemExit(f"vocab = {vocab}, but GPT-2's tokenizer has {D.EOT + 1} pieces: vocab must be at least "
                             f"that (50304 is usual)")
        self.stop_asked = ""
        self.paused = False
        self.last_state = 0.0
        self.last_rules = time.time()
        self.t_words, self.t0 = 0, time.time()
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGINT, self.on_signal)

    def on_signal(self, *_):
        self.stop_asked = "asked to stop"

    # -- text

    def batch(self, ids: np.ndarray, rng: np.random.Generator, n: int):
        T = self.s["context"]
        starts = rng.integers(0, len(ids) - T - 1, size=n)
        rows = np.stack([np.asarray(ids[i:i + T + 1], dtype=np.int64) for i in starts])
        t = self.torch.from_numpy(rows)
        if self.cuda:
            t = t.pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]

    def loss(self, x, y):
        torch = self.torch
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.cuda):
            logits = through(list(self.top), x)
        return torch.nn.functional.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.reshape(-1))

    # -- saving

    def save(self, name: str = "last.pt") -> None:
        torch = self.torch
        tmp = self.run / (name + ".saving")
        torch.save({"model": self.top.state_dict(), "opt": self.opt.state_dict(),
                    "scaler": self.scaler.state_dict(), "step": self.step, "best": self.best,
                    "settings": self.s}, tmp)
        tmp.replace(self.run / name)

    def load(self) -> bool:
        path = self.run / "last.pt"
        if not path.exists():
            return False
        ck = self.torch.load(path, map_location=self.device, weights_only=False)
        self.top.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.scaler.load_state_dict(ck["scaler"])
        self.step, self.best = ck["step"], ck.get("best", float("inf"))
        return True

    # -- telling the screen

    def put_state(self, status: str | None = None, force: bool = False, **more) -> None:
        if status:
            self.state["status"] = status
        self.state.update(more)
        self.state["step"] = self.step
        self.state["steps"] = self.s["steps"]
        if not force and time.time() - self.last_state < STATE_EVERY:
            return
        self.last_state = time.time()
        if self.cuda:
            self.state["card_memory"] = self.torch.cuda.max_memory_allocated()
        self.state["updated"] = time.time()
        write_json(self.run / "state.json", self.state)

    def log(self, line: dict) -> None:
        with open(self.run / "log.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    def asked(self) -> None:
        p = self.run / "ask.json"
        try:
            ask = json.loads(p.read_text()).get("ask", "")
            p.unlink()
        except (OSError, ValueError):
            return
        if ask == "stop":
            self.stop_asked = "you stopped it"
        elif ask == "pause":
            self.paused = True
            self.put_state("paused", force=True)
        elif ask == "go":
            self.paused = False
            self.put_state("running", force=True)
        elif ask == "save":
            self.save()
            self.put_state(force=True, saved=time.time())

    def card_wanted(self) -> str:
        """Why the card should be given back now ("" if it needn't): BitScryer's rules, read again."""
        if not self.card_uuid:
            return ""
        try:
            from ..bitscryer import cards
            world = cards.World.read()
            card = next((c for c in cards.read_cards() if c.uuid == self.card_uuid), None)
        except Exception:  # noqa: BLE001 (the rules couldn't be read: carry on, as when it started)
            return ""
        if card is None:
            return ""
        card.others = []                       # others may share it; only "never" and "busy" send it back
        return cards.why_not(card, world)

    # -- the checks: text it never learns from, and a story

    def evaluate(self) -> float:
        torch = self.torch
        rng = np.random.default_rng(1234)
        total = 0.0
        self.top.eval()
        with torch.no_grad():
            for _ in range(VALID_BATCHES):
                x, y = self.batch(self.valid_ids, rng, self.s["micro"])
                total += float(self.loss(x, y))
        self.top.train()
        return total / VALID_BATCHES

    def story(self) -> str:
        torch = self.torch
        if not D.tokenizer_file().exists():               # made by `artificer data`; never fetched mid-run
            return ""
        try:
            ids = [D.EOT] + D.encode(STORY_START)
        except BaseException:  # noqa: BLE001 (no tokenizer file: the story is left out)
            return ""
        g = torch.Generator(device=self.device).manual_seed(self.step)
        x = torch.tensor([ids], device=self.device)
        self.top.eval()
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.cuda):
            for _ in range(STORY_WORDS):
                logits = through(list(self.top), x[:, -self.s["context"]:])[0, -1].float() / 0.8
                top = torch.topk(logits, 40)
                pick = top.indices[torch.multinomial(torch.softmax(top.values, -1), 1, generator=g)]
                if int(pick) == D.EOT:
                    break
                x = torch.cat([x, pick.view(1, 1)], dim=1)
        self.top.train()
        try:
            return D.decode(x[0, 1:].tolist())
        except BaseException:  # noqa: BLE001
            return ""

    def checkpoint(self) -> None:
        self.put_state("checking", force=True)
        vl = self.evaluate()
        better = vl < self.best
        if better:
            self.best = vl
            self.save("best.pt")
        self.save()
        line = {"step": self.step, "valid": vl, "best": better, "story": self.story(), "time": time.time()}
        with open(self.run / "checks.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        self.put_state("paused" if self.paused else "running", force=True, valid=vl, best_valid=self.best)

    # -- the loop

    def train(self) -> None:
        torch = self.torch
        s = self.s
        carried = self.load()
        self.put_state("running", force=True, carried_on=carried)
        rng = np.random.default_rng(s["seed"] * 1_000_003 + self.step)
        accum = s["batch"] // s["micro"]
        words_per_step = s["batch"] * s["context"]
        bad_in_row = 0
        if self.step == 0:
            self.checkpoint()                              # where it starts: the loss before learning anything
        while self.step < s["steps"]:
            self.asked()
            if time.time() - self.last_rules > RULES_EVERY:
                self.last_rules = time.time()
                why = self.card_wanted()
                if why:
                    self.save()
                    self.put_state("stopped", force=True, reason=f"the card is wanted back: {why}")
                    return
            if self.stop_asked:
                self.save()
                self.put_state("stopped", force=True, reason=self.stop_asked)
                return
            if self.paused:
                time.sleep(0.5)
                self.put_state()
                continue
            watching = self.step % s["watch_every"] == 0
            if watching:
                self.watch.found.clear()
            for g in self.opt.param_groups:
                g["lr"] = lr_at(self.step, s)
            self.opt.zero_grad(set_to_none=True)
            total = 0.0
            for a in range(accum):
                x, y = self.batch(self.train_ids, rng, s["micro"])
                self.watch.on = watching and a == 0
                loss = self.loss(x, y)
                self.scaler.scale(loss / accum).backward()
                total += float(loss.detach()) / accum
            self.watch.on = False
            self.scaler.unscale_(self.opt)
            norm = float(torch.nn.utils.clip_grad_norm_(self.top.parameters(), 1.0))
            if watching:
                self.watch.grads()
            scale = self.scaler.get_scale() if self.cuda else 1.0
            self.scaler.step(self.opt)
            self.scaler.update()
            skipped = self.cuda and self.scaler.get_scale() < scale
            if watching:
                self.watch.steps()
                write_json(self.run / "watch.json", {"step": self.step, "blocks": self.watch.rows(),
                                                     "time": time.time()})
            self.step += 1
            self.t_words += words_per_step
            if not math.isfinite(total) or not math.isfinite(norm):
                bad_in_row += 1
                if bad_in_row >= NAN_LIMIT:
                    self.save()
                    self.put_state("failed", force=True, reason=f"inf or NaN in the loss {NAN_LIMIT} steps in a row: "
                                   f"the watch (which block went bad first) and a lower lr may say why")
                    return
            else:
                bad_in_row = 0
            elapsed = time.time() - self.t0
            if self.step % LOG_EVERY == 0 or self.step == 1:
                self.log({"step": self.step, "loss": total, "lr": lr_at(self.step - 1, s), "norm": norm,
                          "scale": self.scaler.get_scale() if self.cuda else None, "skipped": skipped,
                          "words_s": self.t_words / max(1e-6, elapsed), "time": time.time()})
            self.put_state("running", loss=total, words_s=self.t_words / max(1e-6, elapsed),
                           left_s=(s["steps"] - self.step) * elapsed / max(1, self.t_words / words_per_step))
            if self.step % s["check_every"] == 0 or self.step == s["steps"]:
                self.checkpoint()
        self.put_state("done", force=True, reason="all its steps")


def new_run_name(runs: Path) -> str:
    n = 1
    while (runs / f"run-{n}").exists():
        n += 1
    return f"run-{n}"


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="artificer train", description="Train a model (normally started by the "
                                 "screen, or by `artificer train`, which picks the card).")
    ap.add_argument("folder")
    ap.add_argument("--run", help="the run's name; an existing run carries on from where it stopped")
    ap.add_argument("--steps", type=int, help="how many steps in all (else the stack's steps)")
    ap.add_argument("--card-uuid", default="", help="the card it was given (set by whoever started it)")
    a = ap.parse_args(argv)
    folder = Path(a.folder).expanduser().resolve()
    runs = folder / "runs"
    name = a.run or new_run_name(runs)
    run = runs / name
    fresh = not (run / "model").exists()
    run.mkdir(parents=True, exist_ok=True)
    if fresh:
        snapshot(folder, run)
    tr = None
    try:
        tr = Trainer(folder, run, a.steps, a.card_uuid)
        tr.train()
        return 0
    except SystemExit as e:
        write_json(run / "state.json", {"status": "failed", "reason": str(e), "step": tr.step if tr else 0,
                                        "updated": time.time(), "pid": os.getpid()})
        print(e, file=sys.stderr)
        return 1
    except BaseException as e:  # noqa: BLE001 (said in state.json, so the screen can show it)
        oom = "OutOfMemory" in type(e).__name__ or "out of memory" in str(e)
        why = (f"the card ran out of memory: a smaller `micro` at the top of the stack (now "
               f"{tr.s['micro'] if tr else '?'}) uses less, and gives the same result") if oom else \
            f"{type(e).__name__}: {e}"
        file, line = C.blame(e, run / "model" / "blocks")
        if tr is not None:
            try:
                tr.save()
            except BaseException:  # noqa: BLE001
                pass
        write_json(run / "state.json", {**(tr.state if tr else {}), "status": "failed", "reason": why,
                                        "file": file, "line": line, "step": tr.step if tr else 0,
                                        "updated": time.time(), "pid": os.getpid()})
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
