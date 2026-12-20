#!/usr/bin/env python3
"""Checks Artificer (thaumaturge/artificer/) without a card.

    python tests/test_artificer.py

1. Stack files: read and written back unchanged; mistakes found with their lines; every change the screen makes
   (add, remove, copy, move in and out of groups, shortcut, repeat, ungroup, settings).
2. Block files described without running them (plugs, first line).
3. If PyTorch is here: the starter model checks out (123.6M weights), and each kind of mistake is found and put
   on the right block: plugs that don't fit, a missing setting, a block that changes the width, a mistake in a
   block's code (with its line), a block stuck in a loop is stopped.
4. The screen's keys, without a terminal: add from the library, a new block, move, shortcut, repeat, settings,
   remove, undo; editing a block and saving it; drawn as text.
5. Training (if PyTorch is here, on the CPU, on made-up word numbers): the settings and the learning rate's
   climb and fall; text turned into word numbers; the card picked by BitScryer's rules; a short run that learns,
   saves, checks, watches every block and carries on from where it stopped; a run started as a program of its own
   that pauses, goes on and stops when asked; a run whose program has gone; the run's screen drawn as text.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["ARTIFICER_AS_ROOT"] = "1"
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp()
os.environ["ARTIFICER_HOME"] = tempfile.mkdtemp()
os.environ["BITSCRYER_SETTINGS"] = os.devnull

from thaumaturge.artificer import check as C  # noqa: E402
from thaumaturge.artificer import screen as SC  # noqa: E402
from thaumaturge.artificer import stack as S  # noqa: E402
from thaumaturge.common.screen import TextCanvas  # noqa: E402

TORCH = importlib.util.find_spec("torch") is not None


def check(cond: bool, what: str) -> None:
    if not cond:
        raise AssertionError(what)
    print(f"ok  {what}")


STARTER = (SC.STARTERS / "tiny-story.stack").read_text()


def labels(st) -> list[str]:
    return ["  " * d + nd.label() for _, d, nd in S.rows(st)]


def test_stack() -> None:
    st = S.parse(STARTER)
    check(not st.errors and S.write(st) == STARTER, "the starter stack reads and is written back unchanged")
    check(st.settings == {"width": 768, "heads": 12, "vocab": 50304, "context": 512}, "settings at the top read")
    check(labels(st)[:4] == ["embed", "repeat ×12", "  add (shortcut)", "    norm"], "groups by indenting")
    bad = S.parse("width = 8\n\nembed\nrepeat x\n    norm\nadd\nnorm\n    out bad\n")
    lines = {ln for ln, _ in bad.errors}
    check({4, 6, 8} <= lines, f"mistakes found on their lines: {bad.errors}")

    st = S.parse("embed\nrepeat 2\n    add\n        norm\n        attention\nnorm\nout\n")
    p = S.insert(st, (0,), S.Node("block", name="norm"))
    check(p == (1,) and labels(st)[1] == "norm", "add after the chosen block")
    p = S.insert(st, (2,), S.Node("block", name="x"))
    check(p == (2, 0) and S.node(st, p).name == "x", "add on a group goes in at its top")
    S.remove(st, p)
    p = S.move(st, (1,), +1)                                   # norm next to the repeat: steps into it
    check(p == (1, 0) and S.node(st, p).name == "norm", "moving down into the group below")
    p = S.move(st, p, -1)                                      # at a group's top: steps out, above it
    check(p == (1,) and S.node(st, p).name == "norm", "moving up out of a group")
    p = S.move(st, (0,), -1)
    check(p == (0,), "the very top stays put")
    st2 = S.parse("a\nadd\n    b\nc\n")
    p = S.move(st2, (1, 0), +1)
    check(labels(st2) == ["a", "b", "c"] and p == (1,), "a group left empty goes away")
    p = S.wrap(st, (0,), "add")
    check(S.node(st, p).kind == "add" and S.node(st, p + (0,)).name == "embed", "put inside a shortcut")
    S.unwrap(st, p)
    check(S.node(st, (0,)).name == "embed", "the shortcut taken away again")
    p = S.wrap(st, (1,), "repeat", 3)
    check(S.node(st, p).count == 3, "repeat it 3 times")
    S.unwrap(st, p)
    p = S.duplicate(st, (0,))
    check(S.node(st, p).name == "embed" and len(st.nodes) == 6, "copy")
    nd = S.node(st, (0,))
    check(S.set_settings(nd, "heads=8 eps=1e-5") == [] and nd.settings == {"heads": 8, "eps": 1e-5},
          "a block's own settings")
    check(S.set_settings(nd, "heads=") == [] and nd.settings == {"eps": 1e-5}, "a setting taken away")
    check(S.set_settings(nd, "oops") != [], "a setting without = is refused")
    text = S.write(st)
    check(S.write(S.parse(text)) == text and "embed eps=1e-05" in text, "written with its settings, reads back")


def test_describe() -> None:
    d = SC.describe(C.LIBRARY / "attention.py")
    check(d["takes"] == "width" and d["gives"] == "width" and d["about"].startswith("Each word looks back"),
          "a block described without running it")
    names = [b["name"] for b in SC.available(Path(tempfile.mkdtemp()))]
    check("template" not in names and {"embed", "norm", "attention", "feed-forward", "out"} <= set(names),
          "the library offers every block but the template")


def model(text: str = STARTER) -> Path:
    folder = Path(tempfile.mkdtemp()) / "m"
    SC.new_model(folder)
    (folder / "m.stack").write_text(text)
    return folder


def test_check() -> None:
    if not TORCH:
        print("--  PyTorch isn't here: the checks that build a model are skipped")
        return
    folder = model()
    res = C.check(folder)
    check(res["ok"] and res["totals"]["weights"] == 123_587_328, "the starter model: 123.6M weights, fits")
    check(res["nodes"]["3"].get("shares") == "embed", "out uses the embedding's table")
    check(res["nodes"]["1.0.1"]["copies"] == 12 and res["nodes"]["1.0.1"]["shape"] == [1, 16, 768],
          "a repeated block: its copies and its shape")

    def problems(text, edit=None):
        f = model(text)
        if edit:
            edit(f)
        r = C.check(f)
        return [(p["path"], p["msg"], p.get("file"), p.get("line")) for p in r["problems"]]
    top = "width = 64\nheads = 4\nvocab = 100\n\n"
    got = problems(top + "embed\nout\nnorm\n")
    check(any(p == "2" and "takes width" in m for p, m, _, _ in got), "plugs that don't fit, on the block")
    got = problems("width = 64\nvocab = 100\n\nembed\nattention\nout\n")
    check(any(p == "1" and "needs heads" in m for p, m, _, _ in got), "a missing setting")

    def wider(f):
        b = f / "blocks" / "feed-forward.py"
        b.write_text(b.read_text().replace("wider * width, width,", "wider * width, width + 1,"))
    got = problems(top + "embed\nadd\n    feed-forward\nout\n", wider)
    check(any(p == "1.0" and "same shape" in m for p, m, _, _ in got), "a block that changes the width")

    def broken(f):
        b = f / "blocks" / "norm.py"
        b.write_text(b.read_text().replace("return (xf * rms)", "return (xf * nothing)"))
    got = problems(top + "embed\nnorm\nout\n", broken)
    check(any(p == "1" and fl == "norm.py" and ln and "nothing" in m for p, m, fl, ln in got),
          f"a mistake in a block's code, with its file and line: {got}")

    def syntax(f):
        (f / "blocks" / "norm.py").write_text("class (:\n")
    got = problems(top + "embed\nnorm\nout\n", syntax)
    check(any(fl == "norm.py" and ln == 1 for _, _, fl, ln in got), "a block that isn't Python, with its line")

    f = model(top + "embed\nslow\nout\n")
    (f / "blocks" / "slow.py").write_text((C.LIBRARY / "template.py").read_text().replace(
        "class NAME(", "class Slow(").replace("return self.layer(x)", "while True:\n            pass"))
    old = SC.CHECK_LIMIT
    SC.CHECK_LIMIT = 5
    res = SC.run_check(f)
    SC.CHECK_LIMIT = old
    check(not res["ok"] and "stopped" in res["problems"][0]["msg"], "a block stuck in a loop is stopped")


def test_screen() -> None:
    folder = model("width = 64\nheads = 4\nvocab = 100\n\nembed\nnorm\nout\n")
    (folder / "blocks" / "feed-forward.py").unlink()
    app = SC.App(folder, check_now=TORCH)
    app.wait()
    check(app.editing and app.editing.name == "embed.py", "opens on the first block's code")
    app.key("a")
    names = [c["name"] for c in app.choices]
    i = names.index("feed-forward")
    check(app.choices[i]["where"] == "library", "a block not in the model yet comes from the library")
    for _ in range(i):
        app.key(SC.curses.KEY_DOWN)
    app.key("\n")
    check((folder / "blocks" / "feed-forward.py").exists() and "feed-forward" in labels(app.st)[1],
          "added after the chosen block, its file copied in")
    app.key("g")
    check(labels(app.st)[1:3] == ["add (shortcut)", "  feed-forward"], "g puts it inside a shortcut")
    app.key("r")
    for ch in "\x7f3\n":
        app.key(ch)
    check(app.st.nodes[1].kind == "repeat" and app.st.nodes[1].count == 3, "r repeats it, asking how many times")
    app.key("z")
    check(app.st.nodes[1].kind == "add", "z undoes")
    app.key("]")
    check(labels(app.st)[1:3] == ["norm", "add (shortcut)"], "] moves it down")
    app.key("[")
    app.sel = 0
    app.key("=")
    for ch in "x=2\n":
        app.key(ch)
    check(app.st.nodes[0].settings == {"x": 2} and "embed x=2" in (folder / "m.stack").read_text(),
          "= sets a block's own settings, written to the stack file")
    app.key("d")
    app.key("y")
    check(labels(app.st)[0] == "add (shortcut)", "d removes, after y")
    app.key("z")
    app.key("z")
    check(labels(app.st)[0] == "embed" and not app.st.nodes[0].settings, "undo, twice")
    app.key("n")
    for ch in "my-norm\n":
        app.key(ch)
    f = folder / "blocks" / "my-norm.py"
    check(f.exists() and "class MyNorm(Block)" in f.read_text() and app.focus == "code" and app.editing == f,
          "n makes a block from the template and opens it")
    app.key("#")
    app.key("\x13")
    check(f.read_text().startswith("#") and not app.editor.dirty, "Ctrl-S saves the block")
    app.key("\x1b")
    check(app.focus == "stack", "Esc goes back to the stack")
    app.wait()
    cv = TextCanvas(30, 130)
    app.draw(cv)
    text = cv.text()
    check("the stack · m.stack" in text and "my-norm" in text and "blocks/my-norm.py" in text,
          "drawn as text: the stack and the code")
    if TORCH:
        # the "#" typed above made the first line (the import) a comment: the check finds it, in my-norm.py
        check("✗ 1 problem" in text.split("\n")[0] and "my-norm.py" in app.problems()[0]["msg"],
              f"the check's verdict on top, and the problem in the stack's pane: {app.problems()}")
    app.key("?")
    cv = TextCanvas(40, 130)
    app.draw(cv)
    check("is a shortcut" in cv.text(), "? shows the help")
    check(app.key("\x11") is False, "Ctrl-Q quits")
    shutil.rmtree(folder.parent, ignore_errors=True)


TINY = """# a tiny model, to train on the CPU in the tests
width = 32
heads = 4
vocab = 50304
context = 16
steps = 12
warmup = 2
check_every = 6
watch_every = 3
batch = 4
micro = 2
data = made-up

embed
repeat 2
    add
        norm
        attention
    add
        norm
        feed-forward
norm
out
"""


def tiny_model(where: Path) -> Path:
    import numpy as np
    from thaumaturge.artificer import data as D
    folder = SC.new_model(where / "tiny")
    (folder / "tiny.stack").write_text(TINY)
    d = D.root() / "made-up"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "valid"):                       # a pattern it can learn: counting up from a random start
        starts = rng.integers(0, 400, size=200)
        np.concatenate([np.arange(a, a + 50) for a in starts]).astype(np.uint16).tofile(d / f"{split}.bin")
    return folder


def wait_for(fn, limit: float = 120) -> bool:
    import time
    t0 = time.time()
    while time.time() - t0 < limit:
        if fn():
            return True
        time.sleep(0.2)
    return False


def test_train() -> None:
    import json
    from thaumaturge.artificer import data as D
    from thaumaturge.artificer import runs as R
    from thaumaturge.bitscryer import cards
    if TORCH:
        from thaumaturge.artificer import train as T
        s = T.settings(S.parse("steps = 100\nbatch = 8\nmicro = 3\nlr = 0.001\nwarmup = 10\n"))
        check(s["steps"] == 100 and s["micro"] == 1 and s["data"] == "tinystories", "settings: the stack's, else "
              "the usual; micro made to divide the batch")
        lrs = [T.lr_at(i, s) for i in range(100)]
        check(lrs[0] < lrs[9] and abs(lrs[9] - 0.001) < 1e-9 and abs(lrs[99] - 1e-4) < 2e-6 and lrs[50] < lrs[10],
              "lr climbs over warmup, then eases down to a tenth")

    class Words:                                            # a stand-in tokenizer: a number for each letter
        def encode_batch(self, texts, add_special_tokens=False):
            return [type("E", (), {"ids": [ord(c) for c in t]})() for t in texts]
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "mine.txt"
        src.write_text("ab<|endoftext|>\ncd\n<|endoftext|>e")
        got = list(D.stories(src))
        check(got == ["ab", "cd", "e"], f"stories split at <|endoftext|>: {got}")
        dst = Path(t) / "train.bin"
        n = D.numbers(got, {"train": dst}, Words())
        import numpy as np
        ids = np.fromfile(dst, dtype=np.uint16).tolist()
        check(n == {"train": 8} and ids == [D.EOT, 97, 98, D.EOT, 99, 100, D.EOT, 101], "word numbers, each story "
              "led by <|endoftext|>")
        check(D.ready(Path(t)) != "" and "valid.bin" in D.ready(Path(t)), "a folder without valid.bin isn't ready")

    # the card: BitScryer's rules, tensor cores first, then free memory, and never one that's refused
    smi = ("0, GPU-kept, Tesla V100-PCIE-32GB, 32768, 1000, 7.0\n1, GPU-spare, Tesla V100-PCIE-16GB, 16384, 0, 7.0\n"
           "2, GPU-small, NVIDIA T1000 8GB, 8192, 0, 7.5\n")
    old = cards.read_cards, cards.World.read
    try:
        cards.read_cards = lambda run=None: cards.parse_cards(smi)
        cards.World.read = classmethod(lambda cls, settings=None, run=None: cards.World(
            never=[{"card": "GPU-kept", "why": "kept for other work"}]))
        pick, notes = R.pick_card()
        check(pick.uuid == "GPU-spare" and any("kept for other work" in n for n in notes),
              "the free V100 picked; the kept card never")
        pick, notes = R.pick_card(need_bytes=20e9)
        check(pick is None and any("needs about 20.0 GB" in n for n in notes), "no card with room: none picked")
        pick, _ = R.pick_card("0")
        check(pick is None, "asking for the kept card by number still gets nothing")
        pick, _ = R.pick_card("2")
        check(pick.uuid == "GPU-small", "asking for a free card gets it")
    finally:
        cards.read_cards, cards.World.read = old

    if not TORCH:
        print("--  no PyTorch here: training skipped")
        return
    with tempfile.TemporaryDirectory() as t:
        folder = tiny_model(Path(t))
        rc = T.main([str(folder), "--steps", "6"])
        run = folder / "runs" / "run-1"
        st = json.loads((run / "state.json").read_text())
        check(rc == 0 and st["status"] == "done" and st["step"] == 6, "a short run on the CPU: done")
        check((run / "model" / "tiny.stack").exists() and (run / "model" / "blocks" / "attention.py").exists(),
              "the model as it was is kept with the run")
        checks = R.read_lines(run / "checks.jsonl")
        check([c["step"] for c in checks] == [0, 6] and checks[-1]["valid"] < checks[0]["valid"],
              f"checked at the start and at step 6, and it learned: {[round(c['valid'], 3) for c in checks]}")
        watch = json.loads((run / "watch.json").read_text())
        names = [(b["name"], b["copy"]) for b in watch["blocks"]]
        check(len(names) == 11 and names[1] == ("norm", 1) and ("attention", 2) in names and names[-1][0] == "out",
              "every block watched, each copy of it, in the order words go through them")
        att = next(b for b in watch["blocks"] if b["name"] == "attention")
        check(all(k in att for k in ("size", "change", "room", "learn", "step", "bad")) and att["bad"] == 0,
              f"a block's numbers: {sorted(att)}")
        rc = T.main([str(folder), "--run", "run-1", "--steps", "12"])
        st = json.loads((run / "state.json").read_text())
        check(rc == 0 and st["carried_on"] and st["step"] == 12 and len(R.read_lines(run / "checks.jsonl")) == 3,
              "carried on from step 6 to 12 (one more check, not another start)")
        (folder / "blocks" / "attention.py").write_text("raise ValueError('changed after the run')\n")
        rc = T.main([str(folder), "--run", "run-1", "--steps", "13"])
        check(rc == 0, "a run uses its own copy of the blocks: changing the model after doesn't break it")

        # started as a program of its own, as the screen starts it; asked to pause, go on and stop
        (folder / "blocks" / "attention.py").write_text((C.LIBRARY / "attention.py").read_text())
        (folder / "tiny.stack").write_text(TINY.replace("steps = 12", "steps = 100000"))
        fake = cards.Card(0, "", "a stand-in card", 16384, 0, (7, 0))
        old_pick = R.pick_card
        R.pick_card = lambda want=None, need_bytes=0: (fake, ["a stand-in card: free"])
        try:
            run2, said = R.start(folder)
            check(run2 is not None and run2.name == "run-2" and "started" in said, said)
            check(wait_for(lambda: R.status(run2).get("step", 0) >= 3), "it trains in a program of its own")
            again, said = R.start(folder)
            check(again is None and "one run at a time" in said, "one run at a time for a model")
            R.ask(run2, "pause")
            check(wait_for(lambda: R.status(run2)["status"] == "paused"), "paused when asked")
            at = R.status(run2)["step"]
            import time
            time.sleep(1.5)
            check(R.status(run2)["step"] == at, "and it stays where it was while paused")
            R.ask(run2, "go")
            check(wait_for(lambda: R.status(run2).get("step", 0) > at), "goes on when asked")
            R.ask(run2, "stop")
            check(wait_for(lambda: R.status(run2)["status"] == "stopped"), "stops when asked, and says why: "
                  + str(R.status(run2).get("reason")))
            check((run2 / "last.pt").exists(), "saved before stopping")
        finally:
            R.pick_card = old_pick
        st = json.loads((run2 / "state.json").read_text())
        st.update(status="running", pid=2 ** 22 + 12345, updated=0)
        (run2 / "state.json").write_text(json.dumps(st))
        check(R.status(run2)["status"] == "gone", "a run whose program has gone says so")
        check([r["name"] for r in R.all_runs(folder)] == ["run-1", "run-2"] and R.live_run(folder) is None,
              "the runs listed; none live")

        app = SC.App(folder)
        app.wait()
        app.key("w")
        check(app.view == "run" and app.runview.run.name == "run-2", "w shows the latest run")
        for size in ((150, 45), (90, 40)):
            cv = TextCanvas(size[1], size[0])
            app.draw(cv)
            text = cv.text()
            check("training · run-2" in text and "every block" in text and " 2 attention" in text and
                  "the loss" in text, f"the run drawn at {size[0]}x{size[1]}")
        app.key("?")
        cv = TextCanvas(45, 150)
        app.draw(cv)
        check("fp16's ceiling" in cv.text(), "? says what the numbers mean")
        app.key("\x1b")
        app.key("\x1b")
        check(app.view == "build", "Esc back to the stack")
        app.key("t")
        check(app.prompt and app.prompt[0].startswith("carry on run-2"), "t offers to carry on a stopped run")
        app.key("\x1b")


if __name__ == "__main__":
    test_stack()
    test_describe()
    test_check()
    test_screen()
    test_train()
    print("all good")
