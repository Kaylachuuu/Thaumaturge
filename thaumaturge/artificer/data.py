"""The text a model learns from, turned into word numbers once, so training only reads numbers.

    artificer data tinystories          download TinyStories (about 2.2 GB) and turn it into word numbers
    artificer data FILE.txt [NAME]      your own text: stories or pages separated by <|endoftext|> lines

Each set of text becomes a folder in ~/artificer/data/ (ARTIFICER_DATA): train.bin and valid.bin, the word numbers
one after another as 2-byte numbers, every story led by <|endoftext|> (50256), and words.json, which says which
tokenizer made them. A stack picks its text with `data = tinystories` at the top (a name here, or a folder's
whole path). A folder made elsewhere in the same format (GPT-2's tokenizer, uint16) works too.

The tokenizer is GPT-2's (50,257 pieces), so a stack's vocab is 50304 (rounded up to a multiple of 64, which suits
the cards). It is fetched once into the data folder.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

EOT = 50256
TOKENIZER_URL = "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json"
SETS = {
    "tinystories": {
        "about": "TinyStories: short stories in simple words, written by GPT-4 (roneneldan/TinyStories)",
        "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    },
}
VALID_EVERY = 100                      # your own text: one story in this many is kept aside to check on


def root() -> Path:
    named = os.environ.get("ARTIFICER_DATA")
    if named:
        return Path(named).expanduser()
    base = Path(os.environ.get("ARTIFICER_HOME") or Path.home() / "artificer")
    return base / "data"


def folder_for(name: str) -> Path:
    """Where a stack's `data = ...` points: a whole path as it is, otherwise a folder in the data root."""
    p = Path(str(name)).expanduser()
    return p if p.is_absolute() else root() / str(name)


def ready(folder: Path) -> str:
    """"" if the folder has what training needs, otherwise what's missing, in a line."""
    missing = [f for f in ("train.bin", "valid.bin") if not (folder / f).exists()]
    if missing:
        return f"{folder} has no {' or '.join(missing)}"
    return ""


def fetch(url: str, dst: Path, say=print) -> None:
    """A file from the web, to dst, with progress; a partial file is picked up where it stopped."""
    part = dst.with_name(dst.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "artificer"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:               # the server started again from the beginning
            have = 0
        total = have + int(r.headers.get("Content-Length") or 0)
        t0, shown = time.time(), 0.0
        with open(part, "ab" if have else "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                have += len(chunk)
                if time.time() - shown > 2:
                    shown = time.time()
                    pct = f" ({have / total:.0%})" if total else ""
                    say(f"  {dst.name}: {have / 1e6:.0f} MB{pct}, {have / 1e6 / max(1e-3, time.time() - t0):.1f} MB/s")
    part.replace(dst)


def tokenizer_file() -> Path:
    return root() / "gpt2-tokenizer.json"


def tokenizer(folder: Path, say=print):
    """GPT-2's tokenizer (the `tokenizers` library), its file fetched into the data root once."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit("The tokenizers library isn't installed for this Python (install.sh puts it in).")
    path = tokenizer_file()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        say("Fetching GPT-2's tokenizer...")
        fetch(TOKENIZER_URL, path, say)
    return Tokenizer.from_file(str(path))


def stories(path: Path):
    """The stories in a text file separated by <|endoftext|>, one at a time, stripped."""
    buf: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            while "<|endoftext|>" in line:
                head, _, line = line.partition("<|endoftext|>")
                buf.append(head)
                text = "".join(buf).strip()
                if text:
                    yield text
                buf = []
            buf.append(line)
    text = "".join(buf).strip()
    if text:
        yield text


def numbers(texts, dsts: dict, tok, pick=None, say=print, batch: int = 2048) -> dict:
    """Texts to word numbers, each led by <|endoftext|>, written to dsts[split] (.bin, uint16). `pick(i)` says which
    split the i-th text goes to (all to the only one if not given). Returns how many words each got."""
    outs = {k: open(v.with_name(v.name + ".part"), "wb") for k, v in dsts.items()}
    counts = {k: 0 for k in dsts}
    only = next(iter(dsts)) if len(dsts) == 1 else None
    pending: list[tuple[str, str]] = []
    t0, shown, n = time.time(), 0.0, 0

    def flush():
        enc = tok.encode_batch([t for _, t in pending], add_special_tokens=False)
        for (split, _), e in zip(pending, enc):
            ids = np.array([EOT, *e.ids], dtype=np.uint16)
            outs[split].write(ids.tobytes())
            counts[split] += len(ids)
        pending.clear()

    for i, text in enumerate(texts):
        pending.append((only or pick(i), text))
        n += 1
        if len(pending) >= batch:
            flush()
            if time.time() - shown > 5:
                shown = time.time()
                say(f"  {n:,} stories, {sum(counts.values()) / 1e6:.0f}M words, {time.time() - t0:.0f} s")
    if pending:
        flush()
    for k, f in outs.items():
        f.close()
        dsts[k].with_name(dsts[k].name + ".part").replace(dsts[k])
    return counts


def write_about(folder: Path, about: str, counts: dict) -> None:
    (folder / "words.json").write_text(json.dumps(
        {"about": about, "tokenizer": "gpt2", "vocab": 50257, "dtype": "uint16", "eot": EOT,
         "words": counts, "made": time.strftime("%Y-%m-%d %H:%M")}, indent=1) + "\n")


def prepare(name: str, say=print) -> Path:
    """A known set (SETS): downloaded into the data root's downloads/, then turned into word numbers."""
    info = SETS[name]
    folder = root() / name
    folder.mkdir(parents=True, exist_ok=True)
    if not ready(folder):
        say(f"{folder} is ready already.")
        return folder
    tok = tokenizer(folder, say)
    raw = root() / "downloads" / name
    raw.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("valid", "train"):
        src = raw / Path(info[split]).name
        if not src.exists():
            say(f"Downloading {src.name}...")
            fetch(info[split], src, say)
        say(f"Turning {src.name} into word numbers...")
        counts.update(numbers(stories(src), {split: folder / f"{split}.bin"}, tok, say=say))
    write_about(folder, info["about"], counts)
    say(f"Done: {folder} ({counts['train'] / 1e6:.0f}M words to learn from, {counts['valid'] / 1e6:.1f}M to check "
        f"on). The downloads in {raw} can go now if you need the room.")
    return folder


def prepare_file(src: Path, name: str, say=print) -> Path:
    """Your own text file: one story in VALID_EVERY kept aside to check on."""
    folder = root() / name
    folder.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(folder, say)
    say(f"Turning {src.name} into word numbers...")
    counts = numbers(stories(src), {"train": folder / "train.bin", "valid": folder / "valid.bin"}, tok,
                     pick=lambda i: "valid" if i % VALID_EVERY == VALID_EVERY - 1 else "train", say=say)
    if not counts["valid"]:
        shutil.copyfile(folder / "train.bin", folder / "valid.bin")
        say("(Too few stories to keep any aside: it checks on the same text it learns from.)")
    write_about(folder, f"your own text, from {src}", counts)
    say(f"Done: {folder}. Put `data = {name}` at the top of a stack to learn from it.")
    return folder


def decode(ids, folder: Path | None = None) -> str:
    """Word numbers back to text (for the stories a model writes while it learns)."""
    tok = tokenizer(folder or root(), say=lambda *_: None)
    return tok.decode([int(i) for i in ids if int(i) != EOT], skip_special_tokens=True)


def encode(text: str) -> list[int]:
    tok = tokenizer(root(), say=lambda *_: None)
    return tok.encode(text, add_special_tokens=False).ids


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="artificer data", description="Turn text into word numbers to learn from.")
    ap.add_argument("what", help="tinystories, or a text file of your own")
    ap.add_argument("name", nargs="?", help="for your own file: the name to give it (default: the file's name)")
    a = ap.parse_args(argv)
    if a.what in SETS:
        prepare(a.what)
        return 0
    src = Path(a.what).expanduser()
    if not src.is_file():
        ap.error(f"{a.what}: not one of {', '.join(SETS)}, and not a file")
    name = a.name or src.stem.lower().replace(" ", "-")
    prepare_file(src, name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
