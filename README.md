# Thaumaturge

A text-mode suite for programming GPUs and building models. Everything runs in a terminal, over SSH if you like,
inside tmux so a dropped connection loses nothing.

| Tool | What it is | State |
|------|------------|-------|
| **BitScryer** | An IDE for CUDA and hand-written PTX. Write a kernel in the left pane; the PTX and SASS it became show beside it, and each save builds it, runs it on the card, checks it against a CPU answer and times it against the card's top speed. Eight lessons lead from adding two lists to tensor cores. | Works |
| **Artificer** | A model builder: snap blocks together into a model, edit each block's code, rearrange them, check on the CPU that it fits together, then train it on a card and watch every block as it learns. | Building: shape, check and train; own kernels as blocks next ([docs/artificer.md](docs/artificer.md)) |
| **Sourcerer** | Version control. | Planned |
| **BitWalker** | A debugger that steps through low-level code. | Planned |

## BitScryer

```
bitscryer                        the lessons (it opens the one you were on)
bitscryer ~/kernels/mine         a project of your own: a folder with a .cu or .ptx file (and check.py, if any)
bitscryer new ~/kernels/mine     start a project: a kernel and a check.py to change
bitscryer --selftest             every lesson's answer built and run on the card: does BitScryer work here?
bitscryer --report ~/kernels/mine   build and run a project once and print its numbers (no screen)
```

Ctrl-S saves, builds and runs. F1 opens the lesson, F2 gives a hint (only when you ask), F3 draws the blocks and
warps, F4 chooses the card, F9 lists every key. Where F-keys don't come through, Esc then a letter does the same.
More in [docs/bitscryer.md](docs/bitscryer.md).

### Needs

- Linux, Python 3.10 or newer, numpy, and tmux (optional, but recommended over SSH).
- An NVIDIA card (compute capability 6.0 or newer; lesson 8 needs tensor cores) and its driver.
- The CUDA toolkit (nvcc, ptxas, nvdisasm). Without a card, BitScryer still builds and shows PTX and SASS.

### Install

```
git clone https://github.com/Kaylachuuu/Thaumaturge
sudo sh Thaumaturge/install.sh
bitscryer --selftest
```

`install.sh` makes a small Python of its own in /opt/thaumaturge/venv and puts the `bitscryer` command in
/usr/local/bin; a `git pull` in the clone updates it. Or, without sudo: `pip install --user ./Thaumaturge`.
Run BitScryer as yourself, never as root. Your lessons and progress live in `~/bitscryer/`.

### Cards it leaves alone

By default BitScryer uses any card no other program has open. On a machine whose cards do other work, list
the ones to leave alone in `/etc/thaumaturge/bitscryer.json`: cards never to use, and cards lent out at times (busy
while a lock file is held or a service is running). See [examples/bitscryer.json](examples/bitscryer.json) and
`thaumaturge/bitscryer/settings.py`. The same file can say where CUDA is and which CPU cores builds may use.

### Examples

[examples/bf16-on-volta](examples/bf16-on-volta/README.md): bf16 matrices multiplied on a V100, which has no bf16,
four ways, each checked against the exact answer and timed. `bitscryer --report FOLDER` runs a project once and
prints its numbers.

### bf16 layers for PyTorch

`thaumaturge.bf16.Bf16Linear` is a linear layer that keeps bf16 weights and does its sums on a V100's fp16 tensor
cores, built on the example above (each row and column moved into fp16's range by a power of two). `convert(model)`
swaps every `nn.Linear` in a model for one. For running models only so far (no training); the rest of the model is
left to PyTorch. `python3 -m thaumaturge.bf16 --check --card N` checks it on a card and times it against PyTorch's
own bf16, fp16 and fp32. Needs PyTorch and the CUDA toolkit (it builds its kernels with BitScryer's build).

### Tests

```
python3 tests/test_bitscryer.py
python3 tests/test_bf16.py
```

No card needed. With the CUDA toolkit installed it also builds every lesson.

## Artificer

```
artificer                     the model you had open last (at first: tiny-story, a small story model)
artificer ~/artificer/mine    a model of your own
artificer new ~/artificer/x   start a model from tiny-story's blocks
artificer data tinystories    once: the text to learn from (about 2.2 GB to download)
artificer train [FOLDER]      train it on a card (t on the stack), in a program of its own
artificer runs [FOLDER]       its training runs
```

The stack of blocks on the right, a block's code on the left. Enter opens a block, `a` adds one, `[` `]` move it,
`g` puts it in a shortcut, `r` repeats it, `?` lists every key. Each change and each Ctrl-S checks the model on the
CPU. `t` trains it on a card (one BitScryer's rules allow), in fp16, and `w` shows the loss, the stories it writes
and every block's numbers as it learns. It needs PyTorch (install.sh puts it in). More in [docs/artificer.md](docs/artificer.md);
`python3 tests/test_artificer.py` tests it, no card needed.

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
