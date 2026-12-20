# Artificer

A text-mode builder for whole models, from snap-together blocks: the stack of blocks on the right, the chosen
block's code in the editor on the left (the same editor as BitScryer's). Add blocks, edit their code, rearrange
them, and check that the model still fits together.

```
 Artificer · tiny-story                                                          ✓ fits · 123.6M weights
╭─ blocks/attention.py ─────────────────────────╮╭─ the stack · tiny-story.stack ──────────────────────────╮
│  17  class Attention(Block):                  ││ embed                                → 768 wide  38.6M │
│  18      """Each word looks back at the words ││ repeat ×12                                       85.0M │
│  19      takes, gives = "width", "width"      ││ │ add (shortcut)                                 28.3M │
│  20                                           ││ │ │ norm                     → 768 wide  9.2K (12×768) │
│  21      def setup(self, width, heads, repeats││▶│ │ attention              → 768 wide  28.3M (12×2.4M) │
│  ...                                          ││ │ add (shortcut)                                 56.6M │
│                                               ││ │ │ norm                     → 768 wide  9.2K (12×768) │
│                                               ││ │ │ feed-forward           → 768 wide  56.6M (12×4.7M) │
│                                               ││ norm                                   → 768 wide  768 │
│                                               ││ out                        → 50304 words  uses embed's │
│                                               ││────────────────────────────────────────────────────────│
│                                               ││ 123.6M weights · to run, in fp16: 247.2 MB             │
│                                               ││ to train, batch 8 × 512 words: about 4.6 GB (rough)    │
╰───────────────────────────────────────────────╯╰────────────────────────────────────────────────────────╯
```

```
artificer                     the model you had open last (at first: tiny-story, made in ~/artificer/)
artificer ~/artificer/mine    a model of your own: a folder with a .stack file and a blocks/ folder
artificer new ~/artificer/x   start a model, from tiny-story's stack and blocks
artificer --check FOLDER      check a model and print what it found
```

## Blocks

A block is one small Python file in the model's `blocks/` folder, with one class in it built on `Block`
(`thaumaturge/artificer/block.py`), written with PyTorch:

```python
from thaumaturge.artificer.block import Block, nn, torch

class Norm(Block):
    """Scales each word's row so its numbers have a steady size."""   # the first line shows in the block list
    takes, gives = "width", "width"                                     # its plugs

    def setup(self, width, eps=1e-6):                                   # its settings, asked for by name
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        ...
```

Its **plugs** say what goes in and what comes out, one of:

- `tokens`: the words as numbers, (batch, words). What a model takes in.
- `width`: a row of `width` numbers for every word, (batch, words, width). What blocks pass along.
- `logits`: a score for every word in the vocabulary, for every place, (batch, words, vocab). What a model gives.

Two blocks fit when what the first gives is what the next takes. You write only `forward`; PyTorch works out the
backward pass that training needs.

The library (`thaumaturge/artificer/blocks/`) has embed, norm, attention, feed-forward and out. Adding one copies it
into the model's `blocks/`, so changing it there never changes the library or another model. `n` makes a new
block from a template.

## The stack file

```
# The small story model
width = 768                    settings any block can ask for, by name
heads = 12
vocab = 50304
context = 512

embed
repeat 12                      what's indented under it, 12 times over, each copy with its own weights
    add                        a shortcut: what goes in comes out again, plus what the blocks inside make of it
        norm
        attention heads=8      a setting for this block alone
    add
        norm
        feed-forward
norm
out
```

The screen changes it for you and writes it back; it stays readable, and `e` opens it as text. A block's
`setup()` can also ask for `repeats`: how many copies of it there are, which some blocks use to start their
weights smaller.

## The check

Every change and every Ctrl-S checks the model, in a program of its own, on the CPU only, with a two-minute limit
(a block stuck in a loop is stopped, and the screen carries on):

1. the stack file reads;
2. every block's file loads (a mistake is marked on its line in the editor);
3. the plugs fit, top to bottom; inside a shortcut the blocks end where they started (width);
4. every block can be made with the settings it asks for;
5. a few words go all the way through, every width block gives back the shape it took, and what comes out is
   (1, words, vocab), with no inf or NaN.

It then counts the weights (shared ones once) and works out the card memory in fp16: to run it (2 bytes a
weight), and roughly to train it (about 16 bytes a weight for the fp16 weights, an fp32 copy, the gradients and
Adam's two averages, plus what each block keeps for the backward pass at the stack's `batch` × `context`).

The starter, tiny-story, is the same model as the small test model it was taken from: built from these blocks, with
the same weights, it gives exactly the same answers.

## Training

```
artificer data tinystories      once: download TinyStories (about 2.2 GB) and turn it into word numbers
artificer data FILE.txt NAME    or your own text, stories separated by <|endoftext|> lines
```

Then `t` on the stack (or `artificer train FOLDER`) trains the model on a card, and `w` (F7) watches it. The
training is a program of its own (`thaumaturge/artificer/train.py`): closing the screen or losing the connection
doesn't stop it, and `artificer` then `w` finds it again.

```
 Artificer · tiny-story                                       training run-1: step 840/2000 (w)  ✓ fits · 123.6M
╭─ training · run-1 ────────────────────────────────────────────────────────────────────────────────────────────╮
│  running · step 840 of 2000 ████████████████░░░░░░░░░░░░░░░░░░░░░░░░  41,200 words/s  1 min 55 s left       │
│  Tesla V100-PCIE-16GB · 5.1 GiB in use                                                                       │
│ the loss  now 2.214  checked 2.301 (best 2.301)            every block, at step 825                          │
│ 10.84 █▅▃●▂▂▁                                                      size  change   room   learn    step  bad │
│       ████▆▅▄▃▃●▂▂▂▁▁▁▁                         embed             0.031       –   ×2e5   0.004 1.1e-03  ·   │
│  2.21 ████████████████●▆▅▅▄▄▄▄▃▃▃                1 norm              1.000    32.0   ×4e3 2.1e-03 1.0e-03  ·   │
│ its story at step 750                           1 attention         0.410   0.410   ×1e4   0.050 1.4e-03  ·   │
│  Once upon a time, there was a little girl      1 norm              1.000     2.4   ×4e3 1.8e-03 1.0e-03  ·   │
│  named Lily. She liked to play in the park...   1 feed-forward      0.702   0.702   ×6e3   0.061 1.6e-03  ·   │
```
(the numbers above are made up, to show the layout)

- **Which card**: one BitScryer's rules allow (`/etc/thaumaturge/bitscryer.json`: never a card kept for other
  work, a lent card only while it's free), and none another program has open; tensor cores first, then the most
  free memory, and only one with room for the model. `card = 1` at the top of the stack asks for one. Every
  twenty seconds it reads the rules again, and if its card is wanted back, it saves and stops.
- **fp16**, with fp32 master weights and a loss scale: the V100 has no bf16.
- **Settings**, at the top of the stack, else these: `steps 2000`, `lr 6e-4` (the most it learns at once: it
  climbs to it over `warmup 100` steps, then eases down to a tenth), `batch 8` stories of `context` words a step,
  `micro` (how many go through at once: fewer use less card memory and give the same result) = batch,
  `check_every 250`, `watch_every 25`, `data tinystories`, `weight_decay 0.1`, `seed 0`.
- **Checks**: every `check_every` steps, the loss on text it never learns from, and a story it writes on from
  "Once upon a time".
- **Every block, each copy**: size, change (how much it adds to the row, inside a shortcut), room (how far from
  fp16's ceiling), learn (gradients against weights), step (how much Adam moved its weights), bad (inf or NaN).
  `?` on the run says more.
- **Keys** on the run: `p` pause (it keeps the card) or go on, `x` stop (it saves first), `k` save now, `Esc` back.
  `t` on a stopped run carries on from where it was.

A run keeps everything in the model's `runs/NAME/`: the stack and blocks as they were when it began (so changing
the model while it trains changes nothing for that run), `last.pt` to carry on from, `best.pt` (the weights with
the lowest checked loss), and the logs the screen reads. `artificer runs FOLDER` lists them.

## Keys

On the stack: ↑ ↓ choose, Enter opens a block's code, `a` add (after the chosen block; into a group at its top),
`n` new block, `d` remove, `c` copy, Shift-↑ ↓ or `[` `]` move (stepping into and out of groups), `g` put inside a
shortcut, `r` repeat (on a repeat: how many times), `x` take a group away keeping what's inside, `=` a block's own
settings, `s` check, `t` train, `w` watch the run, `z` undo, `e` the stack file as text, `?` help, `q` quit (a run
goes on training).

In the code: the editor's keys (as BitScryer's); Ctrl-S saves and checks; Esc goes back to the stack.

F1 help, F2 check, F5 the stack file, F6 code or stack, F7 the run, F10 or Ctrl-Q quit; Esc then a letter does what the letter
does on the stack.

## What comes next

1. **Shape** (built): blocks, the stack file, the check, the screen.
2. **Train** (built): a stack on a card, with a live view of every block.
3. **Own kernels.** A block whose inside is a kernel written in BitScryer.
