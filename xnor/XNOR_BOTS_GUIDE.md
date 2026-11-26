# The XNOR chess bots: architecture, the three versions, and the text weight format

This file explains the binary-weight chess bot of the `xnorchess` repo (the author's original
solution), the two retrained versions in `minifish/xnor` (`joint` and `detached`), why both of those
were trained, and, separately, the author's 6-bits-per-character text format for storing weights.
It is meant to be read without any other context.

---

## 1. The original solution: `xnor_1x24_fp_ends`

### 1.1 The idea
An **AlphaZero-style** bot (a small residual network with a value head and a policy head, searched
with Monte Carlo tree search) whose network uses **binary weights** in the style of XNOR-Net, so that
it fits the Kaggle limits (64 KiB compressed submission, 5 MiB RAM, one 2.2 GHz core, 10 s per game).
It is trained by **supervised learning** on CCRL engine games (no self-play), and it plays through a
C engine (`xnorchess/c/`) packaged exactly like linrock's submission (`e.7z` + `main.py`).

Strictly speaking the network is a **Binary-Weight-Network** (the first of XNOR-Net's two variants):
weights are binary, activations stay real numbers. The "XNOR" in the name comes from the paper and the
layer classes (`XNORConv2d`, `XNORLinear`).

### 1.2 How a binary layer works (`xnorchess/xnor_cnn.py`)
Each binary layer keeps a full-precision **latent** copy of its weights (`fp_weights`). On every forward
pass, per output channel (one row of the weight matrix):
```
W  <- W - mean(W over the row)          centre the row
W  <- clamp(W, -1, 1)
alpha = mean |W| over the row            one float scale per output channel (XNOR-Net eq. 6)
B  = sign(W)                             the binary matrix, +1 / -1 (eq. 4)
weight used = alpha * B                  (eq. 2)
```
Training (`update_gradient`, the XNOR-Net gradient rule): the gradient of the binarized weight flows to
the latent weight straight through (zeroed where |W| > 1), multiplied by α, plus a term for α's own
dependence on W (the mean gradient), scaled by n·(1 − 1/n). Only the latent weights are optimized.
Storage needs only **1 bit per weight plus one float per output channel**.

### 1.3 The network, layer by layer (`xnorchess/alpha_net.py`, config `configs/xnor_1x24_fp_ends.yml`)

Input: **16 planes of 8×8**. The board is mirrored when Black is to move, so the side to move is always
"White". Planes 0–11 hold the pieces (6 types × 2 colours), planes 12–15 the four castling rights (each
an all-ones or all-zeros plane). Because the network is binary, the 0/1 planes are converted to −1/+1
**inside** the network, so training and play can never use different encodings.

| layer | shape | weights | type in training | stored as |
|---|---|---|---|---|
| input conv | 16 → 24, 3×3 | 3,456 | **full precision** (fp end) | **int8** per output channel + float16 scale, float16 bias |
| batch norm + ReLU | 24 | — | | folded to `x·s + t`, float16 |
| residual block: conv1 | 24 → 24, 3×3 | 5,184 | binary | 1 bit each + float16 α per channel |
| residual block: conv2 | 24 → 24, 3×3 | 5,184 | binary | same, + float16 bias |
| (BN after each conv, skip connection, ReLU) | | | | float16 |
| value head: conv | 24 → 1, 1×1 | 24 | binary | 1 bit + α |
| value head: BN, ReLU, fc1 | 64 → 256 | 16,384 | binary | 1 bit + α |
| value head: ReLU, fc2, tanh | 256 → 1 | 256 | binary | 1 bit + α |
| policy head: conv | 24 → 72, **1×1** | 1,728 | **full precision** (fp end) | **int8** + float16 scale and bias |

Totals: **26,032 binary weights** and **5,184 int8 weights**. Packed file (`export_weights.py`): a
44-byte header (`XNC1` + the architecture) and then the layers: **9,945 bytes raw, ~7.4–8.8 KB after
xz**. The whole Kaggle submission (C engine + network + `main.py`) is about **28–29 KB, 43–45% of the
64 KiB limit**.

Policy output: 72 move planes × 64 squares = 4,608 logits (AlphaZero's move encoding: 64 queen-like
direction/distance planes + 8 knight planes; the square is the move's starting square). Illegal moves
are masked before the softmax.

Value output: `tanh`, in [−1, 1] (loss / draw / win).

### 1.4 Why the two "ends" are not binary, and why they are int8
This is the XNOR-Net paper's own recipe: keep the **first and last layers** at higher precision.
- **The first layer** sees only 16 input planes of ±1. Binarizing it leaves each output channel with
  nothing but a pattern of signs over 16×3×3 inputs, which throws away most of what distinguishes the
  pieces and squares. Everything downstream depends on these features.
- **The last layer (policy)** produces the logits that the softmax turns into move probabilities, and
  MCTS relies on them directly as priors. Binary weights give coarse, poorly ranked logits.
- **They are cheap.** Together they hold only 5,184 of the ~31,000 weights. The policy kernel was
  reduced from 3×3 to **1×1** (1,728 instead of 15,552 weights) to keep it small.

"Full precision" means float32 **during training only**. In the submission both layers are stored as
**symmetric int8 per output channel**: `scale = max|w| / 127` (float16), `q = round(w / scale)`. That
is 4× smaller than float32. This is the corrected version: the size budget counts these layers at
1 byte per weight, not 4. The packing check (`export_weights.py`) compares the packed network with
the PyTorch one on 300 random positions. For the two retrained versions it gave the same best move
93.0% (joint) and 98.7% (detached) of the time.

### 1.5 Search (`xnorchess/c/src/mcts.c`)
PUCT Monte Carlo tree search as in AlphaZero: the policy gives each move's prior, the value scores the
leaf, and visits are spread by Q + c·P·√N/(1+n). The C engine evaluates leaves in batches (`threads`
= 8), keeps the tree in a fixed 1.5 MB arena (`mcts_memory_kb`, inside Kaggle's 5 MiB), and uses
Kaggle's 0.1 s delay on top of its time budget. Under the Kaggle clock it searches about **3,500
network evaluations per move at ~11,000 per second**. linrock's alpha-beta engine searches roughly a
million positions per second.

### 1.6 The original training (CCRL, `xnorchess/train.py` or `c/xnorc train`)
| | |
|---|---|
| data | CCRL engine games: 2 M training games, 10 positions sampled per game → 20 M positions (32 bytes each) |
| value target | game result: +1 / 0 / −1 from the side to move, **MSE** on the tanh output |
| policy target | the move actually played, **cross-entropy** |
| loss | value MSE + policy cross-entropy (`value_loss_weight` 1) |
| schedule | 10 epochs, batch 256, Adam, LR 0.001 → 0.00005 (cosine) |
| hardware | the author's laptop, CPU, ~14 h in Python |
| model | `xnorchess/models/xnor_1x24_fp_ends/latest.pt`; packaged as `minifish/xnor/results/baseline_ccrl/engine/` (submission 29,344 B) |

## 2. The two retrained versions: `joint` and `detached` (`minifish/xnor/`)

### 2.1 The question they answer
linrock's bot is the strongest public entry. Is that because of its **architecture** (NNUE evaluation +
alpha-beta search) or because of its **training**? His training uses ~22 billion positions scored by
Stockfish/lc0, a target that blends the engine score with the game result, a two-stage schedule,
AdamW and weight clipping. The experiment keeps the XNOR bot **exactly as it is** (same network, same C
MCTS engine, same packaging) and gives it linrock's training.

### 2.2 What "linrock's training" means for this network
| | original (CCRL) | joint and detached |
|---|---|---|
| value data | 20 M CCRL positions, 10 epochs (~200 M samples) | linrock's data: stage 1 (100 superbatches, Stockfish scores) then stage 2 (120 superbatches, lc0 data): **~22 billion positions** |
| value target | game result, MSE on v = tanh z | linrock's: p = (v + 1)/2 = sigmoid(2z) against `wdl·result + (1 − wdl)·sigmoid(score/340)`, loss \|p − target\|^2.6 (bullet's SigmoidMPE); wdl 0 in stage 1, 0 → 0.1 in stage 2 |
| policy | CCRL played move, cross-entropy | **the same** (linrock's data has no moves): 256 CCRL positions next to every linrock batch, ~17 passes over the 20 M positions |
| batch | 256 | 16,384 linrock + 256 CCRL in one forward pass (the body's batch norms see both) |
| optimizer | Adam, cosine LR | AdamW (0.9, 0.999), weight decay 0.01, peak LR 0.0015 / 0.000125, linear decay to 0 in each stage |
| clipping | — | full-precision weights clipped to ±1.98 (as bullet does); binary layers keep XNOR-Net's [−1, 1] |
| castling | 4 castling planes used | linrock's records have no castling rights, so the first conv's weights on planes 12–15 are **held at zero**: the network ignores castling |
| hardware | laptop CPU, ~14 h | H100, ~10 h each (~600,000 positions/s) |

### 2.3 Joint vs detached: the only difference
The network has **one shared body** (input conv + residual block) feeding **two heads**. The value head
learns from linrock's data, the policy head from CCRL. The question is what shapes the body:
- **joint:** both losses train the body. `loss = value loss + policy cross-entropy`, and both gradients
  reach every body weight. This is ordinary multi-task training.
- **detached** (`--detach-policy`): the policy gradient is **stopped before the body**. The body (and
  the value head) learn from linrock's value loss alone. The 1×1 policy conv still learns, but only on
  top of whatever features the value training produced.

### 2.4 Why training both was necessary
The two losses have wildly different scales. linrock's loss starts around **0.0003**, the policy
cross-entropy around **8**. With plain joint training, the policy gradient dominates and **the shared
body is shaped almost entirely by CCRL moves**. linrock's data would then mostly train the small value
head on top of a policy-shaped body. A weak joint bot would not show that "linrock's training does not
help this architecture"; it might only show that linrock's data never reached the body.

The detached version is the clean test of the question: the body sees **only** linrock's signal. But
it has the opposite weakness: the policy must work with features it never shaped, and MCTS depends
heavily on good policy priors.

Each version alone gives an ambiguous answer; together they bracket it:
- detached ≫ joint → linrock's value signal makes better body features, and the joint run wasted it;
- joint ≫ detached → policy-shaped features matter more for an MCTS bot than value training does;
- both ≈ the original → for this architecture the training was not the bottleneck: the size of the
  network and MCTS's ~3,500 evaluations per move against alpha-beta's millions are.

### 2.5 What the training logs show (CCRL validation after every superbatch)
| | value MSE vs CCRL game results | policy cross-entropy | top-1 move accuracy |
|---|---|---|---|
| joint, superbatch 1 → end | 0.650 → **0.756** | 3.12 → **2.93** | 18.8% → **21.7%** |
| detached, superbatch 1 → end | 0.547 → **0.598** | 6.30 → **7.30** | 3.7% → **0.3%** |

- **joint:** the policy is healthy (21.7% of CCRL moves predicted exactly). The value is trained on
  engine scores, not CCRL results, so its MSE against CCRL results is not its own objective.
- **detached:** the value fits CCRL results better than joint does, so linrock's signal did shape a
  useful body for evaluation. But **the policy failed**: its accuracy fell to 0.3% and its loss rose
  during training. The 1×1 policy conv could not learn moves from value-only features, or something in
  the detached setup (for example weight decay acting on a head with a tiny gradient) kept degrading
  it. That cause has not been verified. The practical consequence: the detached bot's MCTS searches
  with near-random move priors.

### 2.6 The three versions side by side
| | CCRL original | joint | detached |
|---|---|---|---|
| network, engine, packaging | identical | identical | identical |
| what trains the body | CCRL value + policy | linrock value + CCRL policy (policy dominates) | **linrock value only** |
| value target | game result (MSE) | engine score blended with result (\|·\|^2.6) | same as joint |
| policy target | CCRL move | CCRL move | CCRL move, head only |
| positions seen by the value | ~200 M | ~22 B | ~22 B |
| castling | used | ignored | ignored |
| submission size | 29,344 B | 28,973 B | 27,983 B |
| CCRL move accuracy | (not recorded here) | 21.7% | 0.3% |

### 2.7 Head-to-head (Kaggle clock, 10 s + 0.1 s delay; one game per pair, a second with colours swapped after a draw)
Played on 2026-11-26 with the packaged Kaggle engines (`e`), start position, games in
`minifish/harness/xnor_round_robin.pgn`:

| White | Black | result |
|---|---|---|
| joint | detached | **1–0**, checkmate, 39 moves |
| joint | CCRL original | ½–½, threefold repetition, 119 moves |
| CCRL original | joint | ½–½, threefold repetition, 107 moves (the extra game after the draw) |
| detached | CCRL original | **0–1**, checkmate, 21 moves |

Points: **joint 2, CCRL original 2, detached 0.**

Three more games between the CCRL original and joint, each from a different opening (positions 8
plies into CCRL test games, `minifish/harness/openings.fen`), because both engines replay the same game
from the start position:

| White | Black | result |
|---|---|---|
| joint | CCRL original | **0–1**, checkmate, 30 moves |
| CCRL original | joint | **1–0**, checkmate, 33 moves |
| joint | CCRL original | ½–½, threefold repetition, 63 moves |

**CCRL original vs joint over all 5 games: 3½–1½** (2 wins, 3 draws, no losses for the original).

Few games, but they agree with the logs. **Detached is clearly the weakest** (its policy failed,
section 2.5). **Joint is not better than the CCRL original, and probably slightly worse**: 22 billion
of linrock's positions did not make this architecture stronger than 200 million CCRL samples. Joint
also ignores castling (section 2.2), and its value head was trained toward engine scores rather than
the game results MCTS backs up. Both are plausible reasons for the gap, and neither has been tested.
Either way, this points to the third case of section 2.4: for this bot, linrock's training is not what
is missing; network size and search depth are. A longer match (100+ games,
`minifish/harness/match.py --openings openings.fen`) would be needed to put a number on the gap.

## 3. The text weight format (`xnorchess/bits_to_text.py`, `text_to_bits.py`)

Not used by the current pipeline (it was replaced by the packed binary file of `export_weights.py`),
but it was the author's original way of storing the network, and the old C++ prototype (`cpp/`)
read it.

### 3.1 The idea: 6 bits per printable character
Every byte of the file is a **printable ASCII character** that carries **6 bits** of data:
```
6 data bits  b5 b4 b3 b2 b1 b0
byte         0 1 b5 b4 b3 b2 b1 b0        prefix "01": values 64..127  ('@' .. '~', and 127)
exception    0 0 1  1  1  1  1  1         when the 6 bits are 111111: prefix "00" -> 63 = '?'
```
Why the exception: `01111111` would be byte **127 = DEL**, a non-printable control character. Moving
that one case to `00111111` (63, `?`) keeps **every** byte in the printable range 63–126. Decoding
needs no special case: keep the **low 6 bits** of each byte (`char[2:]` in `text_to_binary`), and both
`01111111` and `00111111` give `111111`.

The result is a file that is:
- plain 7-bit ASCII, so valid single-byte UTF-8 and safe for any text editor, `git diff`, copy/paste or
  `file.read()` in any language;
- free of quotes, newlines and NUL bytes (those are all below 63), so it can also be pasted into source
  code as a string literal. One caution: it can contain the backslash `\` (92), which needs a raw
  string or escaping;
- 75% dense: 6 useful bits per 8-bit byte.

### 3.2 File layout: a decimal header, then the data
```
<number of dimensions: 1 digit><each dimension: 4 decimal digits>...<data characters>
```
For example `2` `0003` `0004` = a 3×4 matrix. Dimensions up to 9,999, up to 9 dimensions.

### 3.3 Binary matrices (`b_matrix_to_text`)
The signs of the weights, row by row: **+ → 1, − → 0**. Groups of 6 → one character each.
Worked example (run with the real functions):
```
weights        [[ 0.31, -0.12,  0.05, -0.44],
                [-0.02,  0.27,  0.19, -0.08],
                [ 0.11,  0.09, -0.35,  0.40]]
sign bits      1 0 1 0 0 1 | 1 0 1 1 0 1
groups         101001        101101         (padding group 000000)
bytes          01101001=105  01101101=109   01000000=64
text           '2' '0003' '0004' 'i' 'm' '@'   ->  "200030004im@"
decoded        [[1,-1,1,-1],[-1,1,1,-1],[1,1,-1,1]]
```
The α of each row (one float per output channel) is stored separately.

### 3.4 Floats (`float_to_binary17` / `binary_to_float17`)
Fixed point with 4 decimals: `int(x · 10000)` (truncated, not rounded), magnitude in **17 bits**, plus
a sign bit in front = **18 bits = exactly 3 characters**:
```
 0.0523  -> 0 | 00000001000001011  (523)     -> '@HK'  -> 0.0523
-1.25    -> 1 | 00011000011010100  (12500)   -> 'cCT'  -> -1.25
13.1071  -> largest value: 0 | 11111111111111111       -> '_??'
```
Resolution 0.0001, range ±13.1071.

### 3.5 How it was used
`analyze.py` read the per-layer tensors dumped during a forward pass (`arrays/*.npy`) and wrote one
file per tensor into `data/`, named by type and layer:
- `b_…` = a binary sign matrix in this text format (`b_v1cm` = value layer 1 conv matrix,
  `b_v5lm` = value linear 5 matrix, `b_p5lm` = policy linear matrix, `b_a1cm` = first conv);
- `a_…` = a single float (an α, a bias, a batch-norm value), written as a 4-byte `.bin`;
- `f_…` = a list of floats.
The C++ prototype (`cpp/decoder.cpp`, `extractBMatrix`) read the header digits and unpacked the
characters back into ±1 weights to rebuild every layer.

### 3.6 Size, compared with packed bits
For the 26,032 binary weights of this network (measured with random signs, which do not compress):

| format | raw | after xz |
|---|---|---|
| text, 6 bits per character | 4,339 B | 3,444 B |
| packed bits, 8 per byte (`export_weights.py`) | 3,254 B | 3,316 B |

Raw, the text is 33% larger: 8 bits stored for every 6 used. After compression the gap shrinks to
about 4%, because the compressor learns that the top two bits of every byte are almost always `01`.
That is why the packed format replaced it: same information, slightly smaller, and no text constraints
were needed, since the weights end up inside a compiled binary.

### 3.7 Quirks worth knowing
- `divide_into_groups_of_6` (and `split_string_into_chunks`) add **6 padding zeros when the length is
  already a multiple of 6**, so one extra `@` character appears at the end (visible in the example
  above). The decoder drops padding using the dimensions in the header, so the values come out right.
- `float_to_binary17` **truncates** instead of rounding, and values of **13.1072 or more overflow**:
  the magnitude needs more than 17 bits, `add_zeros` does not cut it, and the result is 25 bits
  instead of 18, which shifts every later value in the file. Large biases or batch-norm values would
  have to be scaled first.
- A float list has no length header of its own; the reader splits the bits into 18-bit chunks, so
  padding bits at the end could produce one spurious trailing value.
- `example.txt` (15 bytes, `1@DwBWo?HP^]Wxz`) predates the 4-digit dimension header, so the current
  reader cannot parse it.
