# Idea: a network that treats the two non-trump suits the same

**Status:** not built. The recommended fix has only been tested in small networks
(2026-12-30). The [tests still to run at full size](#next-tests-on-asus-nvidia) are listed
below.

Swap the names of the two non-trump suits and it's still the same game, but the
deployed network then picks a different card in 32% of its choices. It's a small
flaw that costs about 1 win in 100. A new training run could avoid it.

**Recommendation for a new run:**

1. **Tie the weights**, so that the network can't tell the two suits apart.
2. **Start by imitating the best player so far** instead of from zero.
3. **Continue with self-play at lower temperatures**, with a learning rate that falls
   to almost zero.

The first step alone should be worth about 1 to 2 wins in 100. The other two matter at
least as much.

## The problem

The encoder puts trump first and the other two suits in a fixed order (`canonSuit` in
`src/engine/encode.js`). To the network, the 9 of the second suit and the 9 of the third
suit are separate cards with separate weights. Nothing in training tells it that the two
suits are interchangeable.

An example from the deployed model (run7 h00024): Bells is trump, the opponent led the 7
of Moons, and the bot has to follow with the 1, 4 or 9 of Moons.

| | 1 | 4 | 9 |
| --- | --- | --- | --- |
| As the app asks it | 0% | **79%** | 21% |
| Keys and Moons swapped | 0% | 11% | **89%** |

- **It happens in close calls.** Over 55,000 choices, the favorite card changed in under
  2% when the network was at least 90% sure, and in about half when its favorite was
  below 50%.
- **More training doesn't fix it.** On the same 11,000 choices, the favorite changed in
  32.5% for run7 after 3.5 hours, 31.9% after 24 hours, and 30.3% for run6 after 40 hours.

## Ways to fix it

All four make the bot's choice independent of the suit order.

| Fix | Network calls per move | What has to change |
| --- | --- | --- |
| Ask both ways and average the scores | 2 | Only `neural.js`, no training |
| Also average both ways during training | 2 | The trainer and self-play; training runs at about half the speed |
| Fixed order: the suit with the highest card in hand goes first | 1 | The JS, Python and Rust encoders; new training |
| **Tied weights** | 1 | Only the Python trainer; new training |

With a fixed order, ties go to the next-highest card, then the card led, then the cards
already played. It has one more drawback: older networks still need the old order whenever
a new one is compared with them.

## What the tests showed

All numbers are wins in 100 matches to 21. Every deal was played twice with the seats
swapped. "Asked once" is how the app uses a network today. "Asked both ways" means that
the network also sees the position with the two suits swapped, and the scores are averaged.

### Full size, starting from run7 h00024

Asked both ways, the deployed network wins 50.9 to 51.3 against itself asked once (three
tests, ±0.3 each). Against three older networks it gains about 1.3.

Four ways to train it for 8 more minutes:

| Training | Rounds played | Wins in 100 against run7 h00024 (±0.3 to 0.4) |
| --- | --- | --- |
| Normal, asked once | 3.9 million | 52.3 |
| Normal, asked both ways | 3.9 million | **52.9** |
| Averaged both ways in training too | 1.9 million | 52.7 |
| Fixed order | 3.6 million | 52.1 |

So for a network that is already trained, asking both ways is enough. Tied weights weren't
part of this test, because they only work for a network that is trained that way from the
start.

### Small networks that imitated the best player

These networks play the real game, but they have only 110,000 weights instead of 3 million
and no transformer for the hand history. They learned from a million positions that the
best network had judged. That got them to 35 to 38 wins in 100 against run7 h00024.

Wins in 100 against the normal design asked once, trained the same way:

| Fix | After imitation | After 500,000 more rounds of self-play | Wider network, after imitation |
| --- | --- | --- | --- |
| **Tied weights** | 51.7 | 52.2 | 51.6 |
| Fixed order | 51.9 | 52.0 | not tested |
| Ask both ways | 51.5 | 51.6 | not tested |

Each number is the average of 4 pairings between separately trained networks (±0.7 per
pairing). Head to head, tied weights and fixed order are even (49.8 to 50.3). Against
asking both ways, tied weights win 50.5 to 50.6, with half the network calls.

### Small networks from zero

After 1 million rounds of self-play, these networks were still beginners, with 4 to 7
wins in 100 against run7 h00024.

| Match-up | Wins in 100 for the first |
| --- | --- |
| Fixed order against normal | 61 |
| Fixed order against tied weights | 61 |
| Tied weights against normal | 54 (48 to 61, depending on the run) |
| Tied weights with half the rounds against normal | 26 |

- **A fixed order learned fastest here,** and probably at full size too
  ([see below](#full-size-from-zero)).
- **Tied weights don't replace training rounds.** In theory every game counts twice with
  them, but half the rounds were clearly not enough.

### Full size from zero

One network with a fixed order and two normal ones, each trained from zero for 3.9 million
rounds with the same settings (wins in 100, ±0.4 to 0.6):

| Against | Fixed order | Normal, asked once (both runs) | Normal, asked both ways (first run) |
| --- | --- | --- | --- |
| run7 h00024 | **26.4** | 22.6 and 23.5 | 23.6 |
| run7 h00003 | **35.0** | 29.3 and 30.7 | 30.7 |
| run6 h00040 | **38.3** | 31.9 and 33.2 | 33.0 |
| run1 h00019 | **48.6** | 42.5 and 43.8 | 43.7 |

Head to head, the fixed order won 58.4 and 56.4 in 100 against the two normal networks
asked once.

- **The fixed order was ahead everywhere,** also of the normal network asked both ways.
- **It's only one run, though.** An earlier one with a quarter fewer rounds (2.9 million)
  got just 39 in 100 against the first normal network. That's a bigger gap than we'd expect
  from the missing rounds alone, so luck probably played a part in at least one of the two.
- **Tied weights haven't been tried at full size yet.**

### Imitation against self-play from zero

With about the same computing time, small networks that imitated the best player won 93 to
95 in 100 against those trained from zero. The best network needed about a minute on 15 CPU
cores to judge the million positions, and learning from them took 90 seconds on one core.
Self-play from zero took 12 to 15 minutes on one core.

After that, 500,000 more rounds of self-play added nothing in these small networks.

## How to tie the weights

Split the hidden channels of every layer into two halves. Then require that swapping the
two suits does nothing except swap the halves. For that, every weight has to stay the same
when its suits and halves are swapped. It takes one step at the start and one after every
gradient:

```python
# training/symmetry.py
import torch
from net import D_MODEL, N_READOUT, STATIC_SIZE

# The 33 card slots with the two non-trump suits swapped
CARDS = torch.cat([torch.arange(11), torch.arange(22, 33), torch.arange(11, 22)])


def halves(n):
    return torch.arange(n).roll(n // 2)


def stem_inputs():
    """The first layer's inputs with the suits swapped."""
    i = torch.arange(STATIC_SIZE + (N_READOUT + 2) * D_MODEL)
    i[:33] = CARDS          # own hand
    i[44:77] = 44 + CARDS   # card led
    # Hand history: mean, max, then the readouts, which also swap places
    for block, source in enumerate([0, 1] + (2 + halves(N_READOUT)).tolist()):
        at = STATIC_SIZE + block * D_MODEL
        i[at:at + D_MODEL] = STATIC_SIZE + source * D_MODEL + halves(D_MODEL)
    return i


def mirror(name, x):
    """A weight (or its gradient) with the suits and the halves swapped."""
    name = name.removeprefix("_orig_mod.")  # added by torch.compile
    if name.startswith(("hist_led_embed", "hist_pos", "value_fc2")):
        rows = torch.arange(x.shape[0])
    elif name.startswith(("hist_lead_embed", "hist_follow_embed", "policy_fc")):
        rows = CARDS
    else:
        rows = halves(x.shape[0])
    x = x[rows.to(x.device)]
    if x.dim() == 2:
        cols = stem_inputs() if name == "stem.weight" else halves(x.shape[1])
        x = x[:, cols.to(x.device)]
    return x


@torch.no_grad()
def tie_start(net):
    for name, w in net.named_parameters():
        m = mirror(name, w)
        # Dividing by sqrt(2) keeps the usual spread of the random weights
        w.copy_(torch.where(m == w, w, (w + m) / 2 ** 0.5))


@torch.no_grad()
def tie_grads(net):
    for name, w in net.named_parameters():
        w.grad = (w.grad + mirror(name, w.grad)) / 2
```

- `tie_start(net)` goes into the cold-start branch of `orchestrator.py`, or wherever else a
  new network is created.
- `tie_grads(net)` goes into `train.py`, between `loss.backward()` and
  `clip_grad_norm_`.

The names and shapes of all weights stay the same, so the Rust self-play, the ONNX export
and the web app don't have to change. Half of the 3 million weights are then free to
learn; the other half are copies.

This code has been tested with copies of the real `net.py`, `train.py` and `export.py`.
After 60 learning steps, swapping the suits didn't change the favorite card in any of 4,000
positions. The same was true for the exported network in the app's own ONNX runtime (1,500
positions; the deployed network changed its favorite in 34% of them). The weights were
still exactly symmetric, so nothing should drift in a long run.

## The rest of the run

**Imitation:** use `more_avg` asked both ways as the teacher. It's the best player so far,
with 53.0 wins in 100 against run7 h00024 (52.4 asked once). It is run7 h00024 plus 16
minutes (7.8 million rounds) of the self-play described next.

**Self-play:** these settings gave `more_avg` its 2.4 extra wins in 100. Where two values
are given, the setting moved from one to the other over those 8 minutes.

| Setting | First 8 minutes | Next 8 minutes |
| --- | --- | --- |
| Temperature at the first trick | 1.0 to 0.5 | 0.5 |
| Temperature at the last trick | 0.5 to 0.25 | 0.25 |
| Entropy bonus | 0.05 to 0.005 | 0.02 |
| Learning rate | 5e-4 to 1e-5 | 5e-4 to 1e-5 |

Each learning step used 2,560 rounds, about as many as run7's 512 matches. The result is a
running average of the weights (0.998 per step). The trainer in this folder has a constant
learning rate and no averaging yet.

A new run is only worth it if it beats `more_avg` asked both ways.

## Next tests on asus-nvidia

These need the GPU, so they haven't been run, except for a part of test 3. They're in
order, because each result decides what is worth testing next.

1. **Can a full-size network with tied weights imitate the best player?** Let `more_avg`,
   asked both ways, judge a few million positions. Train a tied and a normal network on
   them. If the tied one isn't at least as strong as the normal one asked both ways, tying
   isn't worth it, and asking both ways is the better fix.
2. **Does it get better than its teacher?** Continue both networks with the self-play above,
   and give `more_avg` the same number of extra rounds. A new network has to come out ahead
   of `more_avg` asked both ways. This is the most important test, because self-play after
   imitation added nothing in the small networks.
3. **Which fix learns best from zero?** Compare tied weights, fixed order and the normal
   design after the same number of rounds (3.9 million took 8 minutes). In a
   [first run](#full-size-from-zero), the fixed order beat the normal design. Tied weights
   and the repeat runs are still missing. This is only needed if test 2 fails, or if a run
   from zero is preferred anyway.
4. **Does a wider network help?** Tying leaves only half of the weights free, so try more
   channels with the same training time. In the small networks, more channels helped. In an
   earlier full-size test, 4 extra layers didn't.
5. **The long run,** only with the winner. Take regular snapshots and stop when they no
   longer improve. run7 peaked after 24 hours.

For all of them:

- **Train more than once.** From zero, runs of the same design differed by up to 8 wins in
  100, so use at least 3 runs per design. After imitation, they were within about 1.
- **Play about 60,000 matches per opponent** (±0.3). The differences are only 1 or 2 wins
  in 100.
- **Test against several networks,** such as run7 h00024, run7 h00003, run6 h00040 and
  run1 h00019. A network can beat its own parent and still not be stronger in general.
- **Use the GPU trainer in `search/v5`** (see below). It plays about 6 million matches an
  hour, while run7's trainer managed about 0.9 million. It needs the same two tying steps.

## Where everything is

The test programs and networks aren't in this repo. They're on asus-nvidia, in
`~/Workspace/fox-lite-ai-engine/checks`:

- `suits`: the small networks (`small.py`, `imitate.py`), the first version of the tying
  code (`tie.py`) and all results
- `search/v5`: the full-size GPU trainer (`learn3.py`), the matches (`final2.py`,
  `modes.py`) and the best network so far (`runs/more_avg.npz`, with the same weight names
  as `net.py`)
- `search/v7/results`: the full-size runs from zero, in `queue6.log` (under "8b") and
  `seed2.log`. The first normal one and the shorter one with a fixed order are in
  `search/v5/results/suits.log`. The networks are in `search/v5/runs`: `new2l_avg` (fixed
  order), `new0_avg` and `young_b_avg` (normal)
