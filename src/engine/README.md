# AI engines: neural network vs. PIMC

The web app plays with a neural network (`neural.js`). An earlier engine, which
also lived in this folder, used PIMC (Perfect Information Monte Carlo) with a
precomputed table for the last 6 tricks. **The neural network is clearly the
stronger of the two.**

## Results

Tested on 2026-12-30, in whole matches to 21 points:

| Wins per 100 matches | Neural network | PIMC |
| --- | --- | --- |
| Against each other (400 matches) | **75** (±4) | 25 (±4) |
| Against an older network (run6 h00040) | **66** (±2) | 28 (±7) |
| Against a player who makes a random move 30% of the time | **87** (±1) | 64 (±8) |

- **Neural network**: run7 h00024, the model in `public/models/current.onnx`. It
  picks its card with a single forward pass, without any search.
- **PIMC**: the last version of that engine (commit `70453cf`, removed in
  `0a66404`). It guesses 4 to 32 possible hands for the opponent, solves each one
  with open cards (double dummy), and plays the card that does best on average.
  Its 2.5-second limit was turned off, so it was never cut short.
- Every set of cards was played twice with the seats swapped, so neither engine
  got better cards.

More guesses don't close the gap. A PIMC engine with 100 guesses per move, which
also took the match score into account, still lost to the network 37 to 63 (800
matches).

## The last 6 tricks

The network even plays the precomputed tricks better, except for the last 2, where
the two are equal. In this test the network started every round, and PIMC took over
for the last few tricks. The opponent was always run6 h00040, with the same cards
(2,000 matches per row):

| Who plays the end of the round | Wins per 100 matches |
| --- | --- |
| Neural network all the way | **65.5** |
| PIMC for the last 2 tricks | 65.4 |
| PIMC for the last 3 | 62.8 |
| PIMC for the last 4 | 61.1 |
| PIMC for the last 5 | 56.9 |
| PIMC for the last 6 | 53.6 |
| PIMC for the last 6, allowed to see both hands | 70.0 |

PIMC got 200 guesses per move here. With its original 32, it scored 50.7 for the
last 6 tricks.

The table itself is correct, but its values only hold when both hands are known. In
a real game PIMC has to guess the opponent's hand, and that is where it loses: with
both hands visible, the same solver does better than the network. So the table isn't
worth adding to the network.

## What this doesn't show

This is all bot against bot. Neither engine has been measured against people, so
PIMC could still be the harder one for a person to beat.

The test programs are on asus-nvidia, in
`~/Workspace/fox-lite-ai-engine/checks/old-bot`.
