# Why search doesn't make our network stronger

**Short answer (tested 2026-12-30):** the search looks for cards that would beat a copy
of our own network, and those often aren't better cards against anyone else. With search,
the deployed network (run7 h00024) wins 24 more matches in 100 against a copy of itself,
but none against other networks (-2.0 ± 2.5).

We tried it because the same kind of search had just made our Euchre bot a little
stronger.

## What the search does

On its turn, the bot:

1. lists every hand the opponent could hold, and weighs each one by how likely the
   opponent would have played the cards so far with it
2. draws 300 deals from that list
3. plays out the rest of the round on each deal, once for every card it could play now
4. picks the card with the best chance of winning the match, but only if it leads the
   network's own card by at least one standard error (a smaller lead could be luck)

This is called IIMC (Imperfect Information Monte Carlo). For steps 1 and 3, it has to
assume how the opponent thinks, and the only model it has is our own network. So the
question it really answers is: which card would beat a copy of me?

## Why that doesn't help

When the search changes a card, it's doing one of two things:

- **Fixing a real mistake:** this helps against anyone.
- **Exploiting how our network would play in the opponent's seat:** this only helps if
  the opponent really plays that way.

Our network trained against itself for 24 hours, so most of its big mistakes are already
gone. What the search still finds is mostly the second kind. But other networks pick a
different card about half the time, so its guess about the opponent is often wrong.

**A made-up example:** the bot leads the 9 of Bells and the opponent follows with the 2.
Our network might only do that when it wants few tricks, so the search plans for that kind
of opponent. Another network might do it just to save its 10 for later, and then the whole
plan rests on a wrong guess.

The tests show the same thing. The search changes about 3 cards per round. Out of every
100 cards that it changed:

| Who is searching, and against whom | Better | Worse | No difference |
| --- | --- | --- | --- |
| Our network, against a copy of itself | 50 | 15 | 35 |
| **Our network, against four other networks** | **32** | **31** | **37** |
| A network with 8 minutes of training, against two other networks | 43 | 24 | 33 |

- **Against a copy of itself**, the guess about the opponent is exactly right, so the
  search works well.
- **Against other networks**, it makes about as many cards worse as better, so it adds
  nothing.
- **The 8-minute network** still makes big mistakes, so fixing them helps even when the
  guess is off.

## The stronger the network, the less there is to gain

The same search on networks of different strength. Each one played against two to four
networks from other training runs (wins in 100 matches):

| Network | Against our current one, without search | What search adds |
| --- | --- | --- |
| 8 minutes from scratch | 22.7 | +21.1 ± 4.8 |
| run1 h00019 | 28.1 | +17.5 ± 3.7 |
| run6 h00040 | 34.1 | +9.0 ± 3.9 |
| run7 h00003 | 37.5 | +15.5 ± 3.3 |
| **run7 h00024 (current)** | 50 | **-2.0 ± 2.5** |
| Current, plus 16 minutes of self-play at a lower temperature | 52.5 | -3.3 ± 3.1 |
| Current, plus 8 minutes with [the two non-trump suits alike](../suit-symmetry.md) | 52.7 | -2.9 ± 2.7 |

So we wouldn't expect a better network from another training run to gain anything from
this search either.

## What the scoring has to do with it

In Fox Lite, 0 to 3 tricks pay as much as 7 to 9, so one trick too many can turn 6 points
into 1. That makes a wrong guess about the opponent expensive, but it isn't the main
reason.

We trained one network for the real scoring and one for normal scoring, where 0 to 3
tricks pay nothing and 7 or more always pay 6 points:

| Scoring | Search against itself | Search against three other networks |
| --- | --- | --- |
| Real | +22.3 ± 4.8 | 0.0 ± 2.5 |
| Normal | +5.2 ± 1.6 | +0.5 ± 1.1 |

- **The real scoring makes the opponent matter more.** Swapping only the opponent's network
  changes a round by 2.0 points on average, compared with 0.5 with normal scoring.
- **The harm comes from a few cards.** Only 5% of the changed cards clearly shift the
  chance that somebody ends with 0 to 3 tricks (by at least 20 percentage points). Against
  other networks, those cost 2.5 ± 1.2 wins in 100. All the others together bring
  0.7 ± 0.9.
- **But search didn't help with normal scoring either.** So the scoring can't be the main
  reason.

## Why it works in our other projects

- **Chess:** nothing is hidden, so there's no opponent's hand to guess. The network alone
  also plays at only about 1500 Elo, so there's a lot to fix. Search brings it to about
  2276.
- **Euchre:** the search has the same weakness, only milder. It adds 2.4 wins in 100
  against its own network and 1.2 against another one. A hand has 5 tricks instead of 13,
  and two networks disagree in only 1 of 5 decisions.
- **Poker:** the search solves the rest of the hand for both players, so it doesn't count
  on how one opponent would reply. It wins 9.5 big blinds more per 100 hands than the
  precomputed table alone. The same idea gained nothing here in the last 3 or 4 tricks
  (0.0 ± 0.4 and -0.6 ± 1.1).

## What did help

Two versions of the search gained something against other networks:

| Version | Gain | What speaks against it |
| --- | --- | --- |
| Change a card only if it's better under two different guesses about the opponent: our own network, and one trained from scratch for 8 minutes | +4.5 ± 1.2 | Takes about 2 minutes for the first card in the browser, and needs a second 12 MB network |
| Expect an older network (run7 h00003) instead of our own | +5.8 ± 1.9 | We don't want to run the search on older networks |

The first one also supports the explanation above. Our network does still make some real
mistakes, but the normal search can't tell them apart from the cards that only beat a copy
of itself.

Two others didn't help. PIMC, which treats every hand as equally likely and solves each
deal with open cards, cost about 10 wins in 100 (see also the
[comparison with the old PIMC engine](../../src/engine/README.md)). ISMCTS with equally
likely hands made no difference: 49.5 wins in 100 against the network alone.

## If we try search again

1. **Start from the version with two guesses.** The normal one has little to offer a
   network this strong.
2. **Make it faster first.** The first card takes about 115,000 network answers, and
   Chrome on the laptop managed about 900 per second. A cut-down version (only the three
   best cards, 100 deals, tricks 3 to 10) still gained 2.0 ± 1.1, but can take about 30
   seconds per card.
3. **Don't test it only against its own network.** That shows +24 for a search that adds
   nothing against anyone else.

## How sure we are

- **Measured:** all counts and gains above. ± is the 95% range.
- **Our interpretation:** that training has already removed most of the mistakes a search
  could fix. It fits every network we tested: the four weaker ones all gained, and the
  three strongest didn't.
- **Less certain:** the comparison of the two scorings, because it rests on one network
  each.
- **Not tested:** games against people. All opponents were networks, and none of those
  from other training runs is as strong as ours.

## How it was measured

Differences this small would take thousands of whole matches. Instead, each pairing played
480 rounds. Whenever the search changed a card, both cards were played out against the
real opponent on 300 deals that fit how that opponent had played so far. The gain is the
sum of those differences over a match (4.85 rounds).

The network for normal scoring is run7 h00024 plus 7 million rounds with that scoring. The
one for the real scoring is that network plus another 7 million rounds with the real
scoring, so both were first trained for the other scoring.

The test programs aren't in this repo. They're on asus-nvidia, in
`~/Workspace/fox-lite-ai-engine/checks/search`:

- `v7/match.py`: the search itself (`look_ahead`)
- `v7/policy.py`: the measurement, and `v7/worth.py` for the count of better and worse
  cards
- `v7/results` and `v8/results`: all results
- `nets` and `v6/runs`: the networks. `new0_avg` is the 8-minute one, `more_avg` and
  `symboth_avg` are the last two in the strength table, and `mirror_a_avg` and
  `plain_a_avg` are the two for the scoring test.
