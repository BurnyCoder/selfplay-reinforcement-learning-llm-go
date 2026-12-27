# Passes in the actual post-trained pilot sample

Among the pilot's training positions with a legal placement, White passed on 104/1,518 turns in the first block and 920/1,476 in the last. Even in White victories in the last block, 145/247 selected White turns were passes. Search assigned pass 59.0% of visits on those turns. A win label alone would retain many passes.

Each cell shows **passes played / selected turns · search target probability of pass**. The probability is the share of the 16 root visits assigned to pass, averaged over those turns. Exclude turns with no legal placement. A dash means no eligible turns. Opening means the first 10 moves of each training game, counting both sides. Won means the player to move ultimately won. These subsets can overlap. Longer games can contribute more turns. Games, moves and consecutive blocks are dependent.

[Reproduce](../../../docs/audit.md#passes-in-training) · [Data](../../../results/checks/training-passes.json) · [Interpretation and limits](../../reviews/19-pass-targets.md) · [Pilot](experiment.md)

## Black

| Block | All choices | Opening | Won |
|---:|---:|---:|---:|
| 1 | 114/1550 · 7.2% | 3/116 · 2.6% | 49/727 · 6.9% |
| 2 | 168/1527 · 10.9% | 4/156 · 2.6% | 55/230 · 24.7% |
| 3 | 131/1556 · 8.6% | 2/219 · 0.9% | 52/391 · 14.8% |
| 4 | 148/1552 · 9.7% | 8/311 · 2.8% | 37/329 · 12.2% |
| 5 | 138/1572 · 8.5% | 3/458 · 0.3% | 30/275 · 11.5% |
| 6 | 107/1590 · 6.6% | 0/539 · 0.0% | 11/151 · 8.4% |
| 7 | 125/1588 · 8.1% | 0/595 · 0.0% | 64/855 · 8.1% |
| 8 | 121/1589 · 7.8% | 0/595 · 0.0% | 61/841 · 9.4% |
| 9 | 128/1598 · 8.2% | 1/639 · 0.0% | 51/694 · 10.0% |
| 10 | 127/1600 · 7.9% | 0/625 · 0.0% | 62/833 · 9.2% |
| 11 | 126/1601 · 7.6% | 0/636 · 0.0% | 48/662 · 8.5% |
| 12 | 127/1599 · 8.0% | 0/637 · 0.0% | 45/587 · 8.3% |
| 13 | 127/1594 · 8.0% | 0/623 · 0.0% | 46/614 · 8.3% |
| 14 | 134/1590 · 8.4% | 0/641 · 0.0% | 31/407 · 9.6% |
| 15 | 130/1598 · 8.4% | 0/649 · 0.0% | 35/458 · 9.3% |
| 16 | 124/1596 · 7.9% | 0/655 · 0.1% | 34/479 · 7.4% |

## White

| Block | All choices | Opening | Won |
|---:|---:|---:|---:|
| 1 | 104/1518 · 6.6% | 1/118 · 0.8% | 53/788 · 6.8% |
| 2 | 226/1545 · 15.0% | 2/169 · 1.2% | 101/717 · 14.1% |
| 3 | 289/1516 · 18.8% | 1/212 · 0.5% | 109/626 · 18.2% |
| 4 | 470/1520 · 30.8% | 10/316 · 2.9% | 141/511 · 29.3% |
| 5 | 624/1500 · 40.6% | 112/462 · 22.6% | 138/407 · 36.1% |
| 6 | 666/1482 · 44.1% | 106/529 · 17.9% | 164/403 · 42.4% |
| 7 | 961/1484 · 64.6% | 406/582 · 69.2% | 22/41 · 67.2% |
| 8 | 889/1483 · 59.2% | 370/606 · 59.6% | 104/203 · 56.2% |
| 9 | 899/1474 · 62.1% | 268/637 · 43.6% | 203/358 · 62.8% |
| 10 | 918/1472 · 62.2% | 263/628 · 40.5% | 116/210 · 61.6% |
| 11 | 904/1471 · 61.7% | 214/631 · 32.6% | 144/270 · 61.6% |
| 12 | 927/1473 · 63.2% | 168/636 · 27.1% | 76/136 · 62.6% |
| 13 | 909/1478 · 62.6% | 151/626 · 24.9% | 70/124 · 62.4% |
| 14 | 913/1482 · 61.6% | 147/649 · 22.6% | 183/315 · 61.6% |
| 15 | 897/1474 · 60.5% | 125/643 · 18.7% | 276/486 · 59.3% |
| 16 | 920/1476 · 62.3% | 125/649 · 19.3% | 145/247 · 59.0% |
