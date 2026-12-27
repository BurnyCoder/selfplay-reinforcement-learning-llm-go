# What the saved games show

Search predicted self-play outcomes with lower mean squared error than the network alone in 6 of 6 blocks over full games and 4 of 6 in the opening. A second pass would have won immediately in 529 positions. Search visited pass in 150 and the player chose it in 149. Taking the first winning second pass for either side would have changed 68 of 400 results. The player with that opportunity later drew 35 games and lost 33. This replay measures decisions in the recorded games. Playing strength requires separate matches.

[Errors, positions and denominators](values.md) · [Restart and numerical limits](../../reviews/08-recovery.md) · [Exploratory analysis plan](../../reviews/10-development-values.md)

A search can assign the right reward to a winning terminal edge and still fail to try it. To measure that distinction, check both the number of winning passes available and the number visited. To test playing strength independently, the pilot must still face the paired development opponents.
