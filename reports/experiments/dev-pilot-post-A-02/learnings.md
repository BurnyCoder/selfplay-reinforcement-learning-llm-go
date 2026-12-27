# What the saved games show

In 4 of 4 pilot blocks, search predicted self-play outcomes with lower mean squared error than the network alone. A second pass would have won immediately in 439 positions. Search visited pass in 99 and the player chose it in 98. Taking the first winning second pass for either side would have changed 63 of 192 results. The player with that opportunity later drew 32 games and lost 31. This replay measures decisions in the recorded games. Playing strength requires separate matches.

[Errors, positions and denominators](values.md) · [Restart and numerical limits](../../reviews/08-recovery.md) · [Exploratory analysis plan](../../reviews/10-development-values.md)

A search can assign the right reward to a winning terminal edge and still fail to try it. To measure that distinction, check both the number of winning passes available and the number visited. To test playing strength independently, the pilot must still face the paired development opponents.
