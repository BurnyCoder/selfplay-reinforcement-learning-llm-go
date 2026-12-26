# Dashboard verification inventory

Test the public site and the loopback monitor separately. Keep the scripted replay labeled before model records exist.

- Check the first desktop and phone view, legible Go coordinates, contrast, readable move descriptions, panel alignment, keyboard focus and horizontal bounds. Capture both views and the public screenshot.
- Step backward and forward, use keyboard and range controls, run and pause playback, reach the terminal margin, restart, and switch to the heatmap and back. Check the capture against the recorded board.
- Inspect search visits, policy probabilities, action and full prompt. Check the final pass, the absence of a terminal prediction and a move with fewer than four distinct visits.
- Confirm pending arms remain separate from the scripted game. Filter and restore all rows. Check searched and direct columns, source links, paper, poster and primary status.
- Check empty and populated loss curves, switching metrics, hardware fields and the log display. Local logs must never be embedded in the static build.
- Explore disconnecting the live stream, changing between desktop and phone while playback runs and temporarily missing data. Compare screenshot boundaries with element bounds. Check error logs.

## Preflight observations · 26 December 2026

The [desktop](../../docs/assets/dashboard.png) and [phone](../../docs/assets/mobile.png) views showed the first replay controls inside their viewports without horizontal page overflow. The scripted example displayed the same E3 action, capture, two passes and White margin as the [saved history](../../results/rehearsal.json). Seeking, playing, pausing, restarting, toggling visits, choosing input or policy, expanding the diagram and resetting the model filter all worked on both layouts.

A local synthetic journal exercised the latest update, reward changes, returning to the offline replay, opening the event log and simulated disconnection. The monitor distinguished the disconnected state. One simultaneous Chromium request was reset in the first attempt. A separate reload succeeded, and the final loopback server uses a larger connection backlog. The [public deployment](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/) showed published data with no live journal request. Model output remains untested until public release.
