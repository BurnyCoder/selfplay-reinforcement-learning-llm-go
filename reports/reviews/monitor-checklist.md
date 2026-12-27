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

A local synthetic journal exercised the latest update, reward changes, returning to the offline replay, opening the event log and simulated disconnection. The monitor distinguished the disconnected state. One simultaneous Chromium request was reset in the first attempt. A separate reload succeeded, and the final loopback server uses a larger connection backlog. The [public deployment](https://burnycoder.github.io/selfplay-reinforcement-learning-llm-go/) showed published data with no live journal request. At preflight, real model output was still untested.

## During the post-trained pilot · 26 December 2026

A fresh Chromium session reproduced a connection reset while loading the script and a large image from the local server. Increasing the backlog alone had been insufficient. The [server](../../src/go_study/monitor.py) now supports [persistent HTTP connections with exact byte lengths](https://docs.python.org/3.12/library/http.server.html#http.server.BaseHTTPRequestHandler.protocol_version). A [test](../../tests/test_monitor.py) reads the study and live records over one connection. I restarted just the read-only local monitor, leaving the training process intact.

The first live rendering also labeled an old board as live after a worker completed. [Browser regression tests](../../tests/test_dashboard.py) exercise a running worker, an old update, a pause, completion and a partial evaluation. They check that the batch score stays associated with the opponent, mode and checkpoint that produced it. The current direct or searched move can belong to a different batch. A separate public rendering test requests no local journal.

The real pilot showed the board and move, hardware samples, elapsed time, last saved checkpoint and remaining update budget on desktop and phone. Active games decreased as some ended. The [released timing replay](03-execution.md) remains separate from the private stream. A sampled decision and the latest batched forward need not be the same position.

## Clients requesting connection closure · 27 December 2026

The [earlier monitor](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/ad21d8e/src/go_study/monitor.py) could still reset a short-lived Windows connection while the client read the home page. The monitor test failed on a body read. Persistent requests worked in the corresponding local checks. The [first adjustment](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/2e215bb/src/go_study/monitor.py) added a close response header and a bounded wait *after* shutting down the write side. A request for the larger data file still timed out.

[HTTP/1.1 §9.6](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.6) explains the possibility of losing unread data at closure. [CPython](https://github.com/python/cpython/blob/3.12/Lib/socketserver.py#L470-L483) already shuts down writes before closing the socket. The [revised handler](https://github.com/BurnyCoder/selfplay-reinforcement-learning-llm-go/blob/d165acb/src/go_study/monitor.py) keeps the close header and briefly waits for the reader to disconnect before delegating shutdown to Python. The byte count lets the reader identify a complete response. This is a local workaround. The tests do not identify the underlying system component or guarantee delivery if a client disconnects early.

[Regression tests](../../tests/test_monitor.py) require both reuse of an open connection and a fresh connection after an explicit close. Repeated local reads with [urllib](https://docs.python.org/3/library/urllib.request.html) and [http.client](https://docs.python.org/3/library/http.client.html) retrieved the page and the study record byte for byte with the revised handler. [Full test record](../../results/checks/draw-monitor-tests.json). Only the monitor restarted. Model execution and checkpoint state were independent of this change.
