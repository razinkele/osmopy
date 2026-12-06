"""Pace the live movement map to what the browser can draw (frame backpressure).

The engine's step observer emits a snapshot at most every 0.5 s whatever the browser can draw.
A browser that draws the map slowly (software WebGL, a busy laptop, headless Chromium in CI)
fell further behind with every frame: the queued map messages delayed every other output
behind them, so a cancelled run kept reading "running" until the connection dropped (the
cancel e2e flakes of 2026-12-05/06, reproduced on two pinned cores).

So the browser acknowledges each map frame once it has painted after it
(``LIVE_FRAME_ACK_JS``), and the server sends the next frame only when the previous one is
acknowledged (``FramePacer``), always the latest snapshot. At most one frame is in flight on
any client. A frame that is never acknowledged (a lost message) holds the map for
``timeout_s`` at most.
"""

from __future__ import annotations

from dataclasses import dataclass

LIVE_MAP_ID = "live_map"
ACK_INPUT = f"{LIVE_MAP_ID}_frame_ack"

# Counts the deck.gl frame messages for the live map as Shiny receives them and reports the
# count once the browser has painted after one (two animation frames: the update is applied
# synchronously when the message is handled, and deck.gl draws it in the next frame). The
# server counts the same messages as it sends them, so "acked >= sent" means nothing is queued.
LIVE_FRAME_ACK_JS = f"""
(function () {{
  var FRAME_TYPES = {{deck_update: 1, deck_partial_update: 1}};
  var received = 0;
  $(document).on('shiny:message', function (e) {{
    var custom = e.message && e.message.custom;
    if (!custom) return;
    for (var type in custom) {{
      var payload = custom[type];
      if (!FRAME_TYPES[type] || !payload || payload.id !== {LIVE_MAP_ID!r}) continue;
      received += 1;
      var count = received;
      requestAnimationFrame(function () {{
        requestAnimationFrame(function () {{
          Shiny.setInputValue({ACK_INPUT!r}, count, {{priority: 'event'}});
        }});
      }});
    }}
  }});
}})();
"""


@dataclass
class FramePacer:
    """Server half of the live map's frame backpressure (one per session).

    ``sent`` counts the frame messages sent (``MapWidget.update``/``partial_update`` on the
    live map); the browser reports how many it has painted after. Neither count resets between
    runs, so a frame still in flight when a run ends is matched by the next run.
    """

    timeout_s: float = 5.0
    sent: int = 0
    sent_at: float | None = None

    def due(self, acked: int, now: float) -> bool:
        """May the next frame go out? Yes when every sent frame is acknowledged, or the last
        one has waited ``timeout_s`` without an acknowledgement."""
        if acked >= self.sent:
            return True
        return self.sent_at is not None and now - self.sent_at >= self.timeout_s

    def mark_sent(self, now: float, frames: int = 1) -> None:
        self.sent += frames
        self.sent_at = now
