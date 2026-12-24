"""ncx with --parallel N (INFO mux=N, ncx_mux.inc): every request has an id and gets only its own lines, whatever order they come in."""

from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server


class Pump(unittest.TestCase):
    def test_lines_reach_their_request_only(self):
        eng = object.__new__(server.StrataEngine)
        eng.lines, eng.slot_q, eng.slot_busy = queue.Queue(), [], []
        a, b = queue.Queue(), queue.Queue()
        eng.mux_q = {1: a, 2: b}
        out = ["@1 T 11\n", "@2 RESUME 5\n", "@3 T 99\n", "@2 T 21\n", "@1 DONE 1 4 1.0 1.0 stop 0 0 0 1 2\n"]

        class Proc:
            stdout = iter(out)

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0
        eng.proc = Proc()
        t = threading.Thread(target=eng._pump, daemon=True)
        t.start()
        t.join(5)
        self.assertFalse(t.is_alive())
        drain = lambda q: [q.get_nowait() for _ in range(q.qsize())]
        got_a, got_b = drain(a), drain(b)
        self.assertEqual([x.strip() for x in got_a if x], ["T 11", "DONE 1 4 1.0 1.0 stop 0 0 0 1 2"])
        self.assertEqual([x.strip() for x in got_b if x], ["RESUME 5", "T 21"])
        self.assertEqual((got_a[-1], got_b[-1]), (None, None))      # the engine is gone: nobody is left waiting


if __name__ == "__main__":
    unittest.main()