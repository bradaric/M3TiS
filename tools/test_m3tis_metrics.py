import io
import json
import sqlite3
import unittest
from contextlib import redirect_stdout

import m3tis_metrics as metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.source = sqlite3.connect(":memory:")
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.source.close)
        self.addCleanup(self.db.close)
        self.source.executescript("""
            CREATE TABLE session_v2(id, parent_id, fork_session_id, model);
            CREATE TABLE session_message(id, session_id, type, seq, time_created, data);
        """)
        self.model = {"id": "qwen4-35b-a3b-384k", "providerID": "m3tis"}
        self.source.execute("INSERT INTO session_v2 VALUES ('private',NULL,NULL,?)",
                            (json.dumps(self.model),))
        self.message(1, "user", 1000)

    def message(self, seq, kind, start, **fields):
        data = dict(text="sensitive prompt", content=["private tool output"], **fields)
        data.setdefault("time", {})["created"] = start
        self.source.execute("INSERT INTO session_message VALUES (?,?,?,?,?,?)",
                            (str(seq), "private", kind, seq, start, json.dumps(data)))

    def call(self, seq=2, start=1100):
        self.message(seq, "assistant", start, model=self.model, finish="tool-calls",
                     time=dict(firstToken=start+300, streamed=start+600, completed=start+3000),
                     tokens=dict(input=300, output=90, cache=dict(read=9700, write=0)))

    def log(self, cached=9700, disk="", end=1695):
        return {"__REALTIME_TIMESTAMP": str(end*1000),
                "_EXE": "/releases/abc1234/m3tis-abc1234-384k",
                "_CMDLINE": "m3tis serve /weights --drafter /models--dari-ai--Qwen4-35B-A3B-DFlash2-Agent/snapshots/a --model-name qwen4-35b-a3b-384k",
                "MESSAGE": f"[serve chatcmpl-m3tis-7 stream=true] prompt=10000 (cached={cached}{disk} in 0.210s, 123.4 tok/s) | gen=90 (10.0 tok/s)"}

    def collect(self, *logs):
        metrics.collect(self.source, self.db, lambda since: iter(logs))

    def test_retry_tool_time_and_late_idle(self):
        self.call()
        self.message(3, "assistant", 4200, model=self.model, finish="error",
                     time=dict(completed=4600), retry={"attempt": 2, "error": "sensitive"})
        self.call(4, 7200)
        self.collect(self.log())
        self.assertEqual(self.db.execute("SELECT count(wall_ms) FROM turns").fetchone(), (0,))
        self.message(5, "idle", 10300, outcome="succeeded")
        for _ in range(2):
            self.collect(self.log(), self.log(disk=" disk", end=7800))
        self.collect()  # journal rotation must not erase verified samples
        self.assertEqual(self.db.execute("SELECT wall_ms,prompt_tokens FROM turns").fetchall(),
                         [(9300, 10000)])
        self.assertEqual(self.db.execute("""
            SELECT ttft_ms,prompt_tokens,cached_tokens,source,prefill_ms,build_sha
            FROM calls ORDER BY start_ms""").fetchall(),
            [(300, 10000, 9700, "ram", 210, "abc1234"),
             (None, None, None, None, None, None),
             (300, 10000, 9700, "disk", 210, "abc1234")])
        self.assertNotRegex("\n".join(self.db.iterdump()), "private|sensitive|tool output")

    def test_conflict_ambiguity_and_unrelated_requests(self):
        self.call()
        self.collect(self.log(cached=100))
        self.assertEqual(self.db.execute("SELECT comparison,source FROM calls").fetchone(),
                         ("mismatch", None))
        self.collect(self.log(), self.log(end=1702))
        self.assertEqual(self.db.execute("SELECT comparison,prefill_ms FROM calls").fetchone(),
                         ("ambiguous", None))
        self.collect(self.log(end=4100))
        self.assertIsNone(self.db.execute("SELECT build_sha FROM calls").fetchone()[0])
        self.call(3, 1110)
        self.collect(self.log())
        self.assertEqual(self.db.execute("SELECT count(source) FROM calls").fetchone(), (0,))

    def test_model_switch_does_not_misattribute_turn(self):
        self.call()
        other = {"providerID": "another", "id": self.model["id"]}
        self.message(3, "model-switched", 4150, model=other, previous=self.model)
        self.source.execute("UPDATE session_v2 SET model=?", (json.dumps(other),))
        self.message(4, "assistant", 4200, model=other, time=dict(completed=5000))
        self.message(5, "idle", 5100, outcome="succeeded")
        self.collect()
        self.assertEqual(self.db.execute("SELECT count(*) FROM calls").fetchone(), (1,))
        self.assertEqual(self.db.execute("SELECT count(*) FROM turns").fetchone(), (0,))

    def test_resumed_session_does_not_invent_a_user_turn(self):
        self.call()
        self.message(3, "idle", 4110, outcome="succeeded")
        self.message(4, "synthetic", 5000)
        self.call(5, 5200)
        self.message(6, "idle", 8400, outcome="succeeded")
        self.collect()
        self.assertEqual(self.db.execute("SELECT count(*),count(turn_id) FROM calls").fetchone(),
                         (2, 1))
        self.assertEqual(self.db.execute("SELECT wall_ms FROM turns").fetchall(), [(3110,)])

    def test_unrelated_drafter_and_incomplete_steps(self):
        self.call()
        self.message(3, "assistant", 4200, model=self.model)
        log = self.log()
        log["_CMDLINE"] = log["_CMDLINE"].replace("dari-ai", "other")
        self.collect(log)
        self.assertEqual(self.db.execute("SELECT comparison FROM calls").fetchall(), [(None,)])

    def test_summary_one_turn_multiple_calls_and_missing_usage(self):
        self.call()
        self.call(3, 4100)
        self.message(4, "idle", 7200, outcome="succeeded")
        self.message(5, "user", 8000)
        self.message(6, "assistant", 8100, model=self.model, time=dict(completed=8300))
        self.message(7, "idle", 8400, outcome="failed")
        self.collect()
        with redirect_stdout(io.StringIO()) as out:
            metrics.summary(self.db)
        self.assertIn("97.0%", out.getvalue())
        self.assertIn("100.0%", out.getvalue())
        self.assertIn("6.200", out.getvalue())
        self.assertEqual(metrics.percentiles(range(1, 21)), (10.5, 19))
        self.assertEqual(metrics.percentiles([]), (None, None))


if __name__ == "__main__":
    unittest.main()
