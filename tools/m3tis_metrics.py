#!/usr/bin/python3 -I
"""Local, read-only OpenCode V2 and M3TiS journal sampler. No inference calls."""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path

MODEL = "qwen4-35b-a3b-384k"
OPENCODE = Path.home() / ".local/share/opencode/opencode.db"
LOG = Path.home() / ".local/state/m3tis-metrics/metrics.sqlite3"

# Include sessions switched away from M3TiS, but filter individual steps too.
# Project only metrics; never fetch message content, parts, errors or titles.
MESSAGES = """
SELECT session_id, m.id, m.type, m.time_created,
       json_extract(data,'$.model.providerID')='m3tis' AND json_extract(data,'$.model.id')=?,
       json_extract(data,'$.time.firstToken'), json_extract(data,'$.time.streamed'),
       json_extract(data,'$.time.completed'), json_extract(data,'$.tokens.input'),
       json_extract(data,'$.tokens.cache.read'), json_extract(data,'$.tokens.cache.write'),
       json_extract(data,'$.tokens.output'), json_extract(data,'$.outcome'),
       json_extract(data,'$.status')
FROM session_message m
WHERE m.type IN ('user','assistant','compaction','idle') AND session_id IN (
    SELECT id FROM session_v2 s
    WHERE parent_id IS NULL AND fork_session_id IS NULL
    AND EXISTS (SELECT 1 FROM session_message u WHERE u.session_id=s.id AND u.type='user')
    AND (
        json_extract(s.model,'$.providerID')='m3tis' OR EXISTS (
            SELECT 1 FROM session_message x
            WHERE x.session_id=s.id AND x.type='model-switched'
              AND (json_extract(x.data,'$.previous.providerID')='m3tis'
                   OR json_extract(x.data,'$.model.providerID')='m3tis')
        )
    )
) ORDER BY session_id, m.seq
"""


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def samples(source):
    calls, turns = [], []
    for sid, rows in groupby(source.execute(MESSAGES, (MODEL,)), lambda r: r[0]):
        turn = None
        for row in rows:
            (_, mid, kind, start, target, first, streamed, completed, uncached,
             read, write, output, outcome, status) = row
            if kind == "user":
                turn, user_start, steps, mixed = key(mid), start, [], False
            elif kind == "idle":
                if turn and steps and not mixed and start >= user_start:
                    if outcome in ("succeeded", "interrupted", "failed"):
                        turns.append((turn, user_start, start-user_start, steps[0], outcome))
                turn = None
            elif not target:
                mixed = True
            else:
                if completed is None and not (kind == "compaction" and status == "completed"):
                    continue
                prompt = None if None in (uncached, read, write) else uncached + read + write
                ttft = first-start if first is not None and first >= start else None
                if turn:
                    steps.append(prompt)
                calls.append((key(mid), key(sid), turn, kind, start, ttft, streamed, prompt, read, output))
    return calls, turns


def journal(since):
    cmd = ["/usr/bin/journalctl", "--user", "-u", "m3tis.service", "--no-pager",
           "--since", f"@{since}", "-g", r"^\[serve chatcmpl-m3tis-", "-o", "json",
           "--output-fields=MESSAGE,_EXE,_CMDLINE"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            yield json.loads(line)
        if proc.wait() not in (0, 1):  # 1 also means no matching entries
            raise OSError("journal query failed")


REQUEST = re.compile(
    r"^\[serve chatcmpl-m3tis-\d+ stream=(?:true|false)\] prompt=(\d+) "
    r"\(cached=(\d+)( disk)? in (\d+\.\d+)s, [\d.]+ tok/s\) \| gen=(\d+) "
)


def compare(calls, logs):
    # The server logs completion at stream end, NOT after local tools finish.
    # Request sequence numbers restart with the server, so don't join on them.
    by_second = defaultdict(list)
    for entry in logs:
        cmd = entry.get("_CMDLINE", "")
        if not isinstance(cmd, str) or not re.search(rf"--model-name {MODEL}(?: |$)", cmd):
            continue
        if not re.search(r"--drafter \S*models--dari-ai--Qwen4-35B-A3B-DFlash2-Agent/", cmd):
            continue
        message = entry.get("MESSAGE")
        match = REQUEST.match(message) if isinstance(message, str) else None
        if not match:
            continue
        prompt, cached, disk, seconds, generated = match.groups()
        exe = entry.get("_EXE", "")
        build = re.search(r"/m3tis-([0-9a-f]{7,40})(?:-384k)?$", exe) if isinstance(exe, str) else None
        end = int(entry["__REALTIME_TIMESTAMP"]) // 1000
        source = "disk" if disk else ("ram" if int(cached) else "none")
        by_second[end//1000].append((end, int(generated), int(prompt), int(cached),
                                     source, round(float(seconds)*1000), build[1] if build else None))

    matches, owners = {}, Counter()
    for mid, _, _, _, start, _, end, prompt, cached, output in calls:
        if None in (end, prompt, cached, output):
            continue
        candidates = [r for sec in range(end//1000-1, end//1000+2) for r in by_second[sec]
                      if r[0] >= start and abs(r[0]-end) <= 500 and r[1] == output]
        exact = [r for r in candidates if r[2:4] == (prompt, cached)]
        if exact:
            owners.update(exact)
            matches[mid] = exact
        elif len(candidates) == 1:
            matches[mid] = []
    for mid, exact in matches.items():
        if not exact:
            yield "mismatch", None, None, None, mid
        elif len(exact) != 1 or owners[exact[0]] != 1:
            yield "ambiguous", None, None, None, mid
        else:
            yield "matched", *exact[0][4:], mid


def collect(source, db, read_logs=journal):
    calls, turns = samples(source)
    ends = [row[6] for row in calls if row[6] is not None]
    checks = []
    if ends:
        try:
            checks = list(compare(calls, read_logs(min(ends)//1000-1)))
        except (OSError, json.JSONDecodeError):
            print("Journal unavailable; collected OpenCode metrics only.", file=sys.stderr)
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS calls (
            id TEXT PRIMARY KEY, session_id TEXT, turn_id TEXT, kind TEXT,
            start_ms INTEGER, ttft_ms INTEGER, streamed_ms INTEGER,
            prompt_tokens INTEGER, cached_tokens INTEGER, output_tokens INTEGER,
            comparison TEXT, source TEXT, prefill_ms INTEGER, build_sha TEXT
        ) STRICT""")
        db.execute("""CREATE TABLE IF NOT EXISTS turns (
            id TEXT PRIMARY KEY, start_ms INTEGER, wall_ms INTEGER,
            prompt_tokens INTEGER, outcome TEXT
        ) STRICT""")
        # Final V2 messages are immutable. Re-reading history picks up late idle
        # markers and journal lines without losing matches after log rotation.
        db.executemany("""INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL)
                          ON CONFLICT(id) DO NOTHING""", calls)
        db.executemany("INSERT INTO turns VALUES (?,?,?,?,?) ON CONFLICT(id) DO NOTHING", turns)
        db.executemany("""UPDATE calls SET comparison=?,source=?,prefill_ms=?,build_sha=?
                          WHERE id=?""", checks)


def percentiles(values):
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None, None
    return statistics.median(ordered), ordered[math.ceil(.95*len(ordered))-1]


def summary(db):
    def bucket(n):
        if n is None:
            return 6
        return sum(n >= k*1024 for k in (16, 32, 64, 128, 256))

    calls, turns = defaultdict(list), defaultdict(list)
    for row in db.execute("SELECT prompt_tokens,cached_tokens,ttft_ms FROM calls"):
        calls[bucket(row[0])].append(row)
    for prompt, wall in db.execute("SELECT prompt_tokens,wall_ms FROM turns WHERE outcome='succeeded'"):
        turns[bucket(prompt)].append(wall)
    print("Prompt     Calls   Hit%  Token%  TTFT p50s  TTFT p95s  Turns  Turn p50s  Turn p95s")
    for i, label in enumerate(("<16K", "16-32K", "32-64K", "64-128K", "128-256K", ">=256K", "")):
        if not calls[i] and not turns[i]:
            continue
        known = [(p, c) for p, c, _ in calls[i] if p and c is not None]
        hit = token = ""
        if known:
            hit = f"{sum(c > 0 for p,c in known)/len(known):.1%}"
            token = f"{sum(c for p,c in known)/sum(p for p,c in known):.1%}"
        ttft = percentiles(t for _, _, t in calls[i])
        wall = percentiles(turns[i])
        a, b, c, d = ["" if x is None else f"{x/1000:.3f}" for x in (*ttft, *wall)]
        print(f"{label:<9}{len(calls[i]):7} {hit:>6} {token:>7} {a:>10} {b:>10} {len(turns[i]):6} {c:>10} {d:>10}")
    print("Hit: calls with any cached prefix. Token: cached / prompt tokens.")
    print("Successful turns: first call's size, user to idle. K=1024. Missing values excluded.")
    print("Journal:", ", ".join(f"{status or 'unmatched'}={count}" for status, count in
                              db.execute("SELECT comparison,count(*) FROM calls GROUP BY comparison")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "summary"])
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "summary":
        with closing(sqlite3.connect(LOG.as_uri()+"?mode=ro", uri=True)) as db:
            summary(db)
        return
    LOG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(OPENCODE.as_uri()+"?mode=ro", uri=True)) as source, \
            closing(sqlite3.connect(LOG)) as db:
        source.execute("PRAGMA temp_store=MEMORY")
        collect(source, db)


if __name__ == "__main__":
    main()
