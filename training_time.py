"""How long did the trainings take? Reads queue/log.txt; the time in which the queue was held from outside is left out.

    python training_time.py
"""
import collections
import datetime
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def minutes(lines):
    """Minutes for each job, without the pauses."""
    out, begin, held, pause, job = collections.OrderedDict(), None, 0.0, None, None
    for line in lines:
        m = re.match(r"== (\S+ \S+) (start|done|FAILED|PAUSED|goes on)\s*:?(.*)", line)
        if not m:
            continue
        now, what, rest = datetime.datetime.fromisoformat(m[1]), m[2], m[3]
        if what == "start":
            begin, held, job = now, 0.0, rest.strip()
        elif what == "PAUSED" and pause is None:
            since = re.search(r"\(since (\d\d:\d\d:\d\d)\)", line)
            pause = now
            if since:
                pause = datetime.datetime.combine(now.date(), datetime.time.fromisoformat(since[1]))
                pause -= datetime.timedelta(days=pause > now)
        elif what == "goes on" and pause is not None:
            held, pause = held + (now - pause).total_seconds(), None
        elif what in ("done", "FAILED") and begin is not None:
            out[job] = out.get(job, 0) + ((now - begin).total_seconds() - held) / 60
            begin = None
    return out


if __name__ == "__main__":
    with open(os.path.join(HERE, "queue", "log.txt")) as f:
        jobs = minutes(f)
    for name, m in jobs.items():
        print(f"{name:16s} {m:6.1f} minutes")
    print(f"{'all':16s} {sum(jobs.values()) / 60:6.1f} hours")
