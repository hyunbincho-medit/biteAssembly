"""Summarize local T-017 Codex counters, never export log text or call a model."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import json

def snapshot(day, host=Path('refine/runs/T-017/host')):
    launches = re.findall(r'^('+day+r'-\d{6}) (hourly|event) started\b', (host/'events.log').read_text(), re.M)
    used = []
    for stamp,mode in launches:
        log = host/(stamp+'-'+mode+'.log')
        if not log.is_file():
            continue
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-2048))
            tail = f.read()
        match = re.search(rb'(?:^|\n)tokens used\r?\n([0-9,]+)\s*$', tail)
        if match:
            used.append(int(match[1].replace(b',',b'')))
    return dict(day=day, calls=len(launches), with_counter=len(used), missing=len(launches)-len(used),
                reported_tokens=sum(used), min_tokens=min(used,default=None),max_tokens=max(used,default=None))

if __name__=='__main__':
    print(json.dumps(snapshot(datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d'))))
