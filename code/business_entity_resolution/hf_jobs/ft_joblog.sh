#!/bin/bash
# usage: joblog.sh <job_id> [tail_n] [max_time]
set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a
curl -s -N --max-time ${3:-20} -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/jobs/Arushhh/$1/logs" | python3 -c "
import sys,json
out=[]
for line in sys.stdin:
    line=line.strip()
    if not line.startswith('data:'): continue
    try: d=json.loads(line[5:].strip())
    except Exception: out.append(line[5:]); continue
    out.append(d.get('data', str(d)) if isinstance(d,dict) else str(d))
for l in out[-int(sys.argv[1]):]: print(l.rstrip())
" ${2:-40}
