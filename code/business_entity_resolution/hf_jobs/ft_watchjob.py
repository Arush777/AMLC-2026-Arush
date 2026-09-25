"""Poll an HF job's logs + status; print new interesting lines (deduped). usage: watchjob.py <job_id> <regex> [interval]"""
import sys, re, json, time, subprocess, os
jid, pat = sys.argv[1], re.compile(sys.argv[2]); iv = int(sys.argv[3]) if len(sys.argv) > 3 else 90
tok = None
for l in open('/Users/ashoksharma/AMLC_2026/.env'):
    if l.startswith('HF_TOKEN='): tok = l.split('=', 1)[1].strip().strip('"').strip("'")
seen = set(); last_stage = None
while True:
    try:
        r = subprocess.run(['curl', '-s', '-N', '--max-time', '25', '-H', f'Authorization: Bearer {tok}',
                            f'https://huggingface.co/api/jobs/Arushhh/{jid}/logs'], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if not line.startswith('data:'): continue
            try: d = json.loads(line[5:].strip()); txt = d.get('data', '') if isinstance(d, dict) else str(d)
            except Exception: txt = line[5:]
            txt = txt.rstrip()
            if txt and txt not in seen:
                seen.add(txt)
                if pat.search(txt): print(txt[:400], flush=True)
        s = subprocess.run(['curl', '-s', '--max-time', '20', '-H', f'Authorization: Bearer {tok}',
                            f'https://huggingface.co/api/jobs/Arushhh/{jid}'], capture_output=True, text=True)
        st = json.loads(s.stdout).get('status', {})
        stage = st.get('stage')
        if stage != last_stage:
            print(f'[status] job {jid[:8]} stage={stage} msg={st.get("message")} at {time.strftime("%H:%M:%S")} local', flush=True)
            last_stage = stage
        if stage in ('COMPLETED', 'ERROR', 'CANCELED', 'DELETED'):
            break
    except Exception as ex:
        print(f'[watch error] {ex!r}', flush=True)
    time.sleep(iv)
