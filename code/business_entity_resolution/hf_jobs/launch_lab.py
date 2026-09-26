"""Launch a command on the HF Jobs CPU lane (hf_jobs/lab_job.sh), billed to the account of HF_TOKEN_2
(namespace anupamrawatIITB); the job receives HF_TOKEN (account Arushhh, owner of the private lab repo
Arushhh/xw-lab) as its secret. Tokens are read from the environment and never printed.

    set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a
    python hf_jobs/launch_lab.py --run-id RID --flavor cpu-performance --timeout 90m \
        --data 'norm_v2/t*.parquet,models/dg_ft_ce/*' --cmd 'python -m src.predict ... --out-dir $R/out' \
        --out '$R/out' [--env AMLC_FREQ_RATE=1] [--extra-pip xgboost==3.4.1] [--wait]

Inside the job: R=/workspace/amlc mirrors the box root /data/amlc for the downloaded patterns, CMD runs in $R/code.
Outputs land in Arushhh/xw-lab runs/<RID>/{out/..., lab_<RID>.log, status.json}; fetch them on the box with
scripts/lab_fetch.py. --wait polls until the job ends and prints the cost at the flavour's list price.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

import requests
from huggingface_hub import HfApi

NS = "anupamrawatIITB"
PRICE_H = {"cpu-upgrade": 0.03, "cpu-performance": 1.90, "cpu-xl": 1.00, "l4x4": 3.80, "a10g-largex4": 5.00,
           "a100-large": 2.50, "rtx-pro-6000x4": 11.0, "a10g-largex2": 3.00}


def to_seconds(s: str) -> int:
    m = re.fullmatch(r"(\d+)([smhd]?)", s)
    if not m:
        raise SystemExit(f"bad duration {s}")
    return int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--flavor", default="cpu-performance")
    ap.add_argument("--timeout", default="90m")
    ap.add_argument("--data", default="", help="comma list of allow_patterns (repo paths mirroring /data/amlc)")
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE for the job (repeatable)")
    ap.add_argument("--extra-pip", default="")
    ap.add_argument("--image", default="python:3.12")
    ap.add_argument("--repo", default="Arushhh/xw-lab")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.run_id):
        raise SystemExit("run id: letters, digits, _ . - only")
    tmo = to_seconds(a.timeout)
    env = {"RUN_ID": a.run_id, "CMD": a.cmd, "OUT": a.out, "DATA_PATTERNS": a.data, "LAB_REPO": a.repo,
           "LAB_FLAVOR": a.flavor, "CMD_TIMEOUT": f"{max(tmo - 900, 300)}s", "PYTHONUNBUFFERED": "1",
           "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    if a.extra_pip:
        env["EXTRA_PIP"] = a.extra_pip
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    boot = ("set -o pipefail; pip install -q --no-cache-dir --root-user-action=ignore huggingface_hub==2.0.0 hf-xet==1.6.0 2>&1 | tail -1; "
            "python -c \"import os; from huggingface_hub import hf_hub_download; "
            f"hf_hub_download('{a.repo}', 'code/hf_jobs/lab_job.sh', repo_type='dataset', local_dir='/workspace/boot', "
            "token=os.environ['HF_TOKEN'])\" && bash /workspace/boot/code/hf_jobs/lab_job.sh")
    api = HfApi(token=os.environ["HF_TOKEN_2"])
    job = api.run_job(image=a.image, command=["bash", "-lc", boot], env=env, secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                      flavor=a.flavor, timeout=a.timeout, namespace=NS)
    t_launch = time.time()
    print(f"launched lab run {a.run_id}: job {job.id} flavor {a.flavor} timeout {a.timeout} ns {NS} url {job.url}", flush=True)
    if not a.wait:
        return 0
    stage, t_start = None, None
    while True:
        time.sleep(30)
        j = api.inspect_job(job_id=job.id, namespace=NS)
        st = j.status.stage
        if st != stage:
            print(f"[{time.strftime('%H:%M:%S')}] {st}", flush=True)
            stage = st
        if st == "RUNNING" and t_start is None:
            t_start = time.time()
        if st in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
    run_s = time.time() - (t_start or t_launch)
    # tail of the job log (JSON lines on the logs endpoint)
    try:
        r = requests.get(f"https://huggingface.co/api/jobs/{NS}/{job.id}/logs", timeout=30, stream=True,
                         headers={"Authorization": f"Bearer {os.environ['HF_TOKEN_2']}"})
        lines = [ln for ln in r.iter_lines(decode_unicode=True) if ln]
        print("\n".join(lines[-40:]))
    except Exception as e:  # noqa: BLE001
        print(f"(log fetch failed: {type(e).__name__})")
    price = PRICE_H.get(a.flavor)
    cost = f"${run_s / 3600 * price:.2f}" if price else "n/a"
    print(f"job {job.id} {stage}; ~{run_s / 60:.1f} min running; est cost {cost} at list price", flush=True)
    return 0 if stage == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
