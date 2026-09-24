# Hugging Face: token and GPU jobs

Paste this into your Claude session with your token. It covers only the
Hugging Face specifics that are easy to get wrong.

---

## Token

Keep it in `.env` next to the project, and put `.env` in `.gitignore`:

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
```

Load it without printing it:

```bash
set -a && . ./.env && set +a
```

Verify it before relying on it:

```bash
curl -s -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2
```

Check the permissions in the response. You need `job.write` to launch compute,
`repo.write` to push results, `repo.content.read` to download.

**Fine-grained tokens fail confusingly.** The API will report that you have
write access to a repo while pushes still return 403, because it is reporting
*your* permission, not the *token's* granted scope. A fine-grained token needs
both the repository listed in its access list and the write permission ticked.
Classic tokens avoid this.

### Gated repos

Test access before building on a gated model or dataset. Gates are either
auto-approve (accept terms, instant) or manual (a human approves, possibly
days).

```bash
curl -sIL -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/<repo>/resolve/main/config.json" | grep -i '^HTTP'
```

200 means you are in. 403 means you are not.

---

## Credits

Check <https://huggingface.co/settings/billing>. There are two separate buckets
and they do not substitute for each other:

- **Credits** (a balance) pay for Jobs, Spaces, Endpoints.
- **Inference Providers credits** pay for API calls to hosted models and cannot
  buy GPU time.

Approximate rates: `t4-medium` $0.60/hr, `l4x1` $0.80, `l40sx1` $1.80,
`a100-large` $2.50 (A100 80GB), `h100` higher. `cpu-basic` is free.

### vCPU is bundled with the GPU tier

There is no "small GPU, many cores" option. Every single-GPU flavor tops out at
12 vCPU no matter what you pay: `a100-large` at $2.50/hr gives the same 12 cores
as `a10g-large` at $1.50/hr. Getting more cores means buying more GPUs.

| flavor | vCPU | RAM | GPU | $/hr |
|---|---|---|---|---|
| cpu-basic | 2 | 16 GB | none | free |
| cpu-upgrade | 8 | 32 GB | none | 0.03 |
| cpu-xl | 64 | n/a | none | cheap, not listed on the pricing page |
| t4-medium | 8 | 30 GB | T4 16GB | 0.60 |
| l4x1 | 8 | 30 GB | L4 24GB | 0.80 |
| a10g-large | 12 | 46 GB | A10G 24GB | 1.50 |
| l40sx1 | 8 | 62 GB | L40S 48GB | 1.80 |
| a100-large | 12 | 142 GB | A100 80GB | 2.50 |
| a10g-largex2 | 24 | 92 GB | 2x A10G | 3.00 |
| l4x4 | 48 | 186 GB | 4x L4 24GB | 3.80 |
| a10g-largex4 | 48 | 184 GB | 4x A10G | 5.00 |
| l40sx4 | 48 | 382 GB | 4x L40S | 8.30 |
| a100x4 | 48 | 568 GB | 4x A100 | 10.00 |
| a100x8 | 96 | 1136 GB | 8x A100 | 20.00 |
| l40sx8 | 192 | 1534 GB | 8x L40S | 23.50 |

`cpu-xl` is worth knowing about: 64 vCPU, more than any single-GPU flavor and
more than the 48-core multi-GPU ones, at CPU-tier pricing. It does not appear on
the pricing page but the CLI accepts it. If your CPU-bound work is separable
from training, run it there and cache the result to a dataset repo rather than
paying GPU rates to run preprocessing.

**Billing is by actual runtime, not by the timeout you set.** A job with a
5-hour cap that finishes in 70 minutes costs 70 minutes. The timeout is a
kill-switch, not a reservation, so set it generously.

---

## Jobs

### Launching

```bash
hf jobs run \
  --flavor a100-large \
  --timeout 180m \
  --secrets HF_TOKEN \
  -e SOME_VAR=value \
  -d \
  huggingface/trl \
  bash -lc 'your commands'
```

`--secrets HF_TOKEN` forwards your local token into the job so it can download
gated repos and push results. `-e` sets non-secret env vars. `-d` detaches and
prints the job ID.

### Four things that silently fail

**The default timeout is 30 minutes.** Omit `--timeout` and the job is killed
with status `ERROR` and message `Job timeout`, which looks like a crash. Old
failed jobs in a history with that message are usually this.

**Timeout takes a single unit.** `--timeout 150m` works. `--timeout 2h30m` is
rejected and the launch produces no job at all. If you get no job ID back, check
this first.

**The CLI can swallow your command's flags.** A launch can record
`["bash", "script"]` instead of `["bash", "-lc", "script"]`, in which case bash
treats the whole script as a filename and exits 127 with no output. After
launching, run `hf jobs inspect <id>` and confirm the `command` array starts
with `["bash", "-lc", ...]`.

**Job IDs are bare.** The CLI prepends your namespace, so passing
`you/<job-id>` builds `/api/jobs/you/you/<id>` and 404s. Use the ID alone.

### Watching

```bash
hf jobs ps               # what is running
hf jobs cancel <id>      # stops billing immediately
hf jobs inspect <id>     # status, flavor, env, recorded command
hf jobs logs <id>        # streams, does NOT exit while the job runs
```

Because `logs` streams, redirect it rather than calling it inline:

```bash
nohup hf jobs logs <id> > job.log 2>&1 &
```

`hf jobs ps` returning "No jobs found" is your confirmation that nothing is
being charged.

---

## Ephemeral disk

**A job's filesystem is destroyed when it exits.** There is no downloading
results afterwards. Anything you want must be pushed to the Hub during the run.

### upload_file does not create the repo

It fails, retries, and gives up. Create first:

```python
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("user/results", repo_type="model", exist_ok=True)
api.upload_file(path_or_fileobj="metrics.json", path_in_repo="metrics.json",
                repo_id="user/results", repo_type="model")
```

### Training checkpoints

```yaml
push_to_hub: true
hub_model_id: "user/my-model"
hub_strategy: "all_checkpoints"   # the default, every_save, OVERWRITES
save_steps: 100
```

---

## Moving code and data into a job

Stage it in a Hub dataset repo and have the job pull it. Easier than nested
quoting in a long inline script, and you can fix and relaunch without rebuilding
the command.

```bash
# locally
hf upload user/job-data ./staging . --repo-type dataset --private

# in the job
hf download user/job-data --repo-type dataset --local-dir /workspace/in
bash /workspace/in/run.sh
```

`hf upload` takes positional arguments: `<repo-id> <local-path> <path-in-repo>`.
There is no `--path-in-repo` flag.

---

## Checklist

1. `.env` holds `HF_TOKEN`, `.env` is gitignored
2. `whoami-v2` shows the right user with `job.write` and `repo.write`
3. Credits are in the Jobs bucket, not Inference Providers
4. Gated repos return 200
5. Results repo created with `create_repo(exist_ok=True)` before any upload
6. `--timeout` set explicitly, single unit, generous
7. `hf jobs inspect` confirms the command parsed correctly
8. Logs redirected to a file, not read inline
9. `hf jobs ps` empty when done
