"""HF Job (a100-large): contrastive fine-tuning of intfloat/multilingual-e5-large on AMLC 2026 training triplets.

Data  : Arushhh/amlc-work ft/train_triplets.parquet (anchor_text, positive_text, negative_text, ..., split in {train,val});
        texts already carry the "query: " prefix (same text construction as encode_e5.py, variant "full").
Recipe: sentence-transformers SentenceTransformerTrainer, MultipleNegativesRankingLoss (in-batch negatives + the mined hard
        negative column), batch 128 (BatchSamplers.NO_DUPLICATES so a batch never holds the same text twice), lr 2e-5,
        linear schedule with 5% warmup, 1 epoch, max_seq_length 80, bf16 autocast, fused AdamW.
Logging: train loss every 200 steps (with rate and ETA in UTC and IST); validation loss (20k held-out triplets, disjoint
        S1 entities) before training and at 25/50/75/100% of the steps.
Output: model pushed to OUT_REPO (created private if missing) at the halfway checkpoint (repo root + branch 'halfway')
        and at the end (repo root, + branch 'final'); PUSH_REV/BRANCH_PREFIX redirect pushes for dry runs; train_log.json uploaded next to the weights and to
        Arushhh/amlc-work ft/train_log.json.
Env   : BASE_MODEL, OUT_REPO, BS, LR, EPOCHS, MAXLEN, WARMUP, GC (gradient checkpointing, 0/1), MAX_STEPS (smoke tests),
        TRAIN_LIMIT / VAL_LIMIT (row caps, smoke tests), PUSH (1/0), DATA (local parquet instead of the Hub).
"""
import os, sys, time, json, math, threading, datetime

import torch
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO_DATA = 'Arushhh/amlc-work'
BASE_MODEL = os.environ.get('BASE_MODEL', 'intfloat/multilingual-e5-large')
OUT_REPO = os.environ.get('OUT_REPO', 'Arushhh/amlc-e5-ft')
BS = int(os.environ.get('BS', 128)); LR = float(os.environ.get('LR', 2e-5)); EPOCHS = float(os.environ.get('EPOCHS', 1))
MAXLEN = int(os.environ.get('MAXLEN', 80)); WARMUP = float(os.environ.get('WARMUP', 0.05))
GC = os.environ.get('GC', '0') == '1'; MAX_STEPS = int(os.environ.get('MAX_STEPS', -1))
TRAIN_LIMIT = int(os.environ.get('TRAIN_LIMIT', 0)); VAL_LIMIT = int(os.environ.get('VAL_LIMIT', 0))
PUSH = os.environ.get('PUSH', '1') == '1'; PUSH_REV = os.environ.get('PUSH_REV', 'main')
BRANCH_PREFIX = os.environ.get('BRANCH_PREFIX', ''); WORK = os.environ.get('WORKDIR', '/workspace/ft')
TOKEN = os.environ.get('HF_TOKEN')
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
T0 = time.time()


def log(*a):
    now = datetime.datetime.now(datetime.timezone.utc)
    print(f"[{now:%H:%M:%S}Z {now.astimezone(IST):%H:%M} IST +{time.time() - T0:6.0f}s]", *a, flush=True)


def eta_str(sec):
    t = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=sec)
    return f"{sec / 60:.1f} min (~{t:%H:%M}Z = {t.astimezone(IST):%H:%M} IST)"


def main():
    os.makedirs(WORK, exist_ok=True)
    import sentence_transformers, transformers, datasets
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    from transformers import TrainerCallback
    log('torch', torch.__version__, 'sentence-transformers', sentence_transformers.__version__, 'transformers',
        transformers.__version__, 'datasets', datasets.__version__)
    cuda = torch.cuda.is_available()
    if cuda:
        log('GPU', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB',
            'CPUs', os.cpu_count())
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    api = HfApi(token=TOKEN)
    if PUSH:
        api.create_repo(OUT_REPO, repo_type='model', private=True, exist_ok=True)
        if PUSH_REV != 'main':
            api.create_branch(OUT_REPO, branch=PUSH_REV, repo_type='model', exist_ok=True)
        log('model repo ready:', OUT_REPO, 'revision', PUSH_REV)

    # ---------------- data
    t = time.time()
    path = os.environ.get('DATA') or hf_hub_download(REPO_DATA, 'ft/train_triplets.parquet', repo_type='dataset',
                                                     token=TOKEN, local_dir=WORK)
    cols = ['anchor_text', 'positive_text', 'negative_text']
    df = pd.read_parquet(path, columns=cols + ['split'])
    tr, va = df[df.split == 'train'][cols], df[df.split == 'val'][cols]
    if TRAIN_LIMIT:
        tr = tr.head(TRAIN_LIMIT)
    if VAL_LIMIT:
        va = va.head(VAL_LIMIT)
    del df
    train_ds = datasets.Dataset.from_pandas(tr.reset_index(drop=True), preserve_index=False)
    val_ds = datasets.Dataset.from_pandas(va.reset_index(drop=True), preserve_index=False)
    log(f'data: train {len(train_ds)} triplets, val {len(val_ds)} triplets ({time.time() - t:.0f}s); example:',
        {k: train_ds[0][k] for k in cols})

    # ---------------- model
    t = time.time()
    model = SentenceTransformer(BASE_MODEL, device='cuda' if cuda else 'cpu')
    model.max_seq_length = MAXLEN
    if GC:
        model[0].auto_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    am = getattr(model[0].auto_model.config, '_attn_implementation', '?')
    log(f'model {BASE_MODEL} loaded in {time.time() - t:.0f}s: modules {[type(m).__name__ for m in model]}, '
        f'max_seq_length {model.max_seq_length}, attn {am}, grad-ckpt {GC}, '
        f'params {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M')
    loss = losses.MultipleNegativesRankingLoss(model)
    log(f'loss MultipleNegativesRankingLoss scale={loss.scale} sim={loss.similarity_fct.__name__}')

    steps_per_epoch = len(train_ds) // BS
    total = MAX_STEPS if MAX_STEPS > 0 else math.ceil(steps_per_epoch * EPOCHS)
    marks = {max(1, round(total * p)): int(p * 100) for p in (0.25, 0.5, 0.75, 1.0)}
    half = max(1, round(total * 0.5))
    log(f'plan: {total} optimizer steps (batch {BS}, {steps_per_epoch} steps/epoch), eval marks {marks}, half push at {half}')

    hist = dict(config=dict(base_model=BASE_MODEL, bs=BS, lr=LR, epochs=EPOCHS, max_seq_length=MAXLEN, warmup_ratio=WARMUP,
                            grad_ckpt=GC, loss='MultipleNegativesRankingLoss', scale=loss.scale,
                            batch_sampler='NO_DUPLICATES', bf16=cuda, n_train=len(train_ds), n_val=len(val_ds),
                            total_steps=total, torch=torch.__version__, st=sentence_transformers.__version__,
                            transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0) if cuda else 'cpu'),
                train=[], val=[], pushes=[])
    uploads = []

    def push(folder, msg, branch):
        branch = BRANCH_PREFIX + branch

        def run():
            for attempt in range(1, 6):
                try:
                    t = time.time()
                    ci = api.upload_folder(repo_id=OUT_REPO, repo_type='model', folder_path=folder, commit_message=msg,
                                           revision=PUSH_REV)
                    try:
                        api.delete_branch(OUT_REPO, branch=branch, repo_type='model')
                    except Exception:
                        pass
                    api.create_branch(OUT_REPO, branch=branch, revision=ci.oid, repo_type='model')
                    hist['pushes'].append(dict(branch=branch, commit=ci.oid, msg=msg, seconds=round(time.time() - t, 1)))
                    log(f'PUSHED {folder} -> {OUT_REPO} ({PUSH_REV} + branch {branch}) commit {ci.oid[:10]} in {time.time() - t:.0f}s: {msg}')
                    return
                except Exception as ex:  # noqa: BLE001
                    log(f'push attempt {attempt} failed: {ex!r}')
                    time.sleep(20 * attempt)
            log('PUSH FAILED 5 times:', msg)
        th = threading.Thread(target=run, daemon=False)
        th.start()
        uploads.append(th)

    class CB(TrainerCallback):
        def __init__(self):
            self.t_start = None; self.s_start = 0; self.half_pending = False; self.half_done = False; self.done_marks = set()

        def on_train_begin(self, args, state, control, **kw):
            self.t_start = time.time()
            log(f'train begin: max_steps {state.max_steps}')

        def on_step_end(self, args, state, control, **kw):
            s = state.global_step
            if s in marks and s not in self.done_marks:
                control.should_evaluate = True
            if s == half and not self.half_done:
                self.half_pending = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs or 'loss' not in logs:
                return
            s = state.global_step
            el = time.time() - self.t_start
            rate = s / max(el, 1e-9)
            rec = dict(step=s, loss=round(float(logs['loss']), 5), lr=float(logs.get('learning_rate', 0)),
                       grad_norm=float(logs.get('grad_norm', 0) or 0), elapsed_s=round(el, 1))
            hist['train'].append(rec)
            mem = f', peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if cuda else ''
            log(f'step {s}/{state.max_steps} ({100 * s / state.max_steps:.1f}%) loss {rec["loss"]:.4f} lr {rec["lr"]:.2e} '
                f'gnorm {rec["grad_norm"]:.2f} | {rate:.2f} it/s{mem} | ETA train {eta_str((state.max_steps - s) / max(rate, 1e-9))}')

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            s = state.global_step
            vl = (metrics or {}).get('eval_loss')
            pct = 0 if s == 0 else marks.get(s, round(100 * s / max(state.max_steps, 1), 1))
            self.done_marks.add(s)
            hist['val'].append(dict(step=s, pct=pct, eval_loss=vl, runtime_s=(metrics or {}).get('eval_runtime')))
            log(f'VAL LOSS @ {pct}% (step {s}): {vl:.5f}  ({(metrics or {}).get("eval_runtime")}s)')
            if self.half_pending and not self.half_done:
                self.half_done = True; self.half_pending = False
                d = f'{WORK}/ckpt_half'
                t = time.time(); model.save(d)
                json.dump(hist, open(f'{d}/train_log.json', 'w'), indent=1)
                log(f'halfway checkpoint saved to {d} in {time.time() - t:.0f}s')
                if PUSH:
                    push(d, f'halfway checkpoint: step {s}/{state.max_steps}, val loss {vl:.5f}', 'halfway')

    args = SentenceTransformerTrainingArguments(
        output_dir=f'{WORK}/trainer', num_train_epochs=EPOCHS, max_steps=MAX_STEPS,
        per_device_train_batch_size=BS, per_device_eval_batch_size=BS, learning_rate=LR, warmup_ratio=WARMUP,
        lr_scheduler_type='linear', bf16=cuda, optim='adamw_torch_fused' if cuda else 'adamw_torch',
        batch_sampler=BatchSamplers.NO_DUPLICATES, eval_strategy='no', logging_steps=int(os.environ.get('LOG_STEPS', 200)),
        logging_first_step=True, save_strategy='no', report_to='none', seed=42, data_seed=42,
        dataloader_num_workers=int(os.environ.get('WORKERS', 4)), dataloader_drop_last=True, disable_tqdm=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, loss=loss,
                                         callbacks=[CB()])
    t = time.time()
    m0 = trainer.evaluate()  # recorded by CB.on_evaluate as the 0% (zero-shot) point
    log(f'VAL LOSS @ 0% is the zero-shot model: {m0.get("eval_loss"):.5f} ({time.time() - t:.0f}s)')
    t = time.time()
    out = trainer.train()
    log(f'train done in {time.time() - t:.0f}s: {out}')
    if not any(v['pct'] == 100 for v in hist['val']):
        m = trainer.evaluate()
        hist['val'].append(dict(step=trainer.state.global_step, pct=100, eval_loss=m.get('eval_loss'),
                                runtime_s=m.get('eval_runtime')))
        log(f'VAL LOSS @ 100% (step {trainer.state.global_step}): {m.get("eval_loss"):.5f}')
    hist['train_seconds'] = round(time.time() - t, 1)
    hist['peak_mem_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
    d = f'{WORK}/final'
    model.save(d)
    json.dump(hist, open(f'{d}/train_log.json', 'w'), indent=1)
    log('final model saved:', sorted(os.listdir(d)))
    for th in uploads:  # halfway push must land before the final one
        th.join()
    if PUSH:
        push(d, f'final: {trainer.state.global_step} steps, val loss {hist["val"][-1]["eval_loss"]:.5f}', 'final')
        for th in uploads:
            th.join()
        json.dump(hist, open(f'{WORK}/train_log.json', 'w'), indent=1)
    if PUSH and PUSH_REV == 'main':
        api.upload_file(path_or_fileobj=f'{WORK}/train_log.json', path_in_repo='ft/train_log.json', repo_id=REPO_DATA,
                        repo_type='dataset', commit_message='e5 fine-tune train log')
    log('VAL SUMMARY', [(v['pct'], round(v['eval_loss'], 5)) for v in hist['val']])
    log('TRAIN_DONE')


if __name__ == '__main__':
    main()
