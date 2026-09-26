"""exp26/f2 (laptop): wait until the FR-CE model repo Arushhh/xw-f2-frce-TAG has its weights, then launch the 4 scoring jobs
(A(ii) US/IN training universe in 2 jobs, A(i) France test in 2 jobs -> Arushhh/xw-f2 scores/TAG/) and the France LightGBM job
(cpu-performance; it waits itself for scores/TAG/usin_train_part0..3). Tokens from env, never printed.
Usage: python f2_chain.py TAG [--no-lgb]"""
import os, sys, time, subprocess
from huggingface_hub import HfApi
tag = sys.argv[1]; repo = f'Arushhh/xw-f2-frce-{tag}'; api = HfApi(token=os.environ['HF_TOKEN'])
L = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'f2_launch.py')
for i in range(240):
    try:
        fs = api.list_repo_files(repo)
        if any(f.endswith('.safetensors') or f.endswith('.bin') for f in fs) and 'tokenizer_config.json' in fs:
            break
    except Exception:
        pass
    time.sleep(15)
else:
    raise SystemExit(f'timeout waiting for {repo}')
print(time.strftime('%H:%M:%S'), 'model ready', repo, flush=True); time.sleep(20)
B = 'Arushhh/xw-f2:score/'
groups = [[f'{B}usin_train_part0.parquet', f'{B}usin_train_part1.parquet'], [f'{B}usin_train_part2.parquet', f'{B}usin_train_part3.parquet'],
          [f'{B}fr_test_part0.parquet'], [f'{B}fr_test_part1.parquet']]
for g in groups:
    subprocess.run([sys.executable, L, 'score', '45m', f'CE_REPO={repo}', f'SCORE={",".join(g)}', f'SCORE_DEST=Arushhh/xw-f2:scores/{tag}'], check=True)
if '--no-lgb' not in sys.argv:
    subprocess.run([sys.executable, L, 'lgb', '3h', f'TAG={tag}', f'NAME=fr_ce_{tag}', 'WORKERS=16'], check=True)
print(time.strftime('%H:%M:%S'), 'CHAIN_LAUNCHED', tag, flush=True)
