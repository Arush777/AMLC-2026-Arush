#!/bin/bash
# upload a status file to Arushhh/amlc-work ft/STATUS.md (overwrite). usage: status_put.sh <file>
set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a
HF_HUB_DISABLE_PROGRESS_BARS=1 hf upload Arushhh/amlc-work "$1" ft/STATUS.md --repo-type dataset --commit-message "ft chain status $(TZ=Asia/Kolkata date +%H:%M) IST" 2>&1 | tail -1
