#!/bin/bash
# Unattended SmolLM2 run on one Runpod H100. Uploads results to the Hugging Face dataset
# every 30 minutes and at the end, then stops this pod so billing ends.
# Needs HF_TOKEN in /root/s2/.hf_token. RUNPOD_POD_ID and the pod API key are set by Runpod.
cd /root/s2
export HF_TOKEN=$(cat .hf_token)
upload() {
  cp smollm.log smollm/run.log 2>/dev/null
  (cd smollm && sha256sum raw/*.json > sha256.txt 2>/dev/null)
  python - <<'PY'
from huggingface_hub import upload_folder
upload_folder(repo_id='Perfect7613/domain-curvature', repo_type='dataset', folder_path='smollm',
              path_in_repo='smollm', commit_message='SmolLM2 continued pretraining runs')
print('UPLOADED')
PY
}
pkill -f "python -u smollm.py"; sleep 3
rm -f smollm/raw/*_1.json smollm/raw/*_2.json smollm/raw/base.json
( while sleep 1800; do upload >> runner.log 2>&1; done ) &
SAVER=$!
timeout 6h python -u smollm.py --lr 5e-5 --steps 3000 > smollm.log 2>&1
echo "smollm exit $?" >> runner.log
kill $SAVER
for i in 1 2 3; do upload >> runner.log 2>&1 && break; sleep 60; done
rm -f .hf_token
runpodctl stop pod "$RUNPOD_POD_ID" >> runner.log 2>&1
