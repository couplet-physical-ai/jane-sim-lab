#!/bin/bash
# setup_box.sh <host> <job>  (jh-l13-dyn-train): bring a fresh 1 x L40S box (g6e.xlarge / g6e.8xlarge, NVIDIA CUDA 12
# AMI, ubuntu) into the dynamics trainer and start one job on it. Non-interactive, every step bounded.
#   host: an alias in $JH_SSH_CONFIG (default ~/.ssh/config), e.g. jh-l13-dyn-N
#   job:  r1-es-s<seed> | r2-es-s<seed> | tracker-v2 | bench
# Spot safety: runs checkpoint every 5 min; add the host to pull_ckpt.sh's list (or run it with HOSTS="...").
set -uo pipefail
H=$1; JOB=$2
SSHCFG=${JH_SSH_CONFIG:-$HOME/.ssh/config}
S="ssh -F $SSHCFG"
R=${DYN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
timeout 30 $S "$H" 'mkdir -p ~/dyn-train/dyn ~/dyn-train/logs ~/.jane-hegemon/jobs' || exit 1
timeout 60 scp -F "$SSHCFG" "$R/train/box/install_gpu.sh" "$H":dyn-train/install.sh || exit 1
timeout 120 rsync -az --exclude runs --exclude __pycache__ -e "$S" "$R/train" "$R/perception" "$H":dyn-train/dyn/ || exit 1
timeout 2500 $S "$H" 'test -x ~/dyn-train/venv/bin/python || (cd ~/dyn-train && timeout 2400 bash install.sh > install.log 2>&1); tail -1 ~/dyn-train/install.log'
timeout 30 $S "$H" 'setsid nohup timeout 14400 sleep 14400 >/dev/null 2>&1 < /dev/null & echo $! > ~/.jane-hegemon/jobs/jh-l13-dyn-train.pid'
case "$JOB" in
  r1-es-s*|r2-es-s*)
    fam=$([ "${JOB:0:2}" = r1 ] && echo r1-trap || echo r2-catch); seed=${JOB##*-s}
    CMD="../../venv/bin/python train_ppo.py --family $fam --algo es --device cpu --backend jax --minutes 60 --n 2048 \
--threads 3 --hidden 128,128 --seed $seed --bc_steps 409600 --dagger_rounds 4 --es_P 64 --es_R 16 --es_sigma 0.005 \
--es_lr 0.001 --eval_attempts 5120 --eval_n 1024 --name $fam-dagger-es-$H-s$seed" ;;
  tracker-v2) CMD="cd ../perception && ../../venv/bin/python train_tracker.py --minutes 40 --threads 3 --n_train 60000 --n_test 4000 --H 240 --W 320 --bs 64 --device cuda --name v2-$H" ;;
  bench) CMD="../../venv/bin/python tools/bench_jaxenv.py --family r2-catch --ns 8192,16384,32768 --eval_n 256 --m 2 --cpu_threads 3" ;;
  *) echo "unknown job $JOB"; exit 2 ;;
esac
timeout 30 $S "$H" "cd ~/dyn-train/dyn/train && setsid nohup timeout 5400 bash -c '$CMD' > ~/dyn-train/logs/$JOB.log 2>&1 < /dev/null & echo \$! > ~/.jane-hegemon/jobs/$JOB.pid; echo started $JOB on $H"
