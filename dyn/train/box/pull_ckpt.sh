#!/bin/bash
# Pull every run dir (ckpt.pt, curve.csv, policy.pt, manifest, eval) from the trainer boxes to the devbox every 5 min,
# so a spot reclaim loses <= 10 min. Bounded: exits after $1 seconds (default 5 h). Non-interactive ssh only.
END=$(( $(date +%s) + ${1:-18000} ))
# DYN_BOX_ENV: optional file that sets IP (the first trainer box) and SSHO (its ssh options); HOSTS: ssh aliases
if [ -n "${DYN_BOX_ENV:-}" ]; then source "$DYN_BOX_ENV"; fi
R=${DYN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
D=${DYN_CKPT:-$R/ckpt}
SSHCFG=${JH_SSH_CONFIG:-$HOME/.ssh/config}
mkdir -p $D/actuator-1 $D/jh-l13-dyn-1
while [ "$(date +%s)" -lt "$END" ]; do
  [ -n "${IP:-}" ] && timeout 240 rsync -az -e "ssh ${SSHO:-}" ubuntu@$IP:dyn-train/dyn/train/runs/ $D/actuator-1/ 2>&1 | tail -1
  for h in ${HOSTS:-jh-l13-dyn-1}; do mkdir -p $D/$h; timeout 240 rsync -az -e "ssh -F $SSHCFG" $h:dyn-train/dyn/train/runs/ $D/$h/ 2>&1 | tail -1; done
  echo "$(date -u +%FT%TZ) pulled"
  sleep 300
done
