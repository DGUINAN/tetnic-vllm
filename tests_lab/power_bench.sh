#!/bin/bash
# 11-09 (Daniel OK, "it will probably reboot, but go ahead"): v2 / v3 / 79T at 150 W lock, 250 W lock, 250 W free.
# GPU0 only (prod on GPU1 untouched). Always restores GPU0 to 150 W + 1230 MHz lock (also v100-powercap at boot).
set -u
O=~/logs/attn3/power; mkdir -p $O
restore() { sudo -n nvidia-smi -i 0 -pl 150 >/dev/null; sudo -n nvidia-smi -i 0 -lgc 1230,1230 >/dev/null;
            echo "restored: $(nvidia-smi -i 0 --query-gpu=power.limit,clocks.max.sm,clocks.applications.graphics --format=csv,noheader)"; echo POWER_BENCH_DONE; }
trap restore EXIT
for cfg in "150 lock" "250 lock" "250 free"; do
  set -- $cfg
  sudo -n nvidia-smi -i 0 -pl "$1" >/dev/null
  if [[ $2 == lock ]]; then sudo -n nvidia-smi -i 0 -lgc 1230,1230 >/dev/null; else sudo -n nvidia-smi -i 0 -rgc >/dev/null; fi
  echo "=== $1 W, clocks $2 ($(date +%T))"; sync
  nvidia-smi -i 0 --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 500 > $O/pw_$1_$2.csv &
  sp=$!
  CUDA_VISIBLE_DEVICES=0 timeout 1200 ~/venvs/tetnic-prod/bin/python ~/lab/attn3/power_bench.py 2>&1 | grep -E "KV|Error"
  kill $sp 2>/dev/null
  awk -F', ' '$2+0>40{n++; c+=$1; p+=$2; if($2+0>pm)pm=$2+0; if($3+0>tm)tm=$3+0} END{if(n) printf "  under load: mean SM %.0f MHz, mean %.0f W, max %.0f W, max %d C\n", c/n, p/n, pm, tm}' $O/pw_$1_$2.csv
done
