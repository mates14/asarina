#!/bin/bash
# fram-ll-archive-run.sh - replay the whole FRAM LL NF4 trigger archive on zeus (in screen):
#   screen -dmS fram-arch /storage/home/mates/fram-ll/bin/fram-ll-archive-run.sh [--redo]
# NF4 2x2 1024x1024 window frames of both camera bodies (6205, 40032), per-trigger masters
# from Karpov's monthly calibrations (fram-ll-replay.py --karpov).  Known detections first
# (GRB 250207A, GRB 190919A), then newest first.  Always into fram-ll/arch: --redo empties it
# first (a full rerun); without it the run resumes (finished triggers have arch/done/<night>-<target>).
# Nothing is published (the deep search runs with FRAM_LL_PUBLISH=0).  P=4 parallel imgproc.
# Progress: arch/replay.log; result: arch/index.html (every trigger, linking its page).
unset SSH_AUTH_SOCK
D=/storage/home/mates/fram-ll
cd $D || exit 1
export PYTHONPATH=$D/src-asarina
LIST=$D/archive/nf4.list
P=${P:-4}
if [ ! -s $LIST ]; then
python3 - > $LIST <<'PYEOF'
import json, os
D = '/storage/home/mates/fram-ll'
r = json.load(open(f'{D}/archive/survey.json'))
s = {f"{D}/archive/ll/{x['year']}/{x['night']}/{x['tgt']}/NF4" for x in r
     if x['cam'] == 'NF4' and x['pid'] in ('6205', '40032') and x['binning'] == '2x2' and x['size'] == '1024x1024'}
first = [p for p in s if '/20250206/51925/' in p or '/20190919/51364/' in p]
print('\n'.join(sorted(first) + sorted(s - set(first), reverse=True)))
PYEOF
fi
mkdir -p $D/arch
nice -n 10 python3 $D/bin/fram-ll-replay.py "$@" --karpov --pid 6205,40032 -P $P -j 1 $(cat $LIST) >> $D/arch/run.out 2>&1
echo "$(date -u '+%y-%m-%d %H:%M:%S') archive run finished: $D/arch/index.html" | tee -a $D/arch/replay.log
