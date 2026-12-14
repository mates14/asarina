#!/bin/bash
# fram-ll-reprocess.sh - redo the kinseries steps of the shipped FRAM LL observations on zeus
# with the current asarina (clipped framestep, all-steps light curves):
#   reproc/<obs>/frames   copies of the shipped frames + their photometry (pyrt, full ATLAS)
#   reproc/<obs>/stepNN   framestep on the frames of the original step.json, flare search
#   reproc/<obs>/report   trigreport build
# then obs/<obs> -> obs-old/<obs>, reproc/<obs> -> obs/<obs>, and the deep search (fram-ll-deep.py)
# is redone from scratch and published.
set -u
D=/storage/home/mates/fram-ll
export PYTHONPATH=$D/src-asarina
cd $D || exit 1
mkdir -p reproc obs-old
log() { echo "$(date -u '+%y-%m-%d %H:%M:%S') $*"; }

for O in obs/2*; do
  o=$(basename $O); R=reproc/$o
  log "== $o"
  mkdir -p $R/frames
  cp -a $O/series $O/state.json $R/
  # every frame any step used
  stems=$(python3 -c "
import json,glob,sys
s=set()
for p in glob.glob('$O/step[0-9][0-9]/step.json'): s.update(json.load(open(p))['frames'])
print(' '.join(sorted(s)))")
  ( cd $R/frames
    for s in $stems; do echo $s; done | xargs -P8 -I{} sh -c '
      s={}; test -s $s.ecsv && exit 0
      cp -f ../../../'$O'/frames/$s.fits . || exit 0
      pyrt-phcat -E numpy $s.fits >/dev/null 2>&1 && pyrt-cat2det $s.fits >/dev/null 2>&1 &&
        pyrt-dophot -i2 $s.det >/dev/null 2>&1 || echo "photometry failed: $s"' )
  log "$o: $(ls $R/frames/*.ecsv 2>/dev/null | wc -l)/$(echo $stems | wc -w) frames photometered"
  for SJ in $O/step[0-9][0-9]/step.json; do
    st=$(basename $(dirname $SJ)); k=$((10#${st#step}))
    out=$D/$R/$st; rm -rf $out; mkdir -p $out
    args=$(python3 -c "
import json; print(' '.join(f'$D/$R/frames/{s}.fits' for s in json.load(open('$SJ'))['frames']))")
    pts=$(python3 -c "import json; print(json.load(open('$SJ'))['bins'])")
    ( cd $out && timeout 1800 python3 -m asarina.pipeline.framestep --points $pts --label $k -j 6 -o $out $args > kinstep.log 2>&1 )
    if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$out/step.json')).get('bins_ok') else 1)" 2>/dev/null; then
      log "$o $st: framestep FAILED: $(tail -1 $out/kinstep.log)"; continue
    fi
    log "$o $st: $(grep -E 'stack \(' $out/kinstep.log | sed 's/.*INFO: //')"
    ( cd $out
      deep=$(ls *-deep*.ecsv | head -1)
      pyrt-transients --flare-rec rec.ecsv ${deep:+--deep $deep} $(ls *-[kf][0-9]*b*.ecsv) > transients.log 2>&1
      sed -n "/AFTERGLOW START/,/AFTERGLOW END/p" transients.log > afterglow.txt
      sed -n "/FLARES START/,/FLARES END/p" transients.log > flares.txt )
    log "$o $st: flares: $(grep -c FLARE $out/flares.txt) lines, afterglow: $(grep -vc AFTERGLOW $out/afterglow.txt) lines"
  done
  # the deep image is kept for the newest step only (the chart), as on fram-pc
  last=$(ls -d $R/step[0-9][0-9] | tail -1)
  for d in $R/step[0-9][0-9]; do [ $d != $last ] && rm -f $d/deep.fits; done
  ( cd $R && python3 -m asarina.pipeline.trigreport build . > trigreport.log 2>&1 ) || log "$o: trigreport FAILED"
  rm -rf obs-old/$o; mv $O obs-old/$o; mv $R obs/$o
  log "$o: done"
done

# the deep search from scratch: old results and the known-object caches (pre-PS1 fix) go
log "== deep search"
for t in trigger/ll-*; do rm -rf $t/deep $t/deepfield-known.ecsv; done
touch obs/.synced
sleep 2
python3 $D/bin/fram-ll-deep.py
log "ALL DONE"
