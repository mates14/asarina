#!/bin/bash
# orm-calib-rebuild.sh [YEAR] - FRAM-ORM C0 (chip mi2596) calibration for YEAR (default: this year)
# from the raw frames on g, on zeus:
#   1. sync the year's darks and skyflats (C0 only) from g:/mnt/data0/cta-n/YEAR/<night>/ into
#      ~/fram-orm/images/YEAR/<night>/ (read-only on g; incremental)
#   2. master darks and flats: asarina-make-calib -> ~/calib-new/orm-<date>/mi2596/YEAR/
#   3. the dark model of the masters: dark-020-model-1x1-1062x1026.fits
#   4. the RTS (two-faced hot pixel) catalogue of the year's raw darks at -20 C, 1x1:
#      rtspix-020-1x1-1062x1026.fits (used by the calibration +-30 d around its dates)
# Nothing is installed: compare the build with ~/calib/mi2596/YEAR, then
#   orm-calib-rebuild.sh --install YEAR   (the old set kept as ~/calib/mi2596/YEAR.bak-<date>)
# Log: ~/fram-orm/calib-rebuild.log
set -o pipefail
IMG=$HOME/fram-orm/images; CAL=$HOME/calib; CHIP=mi2596
NEW=$HOME/calib-new/orm-$(date +%Y%m%d)        # this run's build; --install takes the newest
LOG=$HOME/fram-orm/calib-rebuild.log
log() { echo "$(date '+%y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
if [ "$1" = --install ]; then
  Y=${2:-$(date +%Y)}; s=$(ls -d $HOME/calib-new/orm-*/$CHIP/$Y 2>/dev/null | sort | tail -1); d=$CAL/$CHIP/$Y
  [ -f "$s/dark-020-model-1x1-1062x1026.fits" ] && [ -f "$s/rtspix-020-1x1-1062x1026.fits" ] || { log "install $Y: $s incomplete"; exit 1; }
  [ -d "$d" ] && cp -a "$d" "$d.bak-$(date +%Y%m%d)"
  mkdir -p "$d" && rsync -a "$s/" "$d/" && log "installed $s -> $d (old: $d.bak-$(date +%Y%m%d))"
  exit
fi
Y=${1:-$(date +%Y)}
exec 9> "$HOME/.cache/orm-calib-rebuild.lock"; flock -n 9 || { echo "running already"; exit 1; }
log "== $Y: sync from g"
rsync -a --include='/[0-9]*/' --include='/[0-9]*/darks/' --include='/[0-9]*/darks/C0/***' \
      --include='/[0-9]*/skyflats/' --include='/[0-9]*/skyflats/C0/***' --exclude='*' \
      g:/mnt/data0/cta-n/$Y/ "$IMG/$Y/" || { log "sync failed"; exit 1; }
log "synced: $(ls -d $IMG/$Y/*/darks/C0 2>/dev/null | wc -l) nights with darks, $(ls $IMG/$Y/*/darks/C0/*.fits 2>/dev/null | wc -l) darks"
log "masters (asarina-make-calib)"
mkdir -p "$NEW"
nice asarina-make-calib --year "$Y" --archive "$IMG" --camera "$CHIP" --output "$NEW" >> "$LOG" 2>&1 || { log "make-calib failed"; exit 1; }
cd "$NEW/$CHIP/$Y" || { log "no $NEW/$CHIP/$Y"; exit 1; }
log "masters: $(ls dark-020-[0-9]*.fits 2>/dev/null | wc -l) darks, $(ls flat-*.fits 2>/dev/null | wc -l) flats"
log "dark model"
nice asarina-darkmodel dark-020-[0-9]*-1x1-1062x1026.fits -o dark-020-model-1x1-1062x1026.fits >> "$LOG" 2>&1 || { log "darkmodel failed"; exit 1; }
log "RTS catalogue"
python3 - "$IMG/$Y" > rtspix-darks.list <<'PY'
import glob, sys
from astropy.io import fits
for f in sorted(glob.glob(sys.argv[1] + '/*/darks/C0/*.fits')):
    try:
        h = fits.getheader(f)
    except Exception:
        continue
    if abs(float(h.get('CCD_SET', h.get('CCD_TEMP', 99)) or 99) + 20) < 1.5 and int(h.get('BINX', 1) or 1) == 1:
        print(f)
PY
log "RTS: $(wc -l < rtspix-darks.list) darks at -20 C 1x1"
# one call with every dark (xargs would split ~20000 names into several calls)
nice python3 -c "import sys; from asarina.calib.rtspix import main; main(['--nproc', '8', '-o', 'rtspix-020-1x1-1062x1026.fits'] + open('rtspix-darks.list').read().split())" >> "$LOG" 2>&1 || { log "rtspix failed"; exit 1; }
log "done: $NEW/$CHIP/$Y ($(ls | tr '\n' ' '))"
