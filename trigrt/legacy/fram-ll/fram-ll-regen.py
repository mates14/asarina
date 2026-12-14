#!/usr/bin/env python3
"""fram-ll-regen - redo the quick reports (trigreport) of the finished archive triggers
(arch/done/<night>-<target>) and then the trigger pages with the cutouts (fram-ll-deep --pages)."""
import glob, json, os, subprocess, sys
D = '/storage/home/mates/fram-ll'
A = f'{D}/arch'
done = {os.path.basename(p).split('-')[1] for p in glob.glob(f'{A}/done/*-*')}
from asarina.pipeline import trigreport
for obs in sorted(glob.glob(f'{A}/kin/obs/2*')):
    tg = None
    for p in glob.glob(os.path.join(obs, 'series', '*.json')):
        try:
            tg = str(json.load(open(p)).get('target'))
            break
        except (OSError, ValueError):
            pass
    if tg not in done:
        continue
    steps = sorted(glob.glob(os.path.join(obs, 'step[0-9][0-9]')))
    if not steps:
        continue
    if '--transients' in sys.argv:
        # the last step's afterglow/flare search again (pyrt-transients changed), as kinseries runs it
        st = steps[-1]
        deep = sorted(glob.glob(os.path.join(st, '*-deep*.ecsv')))
        bins = sorted(os.path.basename(b) for b in glob.glob(os.path.join(st, '*-[kf][0-9]*b*.ecsv')))
        if bins:
            sh = ('python3 -m pyrt.cli.transients --flare-rec rec.ecsv ' + ('--deep %s ' % os.path.basename(deep[0]) if deep else '')
                  + '"$@" > transients.log 2>&1; sed -n "/AFTERGLOW START/,/AFTERGLOW END/p" transients.log > afterglow.txt; '
                  'sed -n "/FLARES START/,/FLARES END/p" transients.log > flares.txt')
            subprocess.run(['sh', '-c', sh, 'x'] + bins, cwd=st)
    try:
        out = trigreport.build(obs)
        r = json.load(open(os.path.join(out, 'report.json')))
        print(os.path.basename(obs), tg, r['status'], flush=True)
    except Exception as e:
        print(os.path.basename(obs), tg, 'FAILED', e, flush=True)
subprocess.run([sys.executable, f'{D}/bin/fram-ll-deep.py', '--pages'])
print('regen done', flush=True)
