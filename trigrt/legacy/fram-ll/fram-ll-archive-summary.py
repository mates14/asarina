#!/usr/bin/env python3
"""fram-ll-archive-summary - one line per observation of the archive replay (fram-ll/arch):
trigger, T0 offset of the first frame, steps, deepest limit, trigreport status and best
candidate (class, mags, distance from the trigger position in error-box radii), and the deep
search verdict of the newest step.  Observations with a candidate inside 2 error-box radii first.
"""
import glob, json, os, sys

ARCH = os.environ.get('FRAM_LL_ARCH', '/storage/home/mates/fram-ll/arch')


def f(x, fmt='%.2f'):
    return fmt % x if isinstance(x, (int, float)) else '-'


rows = []
for rj in sorted(glob.glob(os.path.join(ARCH, 'kin', 'obs', '*', 'report', 'report.json'))):
    obs = rj.split('/')[-3]
    try:
        r = json.load(open(rj))
    except (OSError, ValueError):
        continue
    tr = r.get('trigger') or {}
    steps = r.get('steps') or []
    lim = max((s.get('deep_limit') or 0 for s in steps), default=None)
    t_first = steps[0].get('t_first') if steps else None
    b = r.get('best') or {}
    deep = sorted(glob.glob(os.path.join(ARCH, 'trigger', f"ll-{r.get('target')}", 'deep', obs, 'step*', 'done.json')))
    verdict = json.load(open(deep[-1])).get('verdict', '').replace('VERDICT: ', '') if deep else '-'
    near = isinstance(b.get('dist_box'), (int, float)) and b['dist_box'] <= 2
    rows.append((not near, r.get('status') != 'likely', obs,
                 f"{obs:22s} {str(r.get('target')):6s} {str(r.get('object'))[:34]:34s} "
                 f"T0+{f(t_first, '%.0f'):>6s}s steps {len(steps):2d} lim {f(lim):>5s} "
                 f"{str(r.get('status')):9s} {str(b.get('cls', '-')):8s} {f(b.get('mag_mean')):>5s}->{f(b.get('mag_last')):>5s} "
                 f"d={f(b.get('dist_arcmin'), '%.1f')}' ({f(b.get('dist_box'), '%.1f')} box) | deep: {verdict[:70]}"))
print(f"FRAM LL NF4 archive replay: {len(rows)} observations "
      f"({sum(1 for x in rows if not x[0])} with a candidate within 2 error-box radii)")
print("observation            target object                             first frame    steps  limit status    class    mean->last   distance          deep search")
for *_, line in sorted(rows):
    print(line)
