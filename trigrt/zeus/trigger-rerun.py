#!/usr/bin/env python3
"""trigger-rerun - the D50/SBT/FRAM-ORM trigger chain on archived raw frames, as if in real time.

  trigger-rerun.py --root ROOT --tel D50|SBT|FRAM-ORM [-P 8] [-j 8] [--only 53505,...] [--redo|--replay] LIST

ROOT (or $RERUN_ROOT): the rerun's root, ROOT/etc/<tel>.conf its asarina config (include = the
repo's sites/<site>/asarina.conf plus the rerun's output paths), ROOT/triggers.dat and
ROOT/trigger-hosts the trigger cache.

LIST: a trigger cache file (pyrt grbinfo format: TEL target t0 ra dec errorbox type name...).
For each trigger, the raw frames of the target (archive ROOT/<year>/<night>/<cam>/<target>/,
nights around T0) from its first frame up to WINDOW seconds later, exposures <= MAX_EXP, at most
CAP per camera and filter, are run through imgproc (calibration, astrometry, photometry; config
ETC/<tel>.conf, no database upload, no raw update) in parallel.  The kinseries steps are then
replayed frame by frame in time order, exactly the steps the live runner would have made had it
kept up (due_frame_step on growing prefixes), with the flare and afterglow search after each,
and a final step on what is left at the end.  trigreport build writes <obs>/report/.

D50 C0 kinetic series (RA.fits = mean or sum of the sub-frames) are taken as plain frames here
(the "SBT-like" way, ACQMODE relabelled in the working copy); the true kinetic way needs the
sub-frame dumps, which exist only on the D50 machine.

Nothing is published or sent.  Trigger info only from the cache (PYRT_TRIGGERS, hosts 'none').
Layout: OUT/<tel>/{phdb,png,kin/obs/<obs>,tmp,done,rerun.log}
"""
import argparse, datetime, fcntl, glob, json, os, shutil, subprocess, sys, time, types, bz2, gzip
from concurrent.futures import ThreadPoolExecutor

def _root():
    for i, a in enumerate(sys.argv):
        if a == '--root' and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith('--root='):
            return a.split('=', 1)[1]
    return os.environ.get('RERUN_ROOT')


ROOT = _root()
if not ROOT or not os.path.isdir(ROOT):
    sys.exit(f'trigger-rerun: --root ROOT (or RERUN_ROOT) must name the rerun root, got {ROOT!r}')
ROOT = os.path.abspath(ROOT)
os.environ['PYRT_TRIGGERS'] = os.path.join(ROOT, 'triggers.dat')
os.environ['PYRT_TRIGGER_HOSTS'] = os.path.join(ROOT, 'trigger-hosts')
os.environ.pop('SSH_AUTH_SOCK', None)
os.environ['TRIGREPORT_TELEGRAM_CONFIG'] = '/nonexistent'
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from asarina.pipeline import kinseries as K  # noqa: E402

# archive roots, ':'-separated, {Y} = the year (d: '/images/{Y}:/images/{Y}_local')
ARCHIVE = {'D50': os.environ.get('RERUN_ARCHIVE_D50', '/storage/archive-images/D50/images/{Y}'),
           'SBT': os.environ.get('RERUN_ARCHIVE_SBT', '/storage/archive-images/BART/images/{Y}'),
           # FRAM-ORM: proc/orm/images is g's layout (<Y>/<night>/<target>/C0), images-by-cam a link tree in this one
           'FRAM-ORM': os.environ.get('RERUN_ARCHIVE_ORM', '/storage/home/mates/proc/orm/images-by-cam/{Y}')}
CAMS = {'D50': ('C0',), 'SBT': ('C1', 'C2'), 'FRAM-ORM': ('C0',)}
WINDOW = 4 * 3600      # [s] after the first frame (the live runner looks at observations up to 4 h)
MAX_EXP = 300.0        # [s] longest frame (FRAM's kinseries_max_exptime)
CAP = K.MAX_FRAME_STEP * K.POINTS + K.POINTS   # frames per camera and filter (the steps never use more)

OUT = LOGF = None


def log(msg):
    line = time.strftime('%y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOGF, 'a') as f:
        f.write(line + '\n')


def read_list(path):
    out = []
    for line in open(path):
        w = line.split()
        if not w or w[0].startswith('#'):
            continue
        out.append(dict(tel=w[0], target=int(w[1]), t0=w[2], name=' '.join(w[7:])))
    return out


def raw_open(p):
    if p.endswith('.bz2'):
        return fits.open(bz2.open(p))
    if p.endswith('.gz'):
        return fits.open(gzip.open(p))
    return fits.open(p)


def header(p):
    with raw_open(p) as F:
        h = F[0].header
        if not h.get('NAXIS') and len(F) > 1:
            h = F[1].header
        return h.copy()


def frames_of(trig, tel):
    t0 = datetime.datetime.fromisoformat(trig['t0'])
    night = (t0 - datetime.timedelta(hours=12)).date()
    files = []
    for dn in (-1, 0, 1):
        d = night + datetime.timedelta(days=dn)
        for cam in CAMS[tel]:
            for root in ARCHIVE[tel].split(':'):
                files += glob.glob(os.path.join(root.replace('{Y}', d.strftime('%Y')), d.strftime('%Y%m%d'), cam,
                                                f"{trig['target']:05d}", '*.fits*'))
    seen = set()
    files = [p for p in files if not (os.path.basename(p) in seen or seen.add(os.path.basename(p)))]
    rows = []
    for p in files:
        try:
            h = header(p)
        except Exception:
            continue
        if str(h.get('IMAGETYP', 'object')).strip().lower() not in ('object', 'light', ''):
            continue
        e = float(h.get('EXPTIME', 0) or 0)
        if not 0 < e <= MAX_EXP:
            continue
        ct = float(h.get('CTIME', 0)) + float(h.get('USEC', 0)) / 1e6
        rows.append((ct, p, str(h.get('CCD_NAME', '')), str(h.get('FILTER', '')).strip()))
    if not rows:
        return []
    rows.sort()
    first = rows[0][0]
    rows = [r for r in rows if r[0] <= first + WINDOW]
    n, keep = {}, []
    for r in rows:
        k = (r[2], r[3])
        n[k] = n.get(k, 0) + 1
        if n[k] <= CAP:
            keep.append(r)
    return keep


def imgproc(src, tmp, conf, kinetic_as_frame):
    dst = os.path.join(tmp, os.path.basename(src).replace('.bz2', '').replace('.gz', ''))
    with raw_open(src) as F:
        hdu = F[1] if (not F[0].header.get('NAXIS') and len(F) > 1) else F[0]
        h = hdu.header.copy()
        if kinetic_as_frame and str(h.get('ACQMODE', '')).strip().lower() in ('3', 'kinetic series', 'kinetics'):
            h['ACQMODE'] = ('Single Scan', 'rerun: kinetic series taken as one frame')
            h['RERUNKIN'] = (True, 'was a kinetic series')
        fits.PrimaryHDU(hdu.data, h).writeto(dst, overwrite=True)
    r = subprocess.run(['timeout', '1200', sys.executable, '-m', 'asarina.pipeline.imgproc',
                        '--config', conf, '--no-raw-update', '--kinseries-queue', '-f', dst],
                       cwd=tmp, capture_output=True, text=True)
    with open(dst + '.log', 'w') as f:
        f.write(r.stdout + r.stderr)
    return r.returncode


def wait_flares(obs, steps, limit=1200):
    t = time.time()
    while time.time() - t < limit:
        if all(os.path.exists(os.path.join(obs, f'step{k:02d}', 'flares.txt')) for k in steps):
            return True
        time.sleep(5)
    return False


def replay_obs(obs, args):
    series = sorted((K._load(p, None) for p in glob.glob(os.path.join(obs, 'series', '*.json'))),
                    key=lambda j: j['ctime'] if j else 0)
    series = [j for j in series if j]
    spath = os.path.join(obs, 'state.json')
    state = {'done': [], 'failed': []}
    for d in glob.glob(os.path.join(obs, 'step[0-9][0-9]')):
        shutil.rmtree(d)
    rargs = types.SimpleNamespace(jobs=args.jobs, timeout=7200, kinstep_args='')
    t_obs = time.time()
    # as a runner that keeps up: every step as soon as its frames are in (no frame is late);
    # a step that timed out is not followed by larger ones
    timed_out = False
    for n in range(1, len(series) + 1):
        due = K.due_frame_step(series[:n], state)
        if due is None:
            continue
        k, first, nframes, points = due
        t = time.time()
        ok = K.run_step(obs, series[:n], k, rargs, nframes=nframes, points=points, first=first)
        dt = time.time() - t
        state.setdefault('done' if ok else 'failed', []).append(k)
        state['first'], state['last_n'] = first, nframes
        state.setdefault('step_frames', {})[str(k)] = nframes
        state.setdefault('step_seconds', {})[str(k)] = round(dt, 1)
        K._save(spath, state)
        log(f"{os.path.basename(obs)}: step {k} on {nframes - first} frames: {'ok' if ok else 'FAILED'} ({dt:.0f} s)")
        if not ok and dt >= rargs.timeout - 10:
            timed_out = True
            log(f"{os.path.basename(obs)}: step {k} timed out, no larger steps")
            break
    first, last_n = state.get('first', 0), state.get('last_n', 0)
    exps = [j.get('exptime', 0.0) for j in series]
    starts = [s for s in (K.frame_starts(exps, state) if hasattr(K, 'frame_starts') else [first])
              if len(series) - s <= K.MAX_FRAME_STEP * K.POINTS]
    if state['done'] and not timed_out and last_n < len(series) and starts:
        from asarina.pipeline.framestep import exposure_bins
        for p, first in ((p, s) for p in range(K.POINTS, 3, -1) for s in starts):
            if exposure_bins(exps[first:len(series)], p) is not None:
                k = max(state['done'] + state['failed']) + 1
                ok = K.run_step(obs, series, k, rargs, nframes=len(series), points=p, first=first)
                state.setdefault('done' if ok else 'failed', []).append(k)
                state['first'], state['last_n'] = first, len(series)
                state.setdefault('step_frames', {})[str(k)] = len(series)
                K._save(spath, state)
                log(f"{os.path.basename(obs)}: final step {k} on {len(series) - first} frames in {p} bins: "
                    f"{'ok' if ok else 'FAILED'}")
                break
    if state['done'] and not wait_flares(obs, state['done']):
        log(f"{os.path.basename(obs)}: searches incomplete after 20 min")
    state['reported'] = list(state['done'])
    state['replay_seconds'] = round(time.time() - t_obs)
    K._save(spath, state)
    if state['done']:
        newest = max(state['done'])
        for f in glob.glob(os.path.join(obs, 'step[0-9][0-9]', 'deep.fits')) + glob.glob(os.path.join(obs, 'step[0-9][0-9]', 'part[0-9]*.fits')):
            if int(os.path.basename(os.path.dirname(f))[4:]) != newest:
                os.remove(f)
        with open(os.path.join(obs, 'trigreport.log'), 'w') as lf:
            subprocess.run([sys.executable, '-m', 'asarina.pipeline.trigreport', 'build', obs],
                           stdout=lf, stderr=subprocess.STDOUT)
    return state


def main():
    global OUT, LOGF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('list')
    ap.add_argument('--root', help='the rerun root (or $RERUN_ROOT), read before the imports')
    ap.add_argument('--tel', required=True, choices=('D50', 'SBT', 'FRAM-ORM'))
    ap.add_argument('--only', default='', help='comma separated targets')
    ap.add_argument('--redo', action='store_true', help='also targets done before')
    ap.add_argument('--replay', action='store_true',
                    help="only the steps and reports again, on the target's observations as they are "
                         "(no imgproc: after a fix of the steps)")
    ap.add_argument('-P', type=int, default=8, help='parallel imgproc (default 8)')
    ap.add_argument('-j', '--jobs', type=int, default=8, help='framestep bins in parallel')
    args = ap.parse_args()
    OUT = os.path.join(ROOT, args.tel.lower())
    KIN = os.path.join(OUT, 'kin')
    LOGF = os.path.join(OUT, 'rerun.log')
    conf = os.path.join(ROOT, 'etc', f'{args.tel.lower()}.conf')
    os.environ['ASARINA_CONFIG'] = conf   # the steps' filter terms from this config, as imgproc's
    for d in ('kin/obs', 'tmp', 'done', 'phdb', 'png'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    lockf = open(os.path.join(KIN, 'lock'), 'w')
    fcntl.flock(lockf, fcntl.LOCK_EX)        # the runners imgproc starts exit at once
    only = {int(x) for x in args.only.split(',') if x}
    for trig in read_list(args.list):
        if trig['tel'] != args.tel or (only and trig['target'] not in only):
            continue
        name = f"{args.tel.lower()}-{trig['target']}"
        done = os.path.join(OUT, 'done', name)
        if os.path.exists(done) and not (args.redo or args.replay):
            log(f"{name}: done before, skipped")
            continue
        t = time.time()
        if args.replay:
            obss = sorted(o for o in glob.glob(os.path.join(KIN, 'obs', '*'))
                          if (js := glob.glob(os.path.join(o, 'series', '*.json')))
                          and K._load(js[0], {}).get('target') == trig['target'])
            old = K._load(done, {}) if os.path.exists(done) else {}
            res = dict(old.get('obs') or {})
            log(f"{name}: replay of {len(obss)} observations {[os.path.basename(o) for o in obss]}")
            for obs in obss:
                st = replay_obs(obs, args)
                res[os.path.basename(obs)] = dict({k: st.get(k) for k in ('done', 'failed', 'step_frames', 'replay_seconds')},
                                              frames=len(glob.glob(os.path.join(obs, 'series', '*.json'))))
                log(f"{name} {os.path.basename(obs)}: steps {st['done']} failed {st['failed']}")
            old.update(obs=res, replayed=time.strftime('%Y-%m-%dT%H:%M:%S'))
            with open(done, 'w') as f:
                json.dump(old, f, indent=1)
            log(f"{name}: replayed in {time.time() - t:.0f} s")
            continue
        rows = frames_of(trig, args.tel)
        if not rows:
            log(f"{name}: no frames in the archive")
            with open(done, 'w') as f:
                json.dump({'frames': 0, 'obs': []}, f)
            continue
        tmp = os.path.join(OUT, 'tmp', name)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for o in glob.glob(os.path.join(KIN, 'obs', '*')):   # a redo: the target's old observations
            js = glob.glob(os.path.join(o, 'series', '*.json'))
            if js and K._load(js[0], {}).get('target') == trig['target']:
                shutil.rmtree(o)
        before = set(glob.glob(os.path.join(KIN, 'obs', '*')))
        with ThreadPoolExecutor(args.P) as ex:
            rcs = list(ex.map(lambda r: imgproc(r[1], tmp, conf, args.tel == 'D50'), rows))
        K.ingest(KIN)
        obss = sorted(set(glob.glob(os.path.join(KIN, 'obs', '*'))) - before)
        nq = sum(len(glob.glob(os.path.join(o, 'series', '*.json'))) for o in obss)
        log(f"{name} ({trig['name']}): {len(rows)} frames, imgproc ok {rcs.count(0)}, queued {nq}, "
            f"{time.time() - t:.0f} s; observations {[os.path.basename(o) for o in obss]}")
        res = {}
        for obs in obss:
            st = replay_obs(obs, args)
            res[os.path.basename(obs)] = dict({k: st.get(k) for k in ('done', 'failed', 'step_frames', 'replay_seconds')},
                                              frames=len(glob.glob(os.path.join(obs, 'series', '*.json'))))
            log(f"{name} {os.path.basename(obs)}: steps {st['done']} failed {st['failed']}")
        with open(done, 'w') as f:
            json.dump({'frames': len(rows), 'imgproc_ok': rcs.count(0), 'obs': res,
                       'seconds': round(time.time() - t)}, f, indent=1)
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"{name}: done in {time.time() - t:.0f} s")


if __name__ == '__main__':
    main()
