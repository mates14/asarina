#!/usr/bin/env python3
"""fram-ll-replay - the FRAM LL trigger chain on archived raw frames, as if in real time.

  fram-ll-replay.py [--pid 6205,40032] [--karpov] [--size 2072x2063] [-P 8] <rawdir>...
                                     e.g. fram-ll/archive/ll/2020/20200204/51407/NF4

For each raw directory (one trigger's NF4 frames, bad/ included): the frames of the
selected camera body (PRODUCT_ID) in the 2x2 1024x1024 window are unpacked and run
through imgproc (calibration, astrometry, photometry; config ARCH/etc/asarina.conf),
in parallel.  Then the kinseries steps are replayed frame by frame in time order, exactly
the steps the live runner would have made had it kept up (due_frame_step on growing
prefixes), with the flare search after each.  Finally trigreport build and the deep search
(fram-ll-deep.py, FRAM_LL_ROOT=ARCH, not published).

--karpov: per-trigger masters from Sergey Karpov's monthly NF4 calibrations (copied from g to
D/calib/karpov): the dark of the nearest month for each exposure, plus - for 6205, whose
masters are bias-subtracted with his air-temperature model - that bias at the trigger's
median CCD_AIR (40032's window darks keep their bias); the flat of the nearest month per
filter, cut from his 2x2 2048x2048 frame at the window (6205: 513,517; 40032: 757,859,
hot-pixel matched).  Written to ARCH/calibsets/<trigger>/<chip>/<year>/ and used through
ASARINA_CALIB_ROOT.

Nothing is published or sent (no trigreport update/publish, no step hook, no Telegram).
The kinseries lock of ARCH/kin is held throughout, so the runners imgproc starts exit at once.

One directory, ARCH = ~/fram-ll/arch (FRAM_LL_ARCH only for tests): a rerun is --redo, which
empties it first, not a new arch-something beside it.  Its asarina config (ARCH/etc/asarina.conf)
is written from the live one (~/fram-ll/etc/asarina.conf) with the output paths moved into ARCH.
Layout: ARCH/{index.html,trigger/ll-<target>/index.html,kin/obs/<obs>,phdb,png,calibsets,done,
replay.log,deep.log,run.out} - index.html: every trigger in one table, each linking its one page.
"""
import argparse, datetime, fcntl, glob, json, os, shutil, subprocess, sys, time, types
from concurrent.futures import ThreadPoolExecutor

D = '/storage/home/mates/fram-ll'
ARCH = os.environ.get('FRAM_LL_ARCH', os.path.join(D, 'arch'))
KIN = os.path.join(ARCH, 'kin')
# the code: the pinned copy D/src-asarina, or FRAM_LL_SRC (e.g. ~/asarina for the mosaics, which need
# the per-tile observations and the flat by size of 2026-12)
SRC = os.environ.get('FRAM_LL_SRC', os.path.join(D, 'src-asarina'))
sys.path.insert(0, SRC)
os.environ['PYTHONPATH'] = SRC   # kinseries' framestep subprocesses
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from asarina.pipeline import kinseries as K  # noqa: E402


def log(msg):
    line = time.strftime('%y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    with open(os.path.join(ARCH, 'replay.log'), 'a') as f:
        f.write(line + '\n')


def header(p):
    with fits.open(p) as F:
        h = F[0].header
        if not h.get('NAXIS') and len(F) > 1:
            h = F[1].header
        return h.copy()


KARPOV = os.path.join(D, 'calib', 'karpov')
CHIPS = {'6205': ('mi6205', (513, 517)), '40032': ('mi40032', (757, 859))}   # window in his 2048^2


def bias_model(pid, date, tair):
    """Karpov's bias of the NF4 2x2 window (no overscan) from the air temperature (fram/calibrate.py)."""
    if pid == '6205':
        return (-1.45 * tair + 698.0) if date < '2019-10-22' else (-1.33889045 * tair + 703.72816149)
    return 0.0   # 40032: no model, his window darks keep the bias


def _kdate(f):
    return os.path.basename(f).split('_')[4]


def nearest(files, night):
    n = datetime.datetime.strptime(night, '%Y%m%d')
    return min(files, key=lambda f: abs((datetime.datetime.strptime(_kdate(f), '%Y%m%d') - n).days))


def _hot(img, n):
    """(y, x) of the n strongest single-pixel excesses over a 5x5 median."""
    from scipy.ndimage import median_filter
    d = img - median_filter(img, 5)
    idx = np.argpartition(d.ravel(), -n)[-n:]
    return np.column_stack(np.unravel_index(idx, d.shape))


def raw_hot(frames, hdrs, n=150):
    """Hot pixels of the trigger's own frames: median of up to 9 of the longest exposure."""
    emax = max(float(h.get('EXPTIME', 0)) for h in hdrs)
    sel = [f for f, h in zip(frames, hdrs) if float(h.get('EXPTIME', 0)) == emax]
    sel = sel[::max(1, len(sel) // 9)][:9]
    imgs = []
    for f in sel:
        with fits.open(f) as F:
            hdu = F[1] if (not F[0].header.get('NAXIS') and len(F) > 1) else F[0]
            imgs.append(hdu.data.astype(np.float32))
    raw = np.median(imgs, 0) if len(imgs) > 2 else np.min(imgs, 0)
    return _hot(raw, n)


_DHOT = {}


def dark_hot(dcurrent, n=150):
    if dcurrent not in _DHOT:
        _DHOT[dcurrent] = {(int(y), int(x)) for y, x in _hot(fits.getdata(dcurrent, -1).astype(np.float32), n)}
    return _DHOT[dcurrent]


def votes(R, dset, search=0):
    """{(dx, dy): number of raw hot pixels (x, y) with a dark hot pixel at (x+dx, y+dy)}"""
    return {(dx, dy): sum((int(y) + dy, int(x) + dx) in dset for y, x in R)
            for dy in range(-search, search + 1) for dx in range(-search, search + 1)}


def subpixel_shift(R, dset, search=8):
    """(dx, dy) of raw against a dark, to a half pixel: the 6205 window moved between Karpov's
    2019-07 and 2019-10 darks by about (-1.5, -1.5) binned px (an odd number of unbinned ones),
    the hot pixels then vote evenly for the four integer shifts around it.  Vote-weighted mean
    of the shifts with at least half the best vote; None when nothing stands out."""
    v = votes(R, dset, search)
    top = max(v.values())
    if top < 15:
        return None
    sel = [(k, n) for k, n in v.items() if n >= top / 2]
    w = sum(n for _, n in sel)
    return (sum(k[0] * n for k, n in sel) / w, sum(k[1] * n for k, n in sel) / w, top)


def build_calibset(name, hdrs, frames=None):
    h0 = hdrs[0]
    pid = str(h0['PRODUCT_ID'])
    chip, (x0, y0) = CHIPS[pid]
    night = name.split('-')[0]
    date = h0.get('DATE-OBS', night)[:10]
    tair = float(np.median([float(h['CCD_AIR']) for h in hdrs if h.get('CCD_AIR') is not None]))
    root = os.path.join(ARCH, 'calibsets', name)
    out = os.path.join(root, chip, night[:4])
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(out)
    base = fits.Header()
    for k in ('CCD_NAME', 'CCD_TYPE', 'CCD_SER', 'CCD_CHIP', 'INSTRUME', 'TELESCOP', 'PRODUCT_ID'):
        if k in h0:
            base[k] = h0[k]
    info = dict(chip=chip, night=night, ccd_air=round(tair, 2), darks={}, flats={})
    byexp = {}
    for f in glob.glob(os.path.join(KARPOV, 'masterdarks', f'dark_auger_NF4_{pid}_*_2x2_1024x1024_*.fits')):
        try:
            e = float(f.rsplit('_', 1)[1][:-5])
        except ValueError:
            continue   # _bias, _dcurrent
        byexp.setdefault(e, []).append(f)
    b = bias_model(pid, date, tair)
    # Karpov's window darks were not always taken with the science window where it is now
    # (6205: moved half a binned pixel between 2019-07 and 2019-10): only a month whose hot
    # pixels fall on the frames' own counts, the nearest such per exposure; an exposure no
    # matching month has gets that month's dark current x exposure
    R = raw_hot(frames, hdrs) if frames else None
    dcs = sorted(glob.glob(os.path.join(KARPOV, 'masterdarks', f'dark_auger_NF4_{pid}_*_2x2_1024x1024_dcurrent.fits')))
    match = {}
    if R is not None:
        for dc in dcs:
            match[_kdate(dc)] = votes(R, dark_hot(dc))[(0, 0)] / len(R)
        info['dark_match'] = {k: round(v, 2) for k, v in match.items()}
        good = {k for k, v in match.items() if v >= 0.5}
        if not good:
            log(f"{name}: no Karpov dark matches the frames' hot pixels (best "
                f"{max(match.values(), default=0):.2f}), nearest months taken as they are")
        else:
            byexp = {e: [f for f in fl if _kdate(f) in good] for e, fl in byexp.items()}
            gm = nearest([dc for dc in dcs if _kdate(dc) in good], night)
            for e in sorted({float(h.get('EXPTIME', 0)) for h in hdrs}):
                if not byexp.get(e):
                    byexp[e] = [('dcurrent', gm, e)]
    # the window in the 2048^2 flats: (x0, y0) holds for the 2026 darks' window
    fx, fy = float(x0), float(y0)
    ref = [dc for dc in dcs if _kdate(dc) >= '20260101']
    if R is not None and ref:
        sh = subpixel_shift(R, dark_hot(ref[0]))
        if sh is None:
            log(f"{name}: window against {os.path.basename(ref[0])} unclear, flats cut at {x0},{y0}")
        else:
            fx, fy = x0 + sh[0], y0 + sh[1]
            info['flat_window'] = [round(fx, 2), round(fy, 2), sh[2]]
    for e, fl in sorted(byexp.items()):
        if not fl:
            continue
        if isinstance(fl[0], tuple):          # ('dcurrent', file, exposure)
            f = fl[0][1]
            data = fits.getdata(f, -1).astype(np.float32) * np.float32(e)
        else:
            f = nearest(fl, night)
            data = fits.getdata(f, -1).astype(np.float32)
        h = base.copy()
        h.update(IMAGETYP='mdark', EXPTIME=e, CCD_TEMP=-20.0, BINX=2, BINY=2, BINNING='2x2',
                 KSOURCE=os.path.basename(f), KBIAS=(round(b, 2), 'Karpov bias model added [ADU]'),
                 KMATCH=(round(match.get(_kdate(f), -1), 2), "frames' hot pixels on this dark's"))
        fits.PrimaryHDU(data + np.float32(b), h).writeto(
            os.path.join(out, f'dark-020-{e:05.1f}-2x2-1024x1024.fits'))
        info['darks'][e] = [os.path.basename(f) + (' x exptime' if isinstance(fl[0], tuple) else ''), round(b, 2)]
    for flt in sorted({str(h.get('FILTER', '')).strip() for h in hdrs} - {''}):
        fl = glob.glob(os.path.join(KARPOV, 'masterflats', f'masterflat_auger_NF4_{pid}_*_2x2_2048x2048_{flt}.fits'))
        if not fl:
            log(f"{name}: no Karpov flat for {chip} {flt}")
            continue
        f = nearest(fl, night)
        from scipy.ndimage import map_coordinates
        yy, xx = np.mgrid[0:1024, 0:1024].astype(np.float32)
        k = map_coordinates(fits.getdata(f, -1).astype(np.float32), [yy + fy, xx + fx], order=1, mode='nearest')
        k /= np.median(k)
        h = base.copy()
        h.update(IMAGETYP='mflat', FILTER=flt, BINX=2, BINY=2, BINNING='2x2', KSOURCE=os.path.basename(f),
                 KWINDOW=f'{fx:.2f},{fy:.2f}')
        fits.PrimaryHDU(k, h).writeto(os.path.join(out, f'flat-{flt}-2x2.fits'))
        info['flats'][flt] = os.path.basename(f)
    with open(os.path.join(root, 'calib.json'), 'w') as fh:
        json.dump(info, fh, indent=1)
    log(f"{name}: calib {chip} air {tair:.1f} C bias {b:.1f} flat window {fx:.1f},{fy:.1f}: darks "
        + ' '.join(f"{e:g}s<{v[0].split('_')[4]}" for e, v in info['darks'].items())
        + '; flats ' + ' '.join(f"{k}<{v.split('_')[4]}" for k, v in info['flats'].items()))
    return root


def select(rawdir, pids, size=(1024, 1024)):
    out = []
    for p in glob.glob(os.path.join(rawdir, '**', '*.fits'), recursive=True):
        try:
            h = header(p)
        except Exception:
            continue
        nx = h.get('ZNAXIS1', h.get('NAXIS1'))
        ny = h.get('ZNAXIS2', h.get('NAXIS2'))
        if str(h.get('PRODUCT_ID')) in pids and h.get('BINX') == 2 and (nx, ny) == size:
            out.append((float(h.get('CTIME', 0)) + float(h.get('USEC', 0)) / 1e6, p, h))
    out.sort(key=lambda x: x[0])
    return [x[1] for x in out], [x[2] for x in out]


def imgproc(src, tmp, calib_root=None):
    dst = os.path.join(tmp, os.path.basename(src))
    with fits.open(src) as F:
        hdu = F[1] if (not F[0].header.get('NAXIS') and len(F) > 1) else F[0]
        fits.PrimaryHDU(hdu.data, hdu.header).writeto(dst, overwrite=True)
    env = dict(os.environ, PYTHONPATH=SRC)
    if calib_root:
        env['ASARINA_CALIB_ROOT'] = calib_root
    r = subprocess.run(['timeout', '900', sys.executable, '-m', 'asarina.pipeline.imgproc',
                        '--config', os.path.join(ARCH, 'etc', 'asarina.conf'), '--kinseries-queue', '-f', dst],
                       cwd=tmp, env=env, capture_output=True, text=True)
    with open(dst + '.log', 'w') as f:
        f.write(r.stdout + r.stderr)
    return r.returncode


def wait_flares(obs, steps, limit=900):
    t = time.time()
    while time.time() - t < limit:
        if all(os.path.exists(os.path.join(obs, f'step{k:02d}', 'flares.txt')) for k in steps):
            return True
        time.sleep(5)
    return False


def replay_obs(obs, args):
    series = sorted((K._load(p, None) for p in glob.glob(os.path.join(obs, 'series', '*.json'))),
                    key=lambda j: j['ctime'])
    series = [j for j in series if j]
    spath = os.path.join(obs, 'state.json')
    state = {'done': [], 'failed': []}
    for d in glob.glob(os.path.join(obs, 'step[0-9][0-9]')):
        shutil.rmtree(d)
    rargs = types.SimpleNamespace(jobs=args.jobs, timeout=1800, kinstep_args='')
    for n in range(1, len(series) + 1):
        due = K.due_frame_step(series[:n], state)
        if due is None:
            continue
        k, first, nframes, points = due
        ok = K.run_step(obs, series[:n], k, rargs, nframes=nframes, points=points, first=first)
        state.setdefault('done' if ok else 'failed', []).append(k)
        state['first'], state['last_n'] = first, nframes
        state.setdefault('step_frames', {})[str(k)] = nframes
        K._save(spath, state)
        log(f"{os.path.basename(obs)}: step {k} on {nframes - first} frames: {'ok' if ok else 'FAILED'}")
    # the observation is over: frames past the last step (16 frames = one 12-frame step and
    # 4 left, GRB 250207A's T0+390..540 s) get a final step of fewer, equal bins
    first, last_n = state.get('first', 0), state.get('last_n', 0)
    if state['done'] and last_n < len(series) <= first + K.MAX_FRAME_STEP * K.POINTS:
        from asarina.pipeline.framestep import exposure_bins
        exps = [j.get('exptime', 0.0) for j in series]
        for p in range(K.POINTS, 3, -1):
            if exposure_bins(exps[first:len(series)], p) is not None:
                k = max(state['done'] + state['failed']) + 1
                ok = K.run_step(obs, series, k, rargs, nframes=len(series), points=p, first=first)
                state.setdefault('done' if ok else 'failed', []).append(k)
                state['last_n'] = len(series)
                state.setdefault('step_frames', {})[str(k)] = len(series)
                K._save(spath, state)
                log(f"{os.path.basename(obs)}: final step {k} on {len(series) - first} frames in {p} bins: "
                    f"{'ok' if ok else 'FAILED'}")
                break
    if not wait_flares(obs, state['done']):
        log(f"{os.path.basename(obs)}: flare search incomplete after 15 min")
    state['reported'] = list(state['done'])
    K._save(spath, state)
    if state['done']:
        newest = max(state['done'])
        for f in glob.glob(os.path.join(obs, 'step[0-9][0-9]', 'deep.fits')):
            if int(os.path.basename(os.path.dirname(f))[4:]) != newest:
                os.remove(f)
    env = dict(os.environ, PYTHONPATH=SRC)
    with open(os.path.join(obs, 'trigreport.log'), 'w') as lf:
        subprocess.run([sys.executable, '-m', 'asarina.pipeline.trigreport', 'build', obs],
                       env=env, stdout=lf, stderr=subprocess.STDOUT)
    if state['done'] and not args.no_deep:
        with open(os.path.join(ARCH, 'deep.log'), 'a') as lf:
            subprocess.run([sys.executable, os.path.join(D, 'bin', 'fram-ll-deep.py'), obs],
                           env=dict(env, FRAM_LL_ROOT=ARCH, FRAM_LL_PUBLISH='0'),
                           stdout=lf, stderr=subprocess.STDOUT)
    return state


def setup(redo=False):
    """ARCH emptied (redo; run.out, the caller's log, kept) and its asarina config written
    from the live one."""
    if redo and os.path.isdir(ARCH):
        for x in os.listdir(ARCH):
            if x == 'run.out':
                continue
            p = os.path.join(ARCH, x)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        log("--redo: previous results removed")
    os.makedirs(os.path.join(ARCH, 'etc'), exist_ok=True)
    live = open(os.path.join(D, 'etc', 'asarina.conf')).read()
    for k in ('phdb', 'png', 'kin'):
        live = live.replace(os.path.join(D, k), os.path.join(ARCH, k))
    with open(os.path.join(ARCH, 'etc', 'asarina.conf'), 'w') as f:
        f.write(f"# written by fram-ll-replay.py from {D}/etc/asarina.conf, outputs moved into {ARCH}\n" + live)


def pages():
    """Every trigger page and ARCH/index.html, also for triggers the deep search never ran on."""
    env = dict(os.environ, PYTHONPATH=SRC, FRAM_LL_ROOT=ARCH, FRAM_LL_PUBLISH='0')
    subprocess.run([sys.executable, os.path.join(D, 'bin', 'fram-ll-deep.py'), '--pages'], env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rawdirs', nargs='+')
    ap.add_argument('--pid', default='6205', help='PRODUCT_ID(s) of the camera body, comma separated (default 6205)')
    ap.add_argument('--karpov', action='store_true', help="per-trigger masters from Karpov's monthly calibrations")
    ap.add_argument('-P', type=int, default=8, help='parallel imgproc (default 8)')
    ap.add_argument('-j', '--jobs', type=int, default=8, help='framestep bins in parallel')
    ap.add_argument('--no-deep', action='store_true')
    ap.add_argument('--redo', action='store_true', help='empty ARCH first (a full rerun)')
    ap.add_argument('--size', default='1024x1024',
                    help="frame size NXxNY (default the 1024x1024 window; 2072x2063: the full-chip "
                         "frames of the grb_losleones.py mosaics, calibrated from ~/calib, not --karpov)")
    args = ap.parse_args()
    setup(args.redo)
    for d in ('kin/obs', 'tmp', 'trigger'):
        os.makedirs(os.path.join(ARCH, d), exist_ok=True)
    lockf = open(os.path.join(KIN, 'lock'), 'w')
    fcntl.flock(lockf, fcntl.LOCK_EX)        # the runners imgproc starts exit at once
    for rawdir in args.rawdirs:
        rawdir = os.path.abspath(rawdir.rstrip('/'))
        name = '-'.join(rawdir.split('/')[-3:-1])
        done = os.path.join(ARCH, 'done', name)
        if os.path.exists(done):
            log(f"{name}: done before, skipped")
            continue
        size = tuple(int(x) for x in args.size.split('x'))
        frames, hdrs = select(rawdir, set(args.pid.split(',')), size)
        if not frames:
            log(f"{name}: no frames of {args.pid} 2x2 {args.size}")
            continue
        croot = build_calibset(name, hdrs, frames) if args.karpov else None
        t = time.time()
        tmp = os.path.join(ARCH, 'tmp', name)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        before = set(glob.glob(os.path.join(KIN, 'obs', '*')))
        with ThreadPoolExecutor(args.P) as ex:
            rcs = list(ex.map(lambda p: imgproc(p, tmp, croot), frames))
        K.ingest(KIN)
        obss = sorted(set(glob.glob(os.path.join(KIN, 'obs', '*'))) - before) or \
            sorted(o for o in glob.glob(os.path.join(KIN, 'obs', '*')) if os.path.getmtime(o) > t)
        nq = sum(len(glob.glob(os.path.join(o, 'series', '*.json'))) for o in obss)
        log(f"{name}: {len(frames)} frames, imgproc ok {rcs.count(0)}, queued {nq}, "
            f"{time.time() - t:.0f} s; observations {[os.path.basename(o) for o in obss]}")
        for obs in obss:
            st = replay_obs(obs, args)
            log(f"{name} {os.path.basename(obs)}: steps {st['done']} failed {st['failed']}")
        os.makedirs(os.path.dirname(done), exist_ok=True)
        with open(done, 'w') as f:
            json.dump({'obs': [os.path.basename(o) for o in obss], 'frames': len(frames),
                       'seconds': round(time.time() - t)}, f)
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"{name}: done in {time.time() - t:.0f} s")
    pages()


if __name__ == '__main__':
    main()
