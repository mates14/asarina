#!/usr/bin/env python3
"""asarina-calib-rebuild: the monthly calibration rebuild of the active cameras (cameras.ini).

On zeus (the master set ~/calib):
  asarina-calib-rebuild [--year Y] [--only NAME ...]       build (Y: the previous month's year): sync, masters, dark models,
        RTS catalogues, post step -> ~/calib-new/<date>/<chip>/<Y>/ (nothing installed)
  asarina-calib-rebuild --install [--year Y] [--only ...]  put the newest build into
        ~/calib/<chip>/<Y>/ (the old one kept as <Y>.bak-<date>)
On a telescope machine (d, lascaux):
  asarina-calib-rebuild --pull                             mirror ~/calib/<chip>/ from zeus for
        the cameras whose mirror is this machine (only those: one set, kept in step)

Per camera:
  1. source given: rsync the camera's darks and (sky)flats of the year from the remote archive
     (read-only there) into the local archive
  2. asarina-make-calib --year Y --camera <chip>: master darks and flats of the year
  3. asarina-darkmodel for every temperature/binning/size with >= 3 master exposures:
     dark-TTT-model-BxB-WxH.fits
  4. asarina-rtspix for every temperature/binning/size of the raw darks of the last 12 months
     (to today, so the January run's one also covers the new year until February), at most
     rts_max evenly spread:
     rtspix-TTT-BxB-WxH.fits
  5. post (cameras.ini), run in the build's <chip>/<Y>/
"""
import argparse, configparser, datetime as dt, glob, os, re, shlex, socket, subprocess, sys
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
CONF = Path(__file__).with_name('cameras.ini')
ZEUS = 'zeus'
LOG = HOME / 'log' / 'calib-rebuild.log'
RTS_MIN = 100          # fewer raw darks in a group: no RTS catalogue for it
from asarina.calib.rtspix import TMIN as RTS_TMIN   # shortest dark rtspix uses [s]


def log(msg):
    line = f"{dt.datetime.now():%y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def run(cmd, cwd=None):
    """Run cmd (list) niced, its output into the log; True on success."""
    log('  $ ' + ' '.join(shlex.quote(str(c)) for c in cmd[:8]) + (' ...' if len(cmd) > 8 else ''))
    with open(LOG, 'a') as f:
        r = subprocess.run(['nice'] + [str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        log(f"  failed (rc {r.returncode})")
    return r.returncode == 0


def cameras(conf=None):
    cp = configparser.ConfigParser(inline_comment_prefixes=('#',))
    cp.read(conf or CONF)
    out = {}
    for name in cp.sections():
        c = dict(cp[name])
        c['name'] = name
        c['archive'] = os.path.expanduser(c['archive'])
        c['rts_max'] = int(c.get('rts_max', 5000))
        c['rts_tmin'] = float(c.get('rts_tmin', RTS_TMIN))
        c['rts_drift'] = float(c['rts_drift']) if c.get('rts_drift') else None
        out[name] = c
    return out


def sync(c, year):
    if not c.get('source'):
        return True
    src, cam = c['source'].format(Y=year).rstrip('/') + '/', c['cam']
    dst = Path(c['archive']) / str(year)
    dst.mkdir(parents=True, exist_ok=True)
    inc = ['--include=/[0-9]*/']
    for sub in ('darks', 'skyflats', 'flats'):
        inc += [f'--include=/[0-9]*/{sub}/', f'--include=/[0-9]*/{sub}/{cam}/***']
    # BatchMode: a login that needs a password or a missing agent fails now, not by --timeout
    return run(['rsync', '-a', '--timeout=600', '-e', 'ssh -o BatchMode=yes']
               + inc + ['--exclude=*', src, f'{dst}/'])


MASTER = re.compile(r'dark-(\d{3})-(\d+\.\d)-(\d+x\d+)-(\d+x\d+)\.fits$')


def darkmodels(d):
    groups = defaultdict(list)
    for f in sorted(d.glob('dark-*.fits')):
        m = MASTER.match(f.name)
        if m:
            groups[(m[1], m[3], m[4])].append(f.name)
    best = {}                       # the loader keys a model by temperature and binning only
    for (t, b, s), fs in groups.items():
        if len(fs) >= 3 and len(fs) > len(best.get((t, b), (None, []))[1]):
            best[(t, b)] = (s, fs)
    ok = True
    for (t, b), (s, fs) in sorted(best.items()):
        if True:
            ok &= run(['asarina-darkmodel'] + fs + ['-o', f'dark-{t}-model-{b}-{s}.fits'], cwd=d)
    return ok


def rts_window(year, today=None):
    """(first, last) night of the darks for the RTS catalogue filed under year.  The year being
    built by the monthly run (or completed by the January one): the 12 months up to today, so
    the January run's catalogue reaches the new year's first darks and covers January frames
    until February.  A past year (an archive rebuilt later, FRAM-ORM 2021 in 2026): its own
    darks - the catalogue covers only the dates of its darks, so today's would cover none of
    the year's frames."""
    today = today or dt.date.today()
    y = int(year)
    if today <= dt.date(y + 1, 1, 31):
        return today - dt.timedelta(days=365), today
    return dt.date(y, 1, 1), dt.date(y, 12, 31)


def raw_darks(c, year, chip):
    """Raw darks of chip in rts_window(year), grouped by (temp, binning, size): their stats
    come from make_calib's cache (filled by the masters step for this year)."""
    from asarina.calib import make_calib as mc
    since, until = rts_window(year)
    files = []
    for y in range(since.year, until.year + 1):
        if Path(c['archive'], str(y)).is_dir() or glob.glob(f"{c['archive']}/{y}[0-9]*"):
            files += mc.find_calibration_files(c['archive'], str(y), 'dark')
    files = [f for f in files if os.path.basename(f)[:8].isdigit()
             and since <= dt.datetime.strptime(os.path.basename(f)[:8], '%Y%m%d').date() <= until]
    stats = mc.compute_stats_parallel(files, 'dark', n_workers=8)
    groups = defaultdict(list)
    for s in stats:
        # rtspix uses only darks of >= rts_tmin s: spread only those over the year
        if s and s.get('camera_id') == chip and s.get('ccd_temp') is not None \
                and float(s.get('exptime') or 0) >= c['rts_tmin']:
            t = 5 * round(float(s['ccd_temp']) / 5)
            groups[(f'{-t:03d}' if t <= 0 else f'p{t:02d}', s.get('binning') or '1x1',
                    f"{s['naxis1']}x{s['naxis2']}", s.get('readmode') or '')].append(s['file'])
    # the loader keys an RTS catalogue by temperature and binning only: one per (t, b), from
    # its most numerous size and readout mode (never mixed)
    best = {}
    for (t, b, sz, rm), fs in groups.items():
        if len(fs) > len(best.get((t, b), ('', '', []))[2]):
            best[(t, b)] = (sz, rm, fs)
    return {(t, b, sz): fs for (t, b), (sz, rm, fs) in best.items()}


def spread(files, n):
    files = sorted(files, key=os.path.basename)
    if n <= 0 or len(files) <= n:
        return files
    return [files[int(i * len(files) / n)] for i in range(n)]


def rtscats(c, year, d):
    ok = True
    for (t, b, s), fs in sorted(raw_darks(c, year, c['chip']).items()):
        # only the working temperatures: those with a dark model of the same binning (odd
        # temperatures have a few darks of one session; rtspix refuses those anyway)
        if not list(d.glob(f'dark-{t}-model-{b}-*.fits')):
            log(f"  RTS {t} {b} {s}: no dark model at this temperature, skipped ({len(fs)} darks)")
            continue
        if len(fs) < RTS_MIN:
            log(f"  RTS {t} {b} {s}: only {len(fs)} darks, skipped")
            continue
        fs = spread(fs, c['rts_max'])
        lst = d / f'rtspix-{t}-{b}-{s}.list'
        lst.write_text('\n'.join(fs) + '\n')
        log(f"  RTS {t} {b} {s}: {len(fs)} darks")
        ok &= run([sys.executable, '-c', 'import sys; from asarina.calib.rtspix import main; '
                   'main(sys.argv[1:-1] + open(sys.argv[-1]).read().split())',
                   '--nproc=8', f"--tmin={c['rts_tmin']:g}"]
                  + ([f"--drift={c['rts_drift']:g}"] if c['rts_drift'] else [])
                  + ['-o', f'rtspix-{t}-{b}-{s}.fits', str(lst)], cwd=d)
    return ok


def build(c, year, base, sync_source=True):
    log(f"== {c['name']} ({c['chip']}) {year}")
    # the masters' year and the years of the RTS darks (to today in January: the new year's)
    since, until = rts_window(year)
    if sync_source and not all(sync(c, str(y)) for y in sorted({int(year)} | set(range(since.year, until.year + 1)))):
        return False
    if not run(['asarina-make-calib', '--year', year, '--archive', c['archive'],
                '--camera', c['chip'], '--output', base]):
        return False
    d = base / c['chip'] / year
    if not d.is_dir() or not list(d.glob('dark-*.fits')):
        # make-calib exits 0 when every combine failed (ORM 2021: an empty directory)
        log(f"  {c['name']}: FAILED: no master darks in {d}")
        return False
    ok = darkmodels(d) & rtscats(c, year, d)
    if c.get('post'):
        ok &= run(['sh', '-c', c['post']], cwd=d)
    log(f"  {c['name']}: {'done' if ok else 'INCOMPLETE'}: {d} ({len(list(d.glob('*.fits')))} files)")
    return ok


def install(c, year):
    builds = sorted(glob.glob(str(HOME / 'calib-new' / '[0-9]*' / c['chip'] / year)))
    if not builds:
        log(f"install {c['name']}: no build of {c['chip']}/{year}")
        return False
    src, dst = Path(builds[-1]), HOME / 'calib' / c['chip'] / year
    if not list(src.glob('dark-*.fits')):
        log(f"install {c['name']}: {src} has no master darks, not installed")
        return False
    if dst.is_dir():
        bak = dst.with_name(f'{year}.bak-{dt.date.today():%Y%m%d}')
        if not bak.exists():
            run(['cp', '-a', dst, bak])
    dst.mkdir(parents=True, exist_ok=True)
    # --delete: the year is the build exactly (two dark models of one temperature would compete)
    return run(['rsync', '-a', '--delete', f'{src}/', f'{dst}/']) and (log(f"installed {src} -> {dst}") or True)


def pull(cams, host):
    ok = True
    for c in cams.values():
        if c.get('mirror') == host:
            # --delete keeps the mirror identical to zeus, the <Y>.bak-* backups included
            ok &= run(['rsync', '-a', '--delete', f"{ZEUS}:calib/{c['chip']}/", str(HOME / 'calib' / c['chip']) + '/'])
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--year', default=str((dt.date.today().replace(day=1) - dt.timedelta(days=1)).year),
                    help='default: the year of the previous month - the run of January 2 completes '
                         'the old year, the new one is first built on February 2 (until then the '
                         'calibration falls back to the old year)')
    ap.add_argument('--only', nargs='*', help='cameras.ini sections (default: all)')
    ap.add_argument('--conf', help=f'camera table (default {CONF})')
    ap.add_argument('--no-sync', action='store_true',
                    help='build from the archive as it is, without fetching from source')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--install', action='store_true')
    g.add_argument('--pull', nargs='?', const=socket.gethostname().split('.')[0], metavar='HOST',
                   help='mirror this machine\'s cameras from zeus (HOST: as named in cameras.ini)')
    a = ap.parse_args(argv)
    cams = cameras(a.conf)
    if a.only:
        cams = {k: cams[k] for k in a.only}
    if a.pull:
        sys.exit(0 if pull(cams, a.pull) else 1)
    if a.install:
        sys.exit(0 if all([install(c, a.year) for c in cams.values()]) else 1)
    import fcntl
    lock = open(HOME / '.cache' / 'asarina-calib-rebuild.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('asarina-calib-rebuild: running already')
    base = HOME / 'calib-new' / f'{dt.date.today():%Y%m%d}'
    res = {c['name']: build(c, a.year, base, not a.no_sync) for c in cams.values()}
    log('summary: ' + ', '.join(f"{k} {'ok' if v else 'FAILED'}" for k, v in res.items()))
    sys.exit(0 if all(res.values()) else 1)


if __name__ == '__main__':
    main()
