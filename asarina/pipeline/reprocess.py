#!/usr/bin/env python3
"""
Reprocess the image archives with asarina-imgproc, newest frame first.

Meant to run for weeks as a service (hog: D50 and SBT archives, ~25 TB), so
it never lists an archive as a whole: night directories are listed one at a
time, newest first, as the work reaches them, and everything known is kept in
a SQLite state file.  A restart - the service's or the machine's - resumes
where it stopped; frames that were being processed go back to the queue.

Each frame ends in one of
    done      ECSV in phdb, inserted into the photometric database (if it
              passes the db_* gate of the archive's asarina config, else the
              frame is deleted from the database)
    failed    with the reason imgproc gave (its exit code), and its rows
              deleted from the database: a frame that fails now was most
              likely a bad solution that went undetected before
    skipped   not an object frame
Failures are recoverable (a dark or flat may be supplied, the catalog come
back, a crash be fixed) or not (no stars, no solution, a rejected one); the
report says which, and lists the missing darks and flats.  "retry" puts
chosen frames back in the queue, e.g. after making the missing darks.
"reupload" repeats only the photometric DB step for the frames where it
failed (the database was down, full, ...), and records how it went.

    asarina-reprocess run                     # the service
    asarina-reprocess report [--by year]
    asarina-reprocess list --reason nosolve --limit 20
    asarina-reprocess retry --reason nodark --chip andor46 --nights 20160101-20171231
    asarina-reprocess reupload [--workers 4]

Setup (~/.config/asarina/reprocess-HOST.ini if there is one, else reprocess.ini):

    [reprocess]
    host = hog              # the machine this setup is for: run, retry and reupload refuse
                            # to work from another one (the home is shared, the state is not)
    state = /storage2/reprocess/state.sqlite
    logdir = /storage2/reprocess/log
    workers = 20            # frames at a time, when there is no hosts =
    hosts = hog:12, bis:16  # frames at a time per machine: the others over ssh
    timeout = 1800          # s per frame
    nice = 10
    settle_days = 2         # leave the latest nights to real time
    photdb = yes            # insert into / delete from the photometric DB; defer: not now,
                            # every frame marked db 'error: deferred', for a later reupload

    [archive D50]
    root = /storage/archive-images/D50/images
    config = ~/.config/asarina/d50.conf       # asarina config for imgproc
    cameras = C0                              # CCD directories, default all
    args = --sbt-window-patch                 # more imgproc options
    until = 20261028                          # last night, default all but settle_days
    hosts = hog                               # only these machines take its frames

phdb_root, phdb_date_fmt and phdb_by_night go to the asarina configs.

More machines (hog, bis, ... sharing the home over NFS): one coordinator - this service, on
the machine of host = - keeps the queue, the state and the photometric DB step, and starts
asarina-imgproc on the others over ssh (hosts =).  Everything a frame needs and makes goes
through the shared filesystems (archive, ~/calib, configs, ~/phdb); only the exit code and
the log come back.  So:
  - the ssh login must work without an agent or a password (BatchMode), the service's way;
  - every path imgproc is given must be the same on all the machines that take the archive:
    a --skymap-dir on a local disk restricts the archive to its machine (hosts = hog);
  - a remote frame runs under timeout(1) there, and a stop kills it there too; if the
    coordinator dies without a stop, remote frames run to their end or to the timeout;
  - a machine that cannot be reached (ssh exits 255) gets no frames for 5 minutes, and its
    frames go back to the queue;
  - each frame records the machine that processed it (frames.host).
"""

import argparse
import configparser
import logging
import os
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SETUP_FILE = '~/.config/asarina/reprocess.ini'


def _host():
    return socket.gethostname().split('.')[0]


def default_setup():
    """~/.config/asarina/reprocess-HOST.ini when there is one, else SETUP_FILE"""
    own = os.path.expanduser(f'~/.config/asarina/reprocess-{_host()}.ini')
    return own if os.path.exists(own) else SETUP_FILE

# Directories under a CCD directory that hold no science frames
NON_SCIENCE = {'darks', 'flats', 'masterdarks', 'masterflats'}

RECOVERABLE = {'nodark', 'noflat', 'catalog', 'dophot', 'crash', 'timeout', 'nooutput',
               'toolerror'}
IRRECOVERABLE = {'unreadable', 'saturated', 'nostars', 'nosolve', 'astqual', 'idnum'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS nights (
    archive TEXT, night TEXT, scanned REAL, nframes INTEGER,
    PRIMARY KEY (archive, night));
CREATE TABLE IF NOT EXISTS frames (
    path TEXT PRIMARY KEY, archive TEXT, night TEXT, ccd TEXT, name TEXT,
    status TEXT, reason TEXT, detail TEXT,
    chip TEXT, imagetyp TEXT, filter TEXT, exptime REAL, temp REAL, binx INTEGER,
    ecsv TEXT, db TEXT, tries INTEGER DEFAULT 0,
    started REAL, finished REAL, seconds REAL, version TEXT, host TEXT);
CREATE INDEX IF NOT EXISTS frames_queue ON frames (archive, status, night, name);
"""

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=30',
       '-o', 'ServerAliveCountMax=4', '-o', 'ControlMaster=auto', '-o', 'ControlPersist=10m',
       # not in the home: a socket cannot live on NFS
       '-o', f'ControlPath=/tmp/asarina-reprocess-{os.getuid()}-%C']
SSH_DOWN = 255          # ssh's own failure (the machine is unreachable, the login refused)
PAUSE = 300             # s without frames for a machine ssh could not reach
NFS_SETTLE = 90         # s to wait for an ECSV written on another machine to show up here


def failure_class(reason):
    if reason in RECOVERABLE:
        return 'recoverable'
    if reason in IRRECOVERABLE:
        return 'irrecoverable'
    return 'unknown'


def _code_version():
    """Short commits of pyrt and asarina, '+' when modified"""
    import pyrt, asarina
    out = []
    for mod in (pyrt, asarina):
        d = Path(mod.__file__).resolve().parent
        try:
            rev = subprocess.run(['git', '-C', str(d), 'rev-parse', '--short', 'HEAD'],
                                 capture_output=True, text=True).stdout.strip()
            dirty = subprocess.run(['git', '-C', str(d), 'status', '--porcelain', '-uno'],
                                   capture_output=True, text=True).stdout.strip()
            out.append(f"{mod.__name__} {rev}{'+' if dirty else ''}")
        except OSError:
            out.append(f"{mod.__name__} ?")
    return ', '.join(out)


class Archive:
    def __init__(self, name, section):
        self.name = name
        self.root = Path(section['root'])
        self.config = os.path.expanduser(section.get('config', '')) or None
        cams = section.get('cameras', '').replace(',', ' ').split()
        self.cameras = set(cams) or None
        self.args = shlex.split(section.get('args', ''))
        self.hosts = set(section.get('hosts', '').replace(',', ' ').split()) or None
        self.until = section.get('until')   # YYYYMMDD: no later night (it is left to real time)
        self.cfg = None     # asarina config [DEFAULT], for the phdb layout
        self.makak = False  # Makak: darks in the frame stream (shutter closed)

    def pipeline(self):
        """PhotometryPipeline laid out as imgproc will be, to find its ECSVs"""
        from asarina.config import load_config
        from asarina.pipeline.ingest import PhotometryPipeline
        cfg = load_config(self.config)
        self.makak = bool(cfg.get('makak'))
        # the archive's imgproc args may put the ECSVs elsewhere
        phdb_root = cfg.get('phdb_root')
        for i, arg in enumerate(self.args):
            if arg == '--phdb-root' and i + 1 < len(self.args):
                phdb_root = self.args[i + 1]
            elif arg.startswith('--phdb-root='):
                phdb_root = arg.split('=', 1)[1]
        return PhotometryPipeline(phdb_root=phdb_root or '/home/mates/phdb',
                                  phdb_date_fmt=cfg.get('phdb_date_fmt') or '%y%m',
                                  phdb_by_night=bool(cfg.get('phdb_by_night')))

    def nights(self):
        """Night directories, newest first"""
        found = []
        for y in os.scandir(self.root):
            if not (y.is_dir() and y.name.isdigit() and len(y.name) == 4):
                continue
            for n in os.scandir(y.path):
                if n.is_dir() and n.name.isdigit() and len(n.name) == 8:
                    found.append(n.name)
        return sorted(found, reverse=True)

    def scan_night(self, night):
        """(path, ccd) of the frames of a night: target directories and queue/,
        or the frames right in the night directory"""
        frames = []
        night_dir = self.root / night[:4] / night
        for ccd in os.scandir(night_dir):
            if ccd.is_file() and ccd.name.endswith(('.fits', '.fit')):
                frames.append((ccd.path, ''))       # one camera, frames in the night (Makak)
                continue
            if not ccd.is_dir():
                continue
            for target in os.scandir(ccd.path):
                if not target.is_dir() or target.name in NON_SCIENCE:
                    continue
                for f in os.scandir(target.path):
                    if f.is_file() and f.name.endswith(('.fits', '.fit')):
                        frames.append((f.path, ccd.name))
        return frames


class State:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=120)
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(frames)")}
        if 'host' not in cols:      # a state from before the ssh dispatch
            self.db.execute("ALTER TABLE frames ADD COLUMN host TEXT")
            self.db.commit()

    def execute(self, sql, args=()):
        cur = self.db.execute(sql, args)
        self.db.commit()
        return cur

    def query(self, sql, args=()):
        return self.db.execute(sql, args).fetchall()


def _read_header(path):
    from astropy.io import fits
    from pyrt.utils.chip_id import get_camera_id
    h = fits.getheader(path)
    return h, dict(chip=get_camera_id(h), imagetyp=str(h.get('IMAGETYP', '')).strip(),
                   filter=str(h.get('FILTER', '')).strip(), exptime=h.get('EXPTIME'),
                   temp=h.get('CCD_TEMP'), binx=h.get('BINX', 1))


class Host:
    """A machine that processes frames: this one, or another over ssh"""
    def __init__(self, name, slots):
        self.name = name
        self.slots = slots
        self.remote = name not in ('', 'localhost', _host())
        self.running = 0
        self.paused_until = 0.0

    def free(self):
        return self.running < self.slots and time.time() >= self.paused_until

    def ssh(self, command):
        return SSH + [self.name, command]


def parse_hosts(text, default_slots):
    """'hog:12, bis:16' -> [Host]; empty: this machine with default_slots"""
    hosts = []
    for item in text.replace(',', ' ').split():
        name, _, n = item.partition(':')
        hosts.append(Host(name, int(n) if n else default_slots))
    return hosts or [Host(_host(), default_slots)]


class Reprocessor:
    def __init__(self, setup, archives):
        r = setup['reprocess']
        self.state = State(os.path.expanduser(r.get('state', '~/reprocess/state.sqlite')))
        self.logdir = Path(os.path.expanduser(r.get('logdir', '~/reprocess/log')))
        self.workers = r.getint('workers', max(1, (os.cpu_count() or 2) - 2))
        self.hosts = parse_hosts(r.get('hosts', ''), self.workers)
        self.timeout = r.getfloat('timeout', 1800)
        self.nice = r.getint('nice', 10)
        self.settle_days = r.getint('settle_days', 2)
        # photdb = yes | no | defer: defer (the DB is down or its disk full) records every
        # frame as 'error: deferred', without connecting; reupload inserts them later
        pv = r.get('photdb', 'no').split('#')[0].strip().lower()
        self.defer_photdb = pv == 'defer'
        self.use_photdb = self.defer_photdb or r.getboolean('photdb', False)
        self.archives = archives
        self.pipelines = {a.name: a.pipeline() for a in archives}
        self.version = _code_version()
        self.stopping = False
        self.children = {}          # path -> (Popen, Host, remote process group or None)
        self.lock = threading.Lock()
        self.local = threading.local()
        self.night_lists = {}
        self.nights_listed = 0

    # --- queue -----------------------------------------------------------

    def _refresh_nights(self):
        if time.time() - self.nights_listed < 3600:
            return
        last = (datetime.now(timezone.utc) - timedelta(hours=12, days=self.settle_days)).strftime('%Y%m%d')
        for a in self.archives:
            scanned = {n for (n,) in self.state.query(
                "SELECT night FROM nights WHERE archive=?", (a.name,))}
            self.night_lists[a.name] = [n for n in a.nights() if n <= min(last, a.until or last)
                                        and n not in scanned]
            logger.info(f"{a.name}: {len(self.night_lists[a.name])} nights not yet listed")
        self.nights_listed = time.time()

    def _scan_next_night(self, a):
        """List the newest night not yet listed; False when there is none"""
        todo = self.night_lists.get(a.name)
        if not todo:
            return False
        night = todo.pop(0)
        t = time.time()
        frames = a.scan_night(night)
        self.state.db.executemany(
            "INSERT OR IGNORE INTO frames (path, archive, night, ccd, name, status) "
            "VALUES (?, ?, ?, ?, ?, 'pending')",
            [(p, a.name, night, ccd, os.path.basename(p)) for p, ccd in frames])
        self.state.db.execute("INSERT OR REPLACE INTO nights VALUES (?, ?, ?, ?)",
                              (a.name, night, time.time(), len(frames)))
        self.state.db.commit()
        logger.info(f"{a.name} {night}: {len(frames)} frames listed in {time.time() - t:.1f}s")
        return True

    def _next_frame(self, a, exclude):
        while True:
            sql = "SELECT path FROM frames WHERE archive=? AND status='pending'"
            args = [a.name]
            if a.cameras:
                sql += f" AND ccd IN ({','.join('?' * len(a.cameras))})"
                args += sorted(a.cameras)
            sql += " ORDER BY night DESC, name DESC LIMIT ?"
            rows = self.state.query(sql, args + [len(exclude) + 1])
            for (path,) in rows:
                if path not in exclude:
                    return path
            if not self._scan_next_night(a):
                return None

    # --- one frame (worker thread) -----------------------------------------

    def _photdb(self):
        if getattr(self.local, 'conn', None) is None:
            from asarina.pipeline import photdb
            self.local.conn = photdb.connect()
        return self.local.conn

    def _db_action(self, a, header, ecsv):
        """Insert the frame into the photometric DB, or delete it; what was done"""
        if not self.use_photdb:
            return None
        if self.defer_photdb:
            return "error: deferred (photdb = defer)" + ("" if ecsv else ", a delete")
        from asarina.pipeline import photdb
        from asarina.pipeline.pipeline_utils import db_gate
        from asarina.config import load_config
        try:
            if ecsv:
                from astropy.table import Table
                cfg = load_config(a.config, str(header.get('CCD_NAME', '')).strip() or None)
                reason = db_gate(Table.read(ecsv, format='ascii.ecsv').meta, cfg)
                if not reason:
                    name, n = photdb.insert_ecsv(self._photdb(), ecsv)
                    return f"inserted {n}"
            else:
                reason = 'failed'
            prefix = photdb.frame_prefix(header['CTIME'], header.get('USEC', 0))
            n = photdb.delete_frame(self._photdb(), prefix)
            return f"deleted {n}: {reason}"
        except Exception as e:
            try:
                self.local.conn.rollback()
            except Exception:
                self.local.conn = None
            return f"error: {e}"

    def _old_ecsvs(self, a, path):
        """ECSVs of the frame already in phdb"""
        found = self.pipelines[a.name]._check_existing_ecsv(path)
        if not found:
            return []
        stem = Path(path).name.replace('-RA.fits', '').replace('.fits', '')
        return list(Path(found).parent.glob(f"{stem}*.ecsv"))

    def _env(self):
        # One frame per core: numpy's BLAS must not start a thread per core in
        # each of them (load 78 on hog's 24 cores with 16 workers).
        return dict(TERM=os.environ.get('TERM', 'xterm'), DISPLAY='', LANG='C',
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    KILL_GRACE = 20     # [s] after a SIGTERM, what is left of the group gets SIGKILL

    def _kill(self, proc, host, pgid, sig):
        """Signal the frame's process group: here, or on its machine.  A SIGTERM is followed
        by a SIGKILL of the group KILL_GRACE later: IRAF's ecl.e ignores SIGTERM, outlives
        imgproc and then spins at 100 % CPU (nine of them on bis for two days, 2026-12-16..18)."""
        if pgid is None:
            def k(s):
                try:
                    os.killpg(proc.pid, s)
                except ProcessLookupError:
                    pass
            k(sig)
            if sig == signal.SIGTERM:
                threading.Timer(self.KILL_GRACE, k, args=(signal.SIGKILL,)).start()
            return
        cmd = f'kill -{sig.name.removeprefix("SIG")} -- -{pgid} 2>/dev/null'
        if sig == signal.SIGTERM:
            cmd += f'; sleep {self.KILL_GRACE}; kill -KILL -- -{pgid} 2>/dev/null'
        subprocess.run(host.ssh(cmd), stdin=subprocess.DEVNULL, capture_output=True,
                       timeout=60 + self.KILL_GRACE)

    def _find_ecsv(self, a, path, host):
        ecsvs = self._old_ecsvs(a, path)
        # written on another machine: this one's NFS cache may not list it yet
        t = time.time()
        while not ecsvs and host.remote and time.time() - t < NFS_SETTLE:
            time.sleep(5)
            ecsvs = self._old_ecsvs(a, path)
        return ecsvs

    def check_hosts(self):
        """Leave out the machines that cannot run frames (no login, no imgproc, no archive)"""
        for h in [h for h in self.hosts if h.remote]:
            roots = sorted({str(a.root) for a in self.archives if not a.hosts or h.name in a.hosts})
            test = ' && '.join(['command -v asarina-imgproc >/dev/null']
                               + [f'test -d {shlex.quote(r)}' for r in roots])
            try:
                r = subprocess.run(h.ssh(test), stdin=subprocess.DEVNULL, capture_output=True,
                                   text=True, timeout=120)
                ok, why = r.returncode == 0, (r.stderr.strip() or f"exit {r.returncode}")
            except subprocess.TimeoutExpired:
                ok, why = False, 'no answer'
            if ok:
                logger.info(f"{h.name}: {h.slots} frames at a time over ssh")
            else:
                logger.error(f"{h.name}: left out ({test}: {why[-300:]})")
                self.hosts.remove(h)
        if not self.hosts:
            sys.exit("no machine to process frames on")

    def process(self, a, path, host=None):
        host = host or self.hosts[0]
        t0 = time.time()
        res = dict(status='failed', reason=None, detail=None, ecsv=None, db=None, host=host.name)
        try:
            header, info = _read_header(path)
        except Exception as e:
            res.update(reason='unreadable', detail=str(e))
            return res, {}, ''
        if info['imagetyp'].lower() != 'object':
            res.update(status='skipped', reason=info['imagetyp'] or 'no IMAGETYP')
            return res, info, ''

        # The frame's results are those of this run: nothing earlier stays
        for old in self._old_ecsvs(a, path):
            old.unlink()

        cmd = ['nice', '-n', str(self.nice), 'asarina-imgproc', '-f', '--no-raw-update',
               '--dophot-workers', '1']
        if a.config:
            cmd += ['--config', a.config]
        cmd += a.args + [path]
        pgid = None
        if host.remote:
            # the remote shell reports its pid, which timeout(1) keeps (exec) and makes the
            # process group of the frame: a stop or a timeout here kills that group there
            env = ' '.join(f'{k}={shlex.quote(v)}' for k, v in self._env().items())
            remote = (f'echo "@@PGID $$"; exec timeout -k 60 {self.timeout:.0f} '
                      f'env -u RTS2_STAT_DIR {env} {shlex.join(cmd)}')
            proc = subprocess.Popen(host.ssh(remote), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)
            first = proc.stdout.readline()
            if first.startswith('@@PGID '):
                pgid = int(first.split()[1])
                first = ''
        else:
            env = dict(os.environ, **self._env())
            env.pop('RTS2_STAT_DIR', None)
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, env=env,
                                    start_new_session=True)
            first = ''
        with self.lock:
            self.children[path] = (proc, host, pgid)
            stopping = self.stopping
        if stopping:            # the stop came while the frame was starting
            self._kill(proc, host, pgid, signal.SIGTERM)
        try:
            # a remote frame ends by its own timeout(1); this is the backstop
            out, _ = proc.communicate(timeout=self.timeout + (180 if host.remote else 0))
        except subprocess.TimeoutExpired:
            self._kill(proc, host, pgid, signal.SIGKILL)
            if host.remote:
                proc.kill()
            out, _ = proc.communicate()
            res.update(reason='timeout', detail=f"killed after {self.timeout:.0f}s")
        finally:
            with self.lock:
                self.children.pop(path, None)
        out = first + (out or '')

        if host.remote and res['reason'] is None and proc.returncode == SSH_DOWN:
            host.paused_until = time.time() + PAUSE
            logger.warning(f"{host.name}: ssh failed ({out.strip()[-200:]}), "
                           f"no frames for {PAUSE} s")
            res.update(status='pending')
            return res, info, out
        if host.remote and res['reason'] is None and proc.returncode in (124, 137):
            res.update(reason='timeout', detail=f"killed after {self.timeout:.0f}s on {host.name}")
        # Stopped by us (imgproc exits 1 on SIGTERM): back to the queue.  A
        # genuine failure that ends during a stop is merely retried.
        if self.stopping and res['reason'] is None and proc.returncode != 0:
            res.update(status='pending')
            return res, info, out
        if res['reason'] is None:
            from asarina.pipeline.imgproc import EXIT_CODES
            reasons = {v: k for k, v in EXIT_CODES.items()}
            ecsvs = self._find_ecsv(a, path, host) if proc.returncode == 0 else []
            if proc.returncode == 0 and ecsvs:
                res.update(status='done', reason=None, ecsv=str(ecsvs[0]))
            elif proc.returncode == 0 and a.makak and float(header.get('SLITPOSX', 1.0)) < 0.5:
                # imgproc only added it to the night's dark statistics
                res.update(status='skipped', reason='dark')
            elif proc.returncode == 0:
                res.update(reason='nooutput')
            else:
                res.update(reason=reasons.get(proc.returncode, 'crash'))
            if res['status'] == 'failed':
                # the last error imgproc logged, e.g. which dark was missing
                lines = [ln for ln in out.splitlines() if ln.strip()]
                errors = [ln for ln in lines if 'ERROR' in ln and 'FAILED:' not in ln]
                last = errors[-1] if errors else (lines[-1] if lines else f"exit {proc.returncode}")
                res['detail'] = last[-500:]
        if res['reason'] == 'notobject':
            res['status'] = 'skipped'
        elif res['status'] in ('done', 'failed'):
            res['db'] = self._db_action(a, header, res['ecsv'])
        res['seconds'] = time.time() - t0
        return res, info, out

    # --- bookkeeping (main thread) -----------------------------------------

    def _record(self, a, path, res, info, out):
        s = self.state
        if res['status'] == 'pending':
            s.execute("UPDATE frames SET status='pending' WHERE path=?", (path,))
            return
        s.execute("UPDATE frames SET status=?, reason=?, detail=?, ecsv=?, db=?, "
                  "chip=?, imagetyp=?, filter=?, exptime=?, temp=?, binx=?, "
                  "finished=?, seconds=?, version=?, host=?, tries=tries+1 WHERE path=?",
                  (res['status'], res['reason'], res['detail'], res['ecsv'], res['db'],
                   info.get('chip'), info.get('imagetyp'), info.get('filter'),
                   info.get('exptime'), info.get('temp'), info.get('binx'),
                   time.time(), res.get('seconds'), self.version, res.get('host'), path))
        night = s.query("SELECT night FROM frames WHERE path=?", (path,))[0][0]
        log = self.logdir / a.name / f"{night}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'a') as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {os.path.basename(path)} "
                    f"{res['status']} {res['reason'] or ''} {res.get('seconds', 0):.0f}s "
                    f"db={res['db']} on {res.get('host')}\n")
            if res['status'] == 'failed' and out:
                f.write(''.join(f"    {ln}\n" for ln in out.rstrip().splitlines()))
        logger.info(f"{a.name} {os.path.basename(path)}: {res['status']} "
                    f"{res['reason'] or ''} ({res.get('seconds', 0):.0f}s, {res.get('host')})")

    def run(self):
        def stop(*_):
            logger.info("stopping: killing running frames, they stay in the queue")
            with self.lock:
                self.stopping = True
                children = list(self.children.values())
            # remote kills take an ssh each: not in the signal handler's thread
            threading.Thread(target=lambda: [self._kill(p, h, g, signal.SIGTERM)
                                             for p, h, g in children], daemon=True).start()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        n = self.state.execute("UPDATE frames SET status='pending' WHERE status='running'").rowcount
        if n:
            logger.info(f"{n} frames interrupted last time, back in the queue")
        self.check_hosts()
        logger.info(f"{', '.join(f'{h.name}:{h.slots}' for h in self.hosts)}, {self.version}")

        running = {}            # future -> (archive, path, host)
        turn = 0
        with ThreadPoolExecutor(sum(h.slots for h in self.hosts)) as pool:
            while not (self.stopping and not running):
                self._refresh_nights()
                for h in self.hosts:
                    takes = [a for a in self.archives if not a.hosts or h.name in a.hosts]
                    idle = 0
                    while not self.stopping and h.free() and takes and idle < len(takes):
                        a = takes[turn % len(takes)]
                        turn += 1
                        path = self._next_frame(a, {p for _, p, _ in running.values()})
                        if path is None:
                            idle += 1
                            continue
                        idle = 0
                        self.state.execute("UPDATE frames SET status='running', started=? "
                                           "WHERE path=?", (time.time(), path))
                        h.running += 1
                        running[pool.submit(self.process, a, path, h)] = (a, path, h)
                if not running:
                    if self.stopping:
                        break
                    paused = [h.paused_until for h in self.hosts if h.paused_until > time.time()]
                    if paused:      # the frames wait for a machine, not for new nights
                        wait_s = int(min(paused) - time.time()) + 1
                        logger.info(f"all machines with work paused, next look in {wait_s} s")
                    else:
                        wait_s = 3600
                        logger.info("nothing to do, next look in an hour")
                        self.nights_listed = 0
                    for _ in range(wait_s):
                        if self.stopping:
                            break
                        time.sleep(1)
                    continue
                done, _ = wait(running, timeout=60, return_when=FIRST_COMPLETED)
                for fut in done:
                    a, path, h = running.pop(fut)
                    h.running -= 1
                    try:
                        self._record(a, path, *fut.result())
                    except Exception as e:
                        logger.exception(f"{path}: {e}")
                        self.state.execute("UPDATE frames SET status='failed', reason='crash', "
                                           "detail=? WHERE path=?", (str(e)[-500:], path))


# --- reports -----------------------------------------------------------------

def _where(args):
    sql, params = [], []
    for col, val in (('archive', args.archive), ('chip', args.chip), ('ccd', args.ccd),
                     ('filter', args.filter)):
        if val:
            sql.append(f"{col}=?")
            params.append(val)
    if args.reason:
        sql.append(f"reason IN ({','.join('?' * len(args.reason))})")
        params += args.reason
    if args.status:
        sql.append("status=?")
        params.append(args.status)
    if args.nights:
        lo, _, hi = args.nights.partition('-')
        sql.append("night BETWEEN ? AND ?")
        params += [lo, hi or lo]
    return (' WHERE ' + ' AND '.join(sql)) if sql else '', params


def report(state, args):
    where, params = _where(args)
    by = {'year': "substr(night,1,4)", 'ccd': 'ccd', 'chip': 'chip', 'night': 'night'}.get(args.by)
    group = f"archive{', ' + by if by else ''}"

    print("Nights listed:")
    for archive, n, frames in state.query(
            "SELECT archive, count(*), sum(nframes) FROM nights GROUP BY archive"):
        print(f"  {archive:6s} {n:6d} nights  {frames or 0:9d} frames")

    print("\nFrames:")
    table = defaultdict(dict)
    statuses = ['pending', 'running', 'done', 'failed', 'skipped']
    for row in state.query(f"SELECT {group}, status, count(*) FROM frames{where} "
                           f"GROUP BY {group}, status", params):
        table[tuple(row[:-2])][row[-2]] = row[-1]
    print(f"  {'':16s}" + ''.join(f"{s:>10s}" for s in statuses))
    for key in sorted(table):
        print(f"  {' '.join(str(k) for k in key):16s}"
              + ''.join(f"{table[key].get(s, 0):10d}" for s in statuses))

    print("\nFailures:")
    for row in state.query(f"SELECT {group}, reason, count(*) FROM frames{where}"
                           f"{' AND' if where else ' WHERE'} status='failed' "
                           f"GROUP BY {group}, reason ORDER BY {group}, count(*) DESC", params):
        key, reason, n = row[:-2], row[-2], row[-1]
        print(f"  {' '.join(str(k) for k in key):16s} {reason:12s} {failure_class(reason):14s} {n:9d}")

    cond = f"{where}{' AND' if where else ' WHERE'} status='failed' AND reason="
    rows = state.query(f"SELECT archive, chip, substr(night,1,4), binx, round(temp), exptime, count(*) "
                       f"FROM frames{cond}'nodark' GROUP BY 1,2,3,4,5,6 ORDER BY 1,2,3,4,5,6", params)
    if rows:
        print("\nMissing darks (archive chip year bin temp exptime: frames):")
        for *key, n in rows:
            print(f"  {' '.join(str(k) for k in key)}: {n}")
    rows = state.query(f"SELECT archive, chip, substr(night,1,4), binx, filter, count(*) "
                       f"FROM frames{cond}'noflat' GROUP BY 1,2,3,4,5 ORDER BY 1,2,3,4,5", params)
    if rows:
        print("\nMissing flats (archive chip year bin filter: frames):")
        for *key, n in rows:
            print(f"  {' '.join(str(k) for k in key)}: {n}")

    rows = state.query("SELECT count(*), avg(seconds) FROM frames WHERE finished > ?",
                       (time.time() - 86400,))
    if rows and rows[0][0]:
        print(f"\nLast 24 h: {rows[0][0]} frames, {rows[0][1]:.0f} s per frame")
    rows = state.query("SELECT db, count(*) FROM frames WHERE db LIKE 'error%' GROUP BY db")
    if rows:
        print("\nPhotometric DB errors (asarina-reprocess reupload retries them):")
        for db, n in rows:
            print(f"  {n:6d} {db[:100]}")


def list_frames(state, args):
    where, params = _where(args)
    for row in state.query(f"SELECT path, status, reason, detail FROM frames{where} "
                           f"ORDER BY night DESC, name DESC LIMIT ?", params + [args.limit]):
        print(' | '.join(str(v) for v in row if v is not None))


def retry(state, args):
    if not (args.reason or args.status):
        sys.exit("retry: give --reason or --status (e.g. --status done to redo finished frames)")
    where, params = _where(args)
    n = state.execute(f"UPDATE frames SET status='pending' {where}", params).rowcount
    print(f"{n} frames back in the queue")


def reupload(setup, args):
    """The photometric DB step again, for the frames where it failed

    Done frames are inserted from their ECSV (or deleted, if the db_* gate
    rejects them), failed ones deleted, exactly as the run does; the frame's
    db column gets the new outcome, so a repeated reupload only takes what
    still fails.  The frames are not reprocessed."""
    from collections import Counter
    archives = {s.split(None, 1)[1]: Archive(s.split(None, 1)[1], setup[s])
                for s in setup.sections() if s.startswith('archive ')}
    rp = Reprocessor(setup, list(archives.values()))
    rp.use_photdb, rp.defer_photdb = True, False

    where, params = _where(args)
    cond = (where + ' AND ' if where else ' WHERE ') + "db LIKE 'error%'"
    rows = rp.state.query(f"SELECT path, archive, ecsv FROM frames{cond} "
                          f"ORDER BY night DESC, name DESC", params)
    if args.limit:
        rows = rows[:args.limit]
    logger.info(f"{len(rows)} frames to upload again, {args.workers} workers")

    def one(a, path, ecsv):
        try:
            header, _ = _read_header(path)
        except Exception as e:
            return f"error: unreadable: {e}"
        return rp._db_action(a, header, ecsv)

    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1) or
                  logger.info("stopping after the frames in progress"))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    counts = Counter()
    todo = iter(rows)
    running = {}
    with ThreadPoolExecutor(args.workers) as pool:
        while True:
            while not stop and len(running) < 2 * args.workers:
                row = next(todo, None)
                if row is None:
                    break
                path, archive, ecsv = row
                if archive not in archives:
                    counts['no archive'] += 1
                    continue
                running[pool.submit(one, archives[archive], path, ecsv)] = path
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                path = running.pop(fut)
                try:
                    db = fut.result()
                except Exception as e:
                    db = f"error: {e}"
                rp.state.execute("UPDATE frames SET db=? WHERE path=?", (db, path))
                kind = db.split(':')[0].split()[0] if db else 'none'
                counts[kind] += 1
                if kind == 'error':
                    logger.error(f"{os.path.basename(path)}: {db[:200]}")
                n = sum(counts.values())
                if n % 500 == 0:
                    logger.info(f"{n}/{len(rows)}: {dict(counts)}")

    left = len(rows) - sum(counts.values())
    logger.info(f"{'stopped' if stop else 'finished'}: {dict(counts)}"
                f"{f', {left} not attempted' if left else ''}")
    if counts['error']:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--setup', default=None,
                        help=f'default ~/.config/asarina/reprocess-HOST.ini, else {SETUP_FILE}')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('run', help='process the archives (the service)')
    for name, hlp in (('report', 'counts, failures, missing calibrations'),
                      ('list', 'frames matching the filters'),
                      ('retry', 'put matching frames back in the queue'),
                      ('reupload', 'the photometric DB step again where it failed')):
        p = sub.add_parser(name, help=hlp)
        p.add_argument('--archive')
        p.add_argument('--chip', help='camera id (andor46, mi6166, ...)')
        p.add_argument('--ccd', help='CCD directory (C0, C1, ...)')
        p.add_argument('--filter')
        p.add_argument('--reason', action='append', help='failure reason, repeatable')
        p.add_argument('--status', help='pending, running, done, failed, skipped')
        p.add_argument('--nights', metavar='YYYYMMDD[-YYYYMMDD]')
        if name == 'report':
            p.add_argument('--by', choices=['year', 'ccd', 'chip', 'night'])
        if name == 'list':
            p.add_argument('--limit', type=int, default=50)
        if name == 'reupload':
            p.add_argument('--limit', type=int, help='at most this many frames')
            p.add_argument('--workers', type=int, default=4,
                           help='parallel DB connections (default 4)')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format='%(asctime)s %(levelname)s: %(message)s')
    setup = configparser.ConfigParser(inline_comment_prefixes=('#',))
    args.setup = args.setup or default_setup()
    if not setup.read(os.path.expanduser(args.setup)):
        sys.exit(f"cannot read {args.setup}")
    if 'reprocess' not in setup:
        setup['reprocess'] = {}
    hosts = setup['reprocess'].get('host', '').replace(',', ' ').split()
    if hosts and _host() not in hosts and args.cmd in ('run', 'retry', 'reupload'):
        sys.exit(f"{args.setup} is the setup of {', '.join(hosts)}, not of {_host()}")

    if args.cmd == 'reupload':
        reupload(setup, args)
        return

    if args.cmd == 'run':
        archives = [Archive(s.split(None, 1)[1], setup[s]) for s in setup.sections()
                    if s.startswith('archive ')]
        if not archives:
            sys.exit(f"{args.setup}: no [archive NAME] section")
        Reprocessor(setup, archives).run()
        return

    state = State(os.path.expanduser(setup['reprocess'].get('state', '~/reprocess/state.sqlite')))
    {'report': report, 'list': list_frames, 'retry': retry}[args.cmd](state, args)


if __name__ == '__main__':
    main()
