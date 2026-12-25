#!/usr/bin/env python3
"""trigev - one evidence page per trigger event, every telescope's observations together, in hog's
trigger tree (asarina.pipeline.evidence; trigweb's browser links it from the event's row):

  <TRIGWEB_ROOT>/ev/<slug>/<rt|arch>/    the evidence pages (index.html, candNN.html, evidence.json)
  <TRIGWEB_ROOT>/ev/<slug>/event.json    the event: T0, name, position, its observations by kind
  ~/proc/trigev/                         the work: obs.json (where every observation is), queue/, logs

  slug: T0 as yyyymmdd-hhmmss (UTC); an observation without a T0 joins the event of its name.
  rt: the real-time observations, arch: the final reprocessing (as trigweb's rt/ and arch/).

Every observation directory under the roots counts (ROOTS, or TRIGEV_ROOTS: kind:glob,...): the
sites' real-time and rerun roots on zeus, D50 and SBT pushed there from their own machines.

Usage:
  trigev.py update <obsdir>...     an observation changed (a step hook): its event queued, the
                                   worker started unless one runs (it works until the queue is empty)
  trigev.py build <slug> <kind>    build one now (in this process)
  trigev.py all [--kind K] [--since YYYY] [--force] [-j N]   every event whose inputs changed
  trigev.py list [--since YYYY]    the events and their observations
  trigev.py work                   the worker on what is queued (zeus's @reboot: a queue a reboot cut)
"""
import argparse, fcntl, glob, json, os, re, shutil, subprocess, sys, time

HOME = os.path.expanduser('~')
WEB = os.environ.get('TRIGWEB_ROOT', '/storage/home/mates/public_html/trigger')
WORK = os.environ.get('TRIGEV_WORK', os.path.join(HOME, 'proc', 'trigev'))
ROOTS = [('rt', '~/proc/*/kin/obs/*'), ('rt', '~/fram-ll/kin/obs/*'),
         ('arch', '~/proc/*/arch/*/kin/obs/*'), ('arch', '~/fram-ll/arch/kin/obs/*')]
TRIGLISTS = ['~/proc/*/triggers*.dat', '~/proc/*/arch/triggers*.dat', '~/fram-ll/triggers*.dat']
SAME_T0 = 120
MEM_GB = float(os.environ.get('TRIGEV_MEM_GB', 6))   # one build's address space: fail, not swamp zeus
                                                     # (12-23: a 12-observation SBT mosaic, zeus rebooted)          # s: the telescopes' triggers of one event (as trigweb's events)
KINDS = ('rt', 'arch')
TRIGWEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trigweb.py')


def log(msg):
    print(time.strftime('%y-%m-%d %H:%M:%S'), 'trigev:', msg, flush=True)


def load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def dump(p, obj):
    tmp = f'{p}.{os.getpid()}.tmp'      # parallel builds rescan at once
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, p)


def roots():
    env = os.environ.get('TRIGEV_ROOTS')
    if env:
        return [tuple(x.split(':', 1)) for x in env.split(',') if ':' in x]
    return ROOTS


def t0s(t):
    try:
        return time.mktime(time.strptime(t[:19], '%Y-%m-%dT%H:%M:%S')) - time.timezone
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ where the observations are

def triglists():
    """(site, target) -> trigger, from the rerun drivers' lists (SITE TARGET T0 RA DEC BOX° TYPE NAME):
    a rerun's report may lack the trigger (ORM, LL before the trigger cache)."""
    out = {}
    for pat in TRIGLISTS:
        for p in sorted(glob.glob(os.path.expanduser(pat))):
            try:
                lines = open(p).read().splitlines()
            except OSError:
                continue
            for ln in lines:
                f = ln.split(None, 7)
                if len(f) < 8 or not f[1].isdigit():
                    continue
                try:
                    out[(f[0], int(f[1]))] = dict(name=f[7], t0=f[2], ra=float(f[3]), dec=float(f[4]),
                                                  errorbox_arcmin=round(float(f[5]) * 60, 2), type=f[6])
                except ValueError:
                    continue
    return out


def scan():
    """Every observation under the roots: kind, site, T0, name (cached by report.json's mtime)."""
    cache = load(os.path.join(WORK, 'obs.json'), {})
    out = {}
    lists = None
    for kind, pat in roots():
        for d in glob.glob(os.path.expanduser(pat)):
            rp = os.path.join(d, 'report', 'report.json')
            try:
                mt = os.path.getmtime(rp)
            except OSError:
                continue
            c = cache.get(d)
            if c and c.get('mtime') == mt and c.get('kind') == kind:
                out[d] = c
                continue
            r = load(rp, {})
            tr = r.get('trigger') or {}
            if not tr.get('t0'):
                if lists is None:
                    lists = triglists()
                try:
                    tr = lists.get((r.get('site'), int(r.get('target')))) or {}
                except (TypeError, ValueError):
                    tr = {}
            if not tr.get('t0') and r.get('name'):     # trigweb's page of it knows (LL after the lists)
                for k in KINDS:
                    tr = (load(os.path.join(WEB, k, r['name'], 'trigweb.json'), {}) or {}).get('trigger') or {}
                    if tr.get('t0'):
                        break
            out[d] = dict(kind=kind, mtime=mt, site=r.get('site'), name=r.get('name'), status=r.get('status'),
                          object=r.get('object'), trigger=tr or None, t0=tr.get('t0'),
                          event=tr.get('name') or r.get('object'))
    os.makedirs(WORK, exist_ok=True)
    dump(os.path.join(WORK, 'obs.json'), out)
    return out


def slug_of(t0, name):
    s = t0s(t0) if t0 else None
    if s is not None:
        return time.strftime('%Y%m%d-%H%M%S', time.gmtime(s))
    return 'x-' + re.sub(r'[^A-Za-z0-9.]+', '_', name or 'unknown')[:60]


def events(obs):
    """Group the observations into events: T0 within SAME_T0, else the same trigger name."""
    with_t0 = sorted((d for d, o in obs.items() if t0s(o.get('t0'))), key=lambda d: t0s(obs[d]['t0']))
    evs = []
    for d in with_t0:
        s = t0s(obs[d]['t0'])
        if evs and s - evs[-1]['_last'] < SAME_T0:
            ev = evs[-1]
        else:
            ev = dict(_first=s, _last=s, t0=obs[d]['t0'], trigger=obs[d]['trigger'], names=set(), obs=[])
            evs.append(ev)
        ev['_last'] = s
        ev['obs'].append(d)
        ev['names'].add(obs[d]['event'])
    for d, o in obs.items():           # no T0 (a rerun's report without the trigger): by its name
        if t0s(o.get('t0')):
            continue
        ev = next((e for e in evs if o['event'] and o['event'] in e['names']), None)
        if ev is None:
            ev = next((e for e in evs if e.get('t0') is None and o['event'] in e['names']), None)
        if ev is None:
            ev = dict(_first=None, _last=None, t0=None, trigger=None, names={o['event']}, obs=[])
            evs.append(ev)
        ev['obs'].append(d)
    out = {}
    for ev in evs:
        if ev['t0'] is None:           # no T0 and no event of its name: not a trigger (A Cyg)
            continue
        name = (ev['trigger'] or {}).get('name') or sorted(n for n in ev['names'] if n)[0] if any(ev['names']) else None
        slug = slug_of(ev['t0'], name)
        byk = {}
        for d in ev['obs']:
            byk.setdefault(obs[d]['kind'], []).append(d)
        for k, ds in byk.items():      # one observation per (telescope, observation id): a copy (from-d)
            seen = {}                  # counts once, its newest report
            for d in sorted(ds, key=lambda d: -obs[d]['mtime']):
                seen.setdefault((obs[d]['site'], os.path.basename(d)), d)
            byk[k] = sorted(seen.values(), key=lambda d: (obs[d]['site'] or '', d))
        out[slug] = dict(slug=slug, t0=ev['t0'], name=name, trigger=ev['trigger'], obs=byk)
    return out


# ------------------------------------------------------------------ one event's page

def inputs(dirs):
    """What a page was built from: each observation's report and catalogue state."""
    out = {}
    for d in dirs:
        st = []
        for p in ('report/report.json', 'state.json'):
            try:
                st.append(os.path.getmtime(os.path.join(d, p)))
            except OSError:
                st.append(None)
        st.append(len(glob.glob(os.path.join(d, 'series', '*.json'))))
        out[d] = st
    return out


def trigweb_url(obsdir, kind, obs):
    """The observation's page in trigweb's tree, relative to ev/<slug>/<kind>/."""
    name = (obs.get(obsdir) or {}).get('name')
    if not name:
        return None
    o = os.path.basename(obsdir.rstrip('/'))
    if not os.path.isdir(os.path.join(WEB, kind, name)):
        return None
    sub = f'obs/{o}/' if os.path.isdir(os.path.join(WEB, kind, name, 'obs', o)) else ''
    return f'../../../{kind}/{name}/{sub}'


def build(ev, kind, obs):
    """Build ev's kind page into a fresh directory, then swap it in (the old one stays on failure)."""
    from asarina.pipeline import evidence
    dirs = ev['obs'].get(kind) or []
    if not dirs:
        return None
    edir = os.path.join(WEB, 'ev', ev['slug'])
    os.makedirs(edir, exist_ok=True)
    new, out, old = (os.path.join(edir, x) for x in (f'.{kind}.new', kind, f'.{kind}.old'))
    shutil.rmtree(new, ignore_errors=True)
    t = time.time()
    by_label = {}
    items = evidence.build(dirs, new, link=lambda o: trigweb_url(o.path, kind, obs))
    both = sorted((it for it in items if it['real'] > 0 and it['new'] > 0), key=lambda i: -i['score'])
    summ = dict(kind=kind, built=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), seconds=round(time.time() - t),
                obs=dirs, inputs=inputs(dirs), n_cand=len(items),
                real_new=[dict(id=it['n'], ra=round(it['c']['ra'], 5), dec=round(it['c']['dec'], 5),
                               real=it['real'], new=it['new'], dist_box=it['c'].get('dist_box')) for it in both])
    dump(os.path.join(new, 'summary.json'), summ)
    subprocess.run(['chmod', '-R', 'a+rX', new])
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(out):
        os.rename(out, old)
    os.rename(new, out)
    shutil.rmtree(old, ignore_errors=True)
    write_event(ev, obs)
    return summ


def write_event(ev, obs):
    edir = os.path.join(WEB, 'ev', ev['slug'])
    os.makedirs(edir, exist_ok=True)
    meta = dict(slug=ev['slug'], t0=ev['t0'], name=ev['name'], trigger=ev['trigger'],
                obs={k: [dict(dir=d, site=obs[d]['site'], name=obs[d]['name'], status=obs[d]['status'])
                         for d in ds] for k, ds in ev['obs'].items()},
                pages={k: load(os.path.join(edir, k, 'summary.json'), {}).get('built') for k in KINDS
                       if os.path.exists(os.path.join(edir, k, 'index.html'))})
    dump(os.path.join(edir, 'event.json'), meta)
    os.chmod(os.path.join(edir, 'event.json'), 0o644)
    with open(os.path.join(edir, 'index.html'), 'w') as f:      # to the final page, else the real-time one
        k = 'arch' if 'arch' in meta['pages'] else 'rt' if 'rt' in meta['pages'] else None
        f.write(f'<!doctype html><meta http-equiv="refresh" content="0; url={k}/">' if k else 'no page yet')


def stale(ev, kind):
    s = load(os.path.join(WEB, 'ev', ev['slug'], kind, 'summary.json'))
    return not s or s.get('inputs') != inputs(ev['obs'].get(kind) or [])


def build_locked(slug, kind, force=False):
    """Build one page under the event's lock (the worker, a batch and a hand run never collide)."""
    obs = scan()
    evs = events(obs)
    ev = evs.get(slug)
    if not ev or not ev['obs'].get(kind):
        log(f'{slug} {kind}: no such event or no {kind} observations')
        return 1
    os.makedirs(os.path.join(WORK, 'locks'), exist_ok=True)
    with open(os.path.join(WORK, 'locks', f'{slug}.{kind}'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not force and not stale(ev, kind):
            log(f'{slug} {kind}: up to date')
            return 0
        log(f"{slug} {kind}: {ev['name']}, {len(ev['obs'][kind])} observations")
        s = build(ev, kind, obs)
        log(f"{slug} {kind}: {s['n_cand']} candidates, real and new {[x['id'] for x in s['real_new']]}, {s['seconds']} s")
    return 0


def run_one(slug, kind, force=False):
    """In a child process: matplotlib and the catalogues do not pile up over many events."""
    logp = os.path.join(WORK, 'log', f'{slug}.{kind}.log')
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    cmd = ['nice', '-n', '10', sys.executable, '-m', 'asarina.pipeline.trigev', 'build', slug, kind] + (['--force'] if force else [])
    with open(logp, 'w') as f:
        def cap():
            import resource
            lim = int(MEM_GB * 2**30)
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd='/tmp', preexec_fn=cap,  # one thread each
                           env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    if r.returncode:
        log(f'{slug} {kind}: failed ({r.returncode}), see {logp}')
    return r.returncode


def catalog():
    subprocess.run([sys.executable, TRIGWEB, 'catalog'], cwd='/tmp')


# ------------------------------------------------------------------ queue and worker

def queue_dir():
    q = os.path.join(WORK, 'queue')
    os.makedirs(q, exist_ok=True)
    return q


def update(dirs):
    obs = scan()
    evs = events(obs)
    where = {os.path.realpath(d): (slug, k) for slug, ev in evs.items() for k, ds in ev['obs'].items() for d in ds}
    for d in dirs:
        d = os.path.abspath(d.rstrip('/'))
        hit = where.get(os.path.realpath(d))     # /home/mates is /storage/home/mates on zeus
        if not hit:
            log(f'{d}: not under the roots or no report yet')
            continue
        open(os.path.join(queue_dir(), f'{hit[0]}.{hit[1]}'), 'w').close()
        log(f'{d}: queued {hit[0]} {hit[1]}')
    worker()


def worker():
    """Work the queue until it is empty; one worker at a time (the others leave it to it)."""
    lk = open(os.path.join(WORK, 'worker.lock'), 'w')
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    while True:
        q = sorted(glob.glob(os.path.join(queue_dir(), '*.*')), key=os.path.getmtime)
        if not q:
            break
        slug, kind = os.path.basename(q[0]).rsplit('.', 1)
        os.unlink(q[0])            # a request arriving while it builds queues it again
        run_one(slug, kind)
        catalog()


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    u = sub.add_parser('update')
    u.add_argument('--background', action='store_true', help='detach (a step hook must not wait)')
    u.add_argument('obs', nargs='+')
    b = sub.add_parser('build')
    b.add_argument('slug')
    b.add_argument('kind', choices=KINDS)
    b.add_argument('--force', action='store_true')
    a = sub.add_parser('all')
    a.add_argument('--kind', choices=KINDS, action='append')
    a.add_argument('--since', default='')
    a.add_argument('--force', action='store_true')
    a.add_argument('-j', type=int, default=1)
    sub.add_parser('work')
    l = sub.add_parser('list')
    l.add_argument('--since', default='')
    args = ap.parse_args(argv)
    os.makedirs(WORK, exist_ok=True)
    if args.cmd == 'update':
        if args.background and os.fork():
            return 0
        if args.background:
            os.setsid()
            logf = open(os.path.join(WORK, 'update.log'), 'a')
            os.dup2(logf.fileno(), 1)
            os.dup2(logf.fileno(), 2)
        update(args.obs)
    elif args.cmd == 'work':
        worker()
    elif args.cmd == 'build':
        return build_locked(args.slug, args.kind, args.force)
    elif args.cmd == 'all':
        evs = events(scan())
        todo = [(s, k) for s, ev in sorted(evs.items(), reverse=True) for k in (args.kind or KINDS)
                if ev['obs'].get(k) and s[:4] >= args.since[:4] and (args.force or stale(ev, k))]
        log(f'{len(todo)} pages to build')
        if args.j > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(args.j) as ex:
                list(ex.map(lambda sk: run_one(*sk, force=args.force), todo))
        else:
            for n, (s, k) in enumerate(todo, 1):
                run_one(s, k, args.force)
                if n % 10 == 0:
                    catalog()
        catalog()
    elif args.cmd == 'list':
        for s, ev in sorted(events(scan()).items(), reverse=True):
            if s[:4] < args.since[:4]:
                continue
            print(s, ev['name'], '|', '; '.join(f"{k}: " + ', '.join(os.path.basename(d) for d in ds)
                                               for k, ds in sorted(ev['obs'].items())))
    return 0


if __name__ == '__main__':
    sys.exit(main())
