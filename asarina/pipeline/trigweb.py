#!/usr/bin/env python3
"""trigweb - the one web tree of every trigger result, served by hog (password protected):

  https://hog.asu.cas.cz/trigger/  =  /storage/home/mates/public_html/trigger/  (TRIGWEB_ROOT)

  index.html             the browser: one row per trigger event, every telescope side by side
  index.json             its catalogue, rebuilt by every add (and by `trigweb catalog`)
  rt/<site>-<target>/    real time, as published while the observation ran
  arch/<site>-<target>/  the final reprocessing (one per trigger, overwritten by a rerun)
     index.html          the trigger page (FRAM-LL: fram-ll-deep.py's, with the deep search)
     obs/<obs>/          trigreport's page of one observation (report/ of the kinseries dir)
     trigweb.json        what trigweb knows: note, kind (and that it wrote index.html)

Usage (on zeus or hog: the home is shared; elsewhere through ssh zeus):
  trigweb.py add [--arch] [--tag kin] [--note TEXT] <obsdir>...   copy <obsdir>/report/ in
  trigweb.py page <rt|arch>/<name>...                             rewrite trigger pages
  trigweb.py catalog                                              index.json + index.html
Only the standard library: it does not depend on the asarina version of the caller.
"""
import argparse, fcntl, glob, html, json, os, re, shutil, subprocess, sys, time

ROOT = os.environ.get('TRIGWEB_ROOT', '/storage/home/mates/public_html/trigger')
KINDS = ('rt', 'arch')
RANK = {'likely': 3, 'candidate': 2, 'nothing': 1, 'none': 0}
SITES = {'d50': 'D50', 'sbt': 'SBT', 'll': 'FRAM-Auger', 'orm': 'FRAM-ORM'}
e = html.escape


def log(msg):
    print(time.strftime('%y-%m-%d %H:%M:%S'), 'trigweb:', msg, flush=True)


def load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def dump(p, obj):
    with open(p + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(p + '.tmp', p)


# ------------------------------------------------------------------ one observation

def obs_summary(rep, oname):
    """The catalogue line of one observation's report.json."""
    r = load(os.path.join(rep, 'report.json'))
    if not r:
        return None
    st = (r.get('steps') or [{}])[-1]
    deep = max((s.get('deep_limit') or 0 for s in r.get('steps') or []), default=0) or None
    steps = r.get('steps') or []
    b = r.get('best') or {}
    mag = None
    if b:
        mag = b.get('mag_last') if b.get('cls') != 'NEW' else None
        mag = mag or b.get('mag_mean') or ((b.get('fit') or {}).get('whole') or {}).get('mag')
    return dict(obs=oname, name=r.get('name'), site=r.get('site'), filter=r.get('filter'),
                object=r.get('object'), status=r.get('status'), step=r.get('step'),
                t_first=min((s.get('t_first') for s in steps if s.get('t_first') is not None), default=None),
                t_last=st.get('t_last'), deep_limit=deep, airmass=st.get('airmass'),
                cls=b.get('cls'), kind=b.get('kind'), mag=round(mag, 2) if mag else None,
                ra=b.get('ra'), dec=b.get('dec'), dist_arcmin=b.get('dist_arcmin'),
                dist_box=b.get('dist_box'), caution=r.get('caution') or [],
                updated=r.get('updated'), trigger=r.get('trigger'))


def best_obs(obs):
    """The observation that matters most: the highest rating, then the deepest."""
    return max(obs, key=lambda o: (RANK.get(o['status'], 0), o['deep_limit'] or 0))


def trigger_summary(tdir):
    obs = []
    for rep in sorted(glob.glob(os.path.join(tdir, 'obs', '*'))):
        s = obs_summary(rep, os.path.basename(rep))
        if s:
            obs.append(s)
    meta = load(os.path.join(tdir, 'trigweb.json'), {})
    if not obs:
        return stub_summary(tdir, meta)
    ll = load(os.path.join(tdir, 'summary.json'), {})     # fram-ll-deep's, with the deep verdict
    b = best_obs(obs)
    tr = next((o['trigger'] for o in obs if o['trigger']), None) or {}
    name = os.path.basename(tdir)
    return dict(name=name, kind=os.path.basename(os.path.dirname(tdir)),
                site=name.split('-')[0], target=name.split('-', 1)[1],
                event=tr.get('name') or b['object'], t0=tr.get('t0'), ra=tr.get('ra'), dec=tr.get('dec'),
                box=tr.get('errorbox_arcmin'), n_obs=len(obs),
                t_first=min((o['t_first'] for o in obs if o['t_first'] is not None), default=None),
                t_last=max((o['t_last'] for o in obs if o['t_last'] is not None), default=None),
                deep_limit=max((o['deep_limit'] or 0 for o in obs), default=0) or None,
                status=b['status'], cls=b['cls'], mag=b['mag'], dist_arcmin=b['dist_arcmin'],
                dist_box=b['dist_box'], best_obs=b['obs'], filters=sorted({o['filter'] for o in obs if o['filter']}),
                updated=max(o['updated'] or '' for o in obs), verdict=ll.get('verdict'),
                note=meta.get('note'), obs=[{k: o[k] for k in ('obs', 'filter', 'status', 'cls', 'mag', 'step',
                                                               't_first', 't_last', 'deep_limit', 'airmass')} for o in obs])


def why_none(meta):
    """Why a registered trigger has no report, from the rerun driver's done record."""
    pr = meta.get('processing')
    if pr is None:
        return 'not reprocessed yet'
    if pr.get('skipped'):
        return 'not processed: ' + pr['skipped']
    if not pr.get('frames'):
        return 'no frames found in the archive'
    if pr.get('imgproc_ok') == 0:
        return f"no frame calibrated (0 of {pr['frames']})"
    obs = pr.get('obs') or {}
    if not obs and 'imgproc_ok' not in pr:
        return f"no frame calibrated (0 of {pr['frames']})"
    if not obs:
        return f"{pr['frames']} frames, no observation formed"
    ok = pr.get('imgproc_ok')
    if ok is not None and ok < pr['frames']:
        return f"only {ok} of {pr['frames']} frames calibrated: too few for a light-curve step"
    return f"{pr['frames']} frames: too few for a light-curve step"


def stub_summary(tdir, meta):
    """A trigger that was observed but gave no report: it is listed all the same."""
    tr = meta.get('trigger')
    if not tr:
        return None
    name = os.path.basename(tdir)
    pr = meta.get('processing') or {}
    return dict(name=name, kind=os.path.basename(os.path.dirname(tdir)),
                site=name.split('-')[0], target=name.split('-', 1)[1],
                event=tr.get('name'), t0=tr.get('t0'), ra=tr.get('ra'), dec=tr.get('dec'),
                box=tr.get('errorbox_arcmin'), n_obs=len(pr.get('obs') or {}), t_first=None, t_last=None,
                deep_limit=None, status='none', reason=why_none(meta), cls=None, mag=None,
                dist_arcmin=None, dist_box=None, best_obs=None, filters=[], updated=None,
                verdict=None, note=meta.get('note'), obs=[])


SITE_OF = {'D50': 'd50', 'SBT': 'sbt', 'FRAM-ORM': 'orm', 'FRAM-Auger': 'll'}
DONE_PREFIX = {'d50': 'd50-', 'sbt': 'sbt-', 'orm': 'fram-orm-', 'll': '*-'}


def skipped_in(logs):
    """target -> why the rerun driver skipped it (its 'no frames of ...' log lines)."""
    out, ok = {}, {}
    for lf in logs or []:
        for ln in open(lf, errors='replace'):
            m = re.search(r'(?:\d{8}-)?(\d+): no frames of \S+ (.*)$', ln)
            if m:
                out[m.group(1)] = f"no {m.group(2).strip()} frames (outside this run's scope)"
            m = re.search(r'(?:\d{8}-)?(\d+)(?: \(.*\))?: (\d+) frames, imgproc ok (\d+)', ln)
            if m:
                ok[m.group(1)] = int(m.group(3))
    return out, ok


def register(trigfile, kind, done_dir=None, only=None, sites=None, note=None, logs=None):
    """Every trigger of a rerun's list (grbinfo cache lines: SITE TARGET T0 RA DEC BOX_DEG TYPE NAME)
    gets its directory, so that one without any result is listed too."""
    out, (skipped, calibrated) = [], skipped_in(logs)
    for ln in open(trigfile):
        f = ln.split(None, 7)
        if len(f) < 8 or f[0] not in SITE_OF:
            continue
        site, tgt = SITE_OF[f[0]], f[1]
        if (sites and site not in sites) or (only is not None and tgt not in only):
            continue
        tdir = os.path.join(ROOT, kind, f'{site}-{tgt}')
        os.makedirs(tdir, exist_ok=True)
        meta = load(os.path.join(tdir, 'trigweb.json'), {})
        try:
            box = round(float(f[5]) * 60, 2)
        except ValueError:
            box = None
        meta['trigger'] = dict(name=f[7].strip(), t0=f[2], ra=float(f[3]), dec=float(f[4]),
                               errorbox_arcmin=box, type=f[6])
        if done_dir:
            hits = glob.glob(os.path.join(done_dir, DONE_PREFIX[site] + tgt))
            meta['processing'] = load(hits[0]) if hits else None
            if hits and meta['processing'] is None:
                meta['processing'] = {}
            if meta['processing'] is not None and 'imgproc_ok' not in meta['processing'] and tgt in calibrated:
                meta['processing']['imgproc_ok'] = calibrated[tgt]
            if not hits and tgt in skipped:
                meta['processing'] = dict(skipped=skipped[tgt])
        if note is not None and 'note' not in meta:
            meta['note'] = note
        dump(os.path.join(tdir, 'trigweb.json'), meta)
        out.append(tdir)
    return out


# ------------------------------------------------------------------ pages

CSS = """body{font-family:system-ui,sans-serif;margin:16px;max-width:1400px}table{border-collapse:collapse}
td,th{border:1px solid #bbb;padding:3px 6px;font-size:90%;vertical-align:top;text-align:left}
.likely{background:#fcc}.candidate{background:#ffd}.nothing{}.mut{color:#777}
img{max-width:48%;margin:4px}a{color:#05a}
@media (prefers-color-scheme: dark){body{background:#111;color:#ddd}a{color:#8bf}.likely{background:#522}.candidate{background:#442}}"""


def fmt_t(s):
    if s is None:
        return ''
    return f"{s:.0f} s" if s < 600 else (f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h")


def write_page(tdir):
    """The trigger page of a site without its own (fram-ll-deep writes FRAM-LL's)."""
    meta = load(os.path.join(tdir, 'trigweb.json'), {})
    page = os.path.join(tdir, 'index.html')
    if os.path.exists(page) and not meta.get('page'):
        return                         # not ours
    t = trigger_summary(tdir)
    if not t:
        return
    if t['status'] == 'none':
        rows_html = f"<p><b>No result:</b> {e(t['reason'])}.</p>"
    else:
        rows_html = None
    kind = 'real time' if t['kind'] == 'rt' else 'final reprocessing'
    other = os.path.join(ROOT, 'arch' if t['kind'] == 'rt' else 'rt', t['name'])
    rows, imgs = [], []
    # a mosaic (SBT ojitos_adaptive, LL grb_losleones): one observation per tile, <obs>@<dRA><dDec>
    # (deg on the sky from the centre pointing, kinseries.tile_of); the tiles without a report
    # (too few frames for a step, or every step failed) are listed from the rerun's done record
    done_obs = ((meta.get('processing') or {}).get('obs') or {})
    base = lambda name: re.sub(r'\.[a-z]+$', '', name)     # without trigweb's tag (.kin)
    shown = {base(o['obs']) for o in t['obs']}
    missing = {k: v for k, v in done_obs.items() if k not in shown}
    mosaic = any('@' in k for k in shown | set(missing))
    tile = lambda name: (base(name).split('@', 1)[1] if '@' in name else 'centre')
    fsuffix = lambda name: base(name).split('@')[0].rsplit('-', 1)[-1]
    fname = {fsuffix(o['obs']): o['filter'] for o in t['obs'] if o['filter']}
    tile_th = '<th>pointing</th>' if mosaic else ''
    tile_td = lambda name: f"<td>{e(tile(name))}</td>" if mosaic else ''
    order = (lambda o: (o['filter'] or '', tile(o['obs']) != 'centre', tile(o['obs']))) if mosaic else \
        (lambda o: (o['t_first'] is None, o['t_first'] or 0))
    for o in sorted(t['obs'], key=order):
        rows.append(f"<tr class='{e(o['status'] or '')}'><td><a href='obs/{e(o['obs'])}/'>{e(o['obs'])}</a></td>"
                    f"{tile_td(o['obs'])}<td>{e(o['filter'] or '')}</td><td>{fmt_t(o['t_first'])} &hellip; {fmt_t(o['t_last'])}</td>"
                    f"<td>{o['step']}</td><td>{o['deep_limit'] or ''}</td><td>{o['airmass'] or ''}</td>"
                    f"<td>{e(o['status'] or '')}</td><td>{e(o['cls'] or '')} {o['mag'] or ''}</td></tr>")
    for k in sorted(missing, key=lambda k: (fname.get(fsuffix(k), fsuffix(k)), tile(k) != 'centre', tile(k))):
        v = missing[k] or {}
        n = v.get('frames')
        why = (f"{n} frame{'s' if n != 1 else ''}: " if n else '') + \
            ('every step failed' if v.get('failed') and not v.get('done') else 'too few for a step')
        rows.append(f"<tr class='mut'><td>{e(k)}</td>{tile_td(k)}<td>{e(fname.get(fsuffix(k), fsuffix(k)))}</td>"
                    f"<td colspan='6'>no report: {e(why)}</td></tr>")
    for o in sorted(t['obs'], key=order):
        for im in ('lc.png', 'chart.png'):
            if os.path.exists(os.path.join(tdir, 'obs', o['obs'], im)):
                imgs.append(f"<a href='obs/{e(o['obs'])}/'><img src='obs/{e(o['obs'])}/{im}' alt='{e(o['obs'])} {im}'></a>")
    pos = f"{t['ra']:.4f} {t['dec']:+.4f}, box {t['box']}&prime;" if t['ra'] is not None else ''
    body = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{e(t['name'])} {e(t['event'] or '')}</title><style>{CSS}</style></head><body>
<p><a href="../../">all triggers</a>{f" &middot; <a href='../../{'arch' if t['kind'] == 'rt' else 'rt'}/{e(t['name'])}/'>the {'final reprocessing' if t['kind'] == 'rt' else 'real-time page'}</a>" if os.path.isdir(other) else ''}</p>
<h1>{e(SITES.get(t['site'], t['site']))} {e(t['target'])}: {e(t['event'] or '')}</h1>
<p>{kind}. T0 {e(t['t0'] or '?')} UT, {pos}.{(' ' + e(t['note'])) if t['note'] else ''}</p>
{rows_html or f'''<table><tr><th>observation</th>{tile_th}<th>filter</th><th>after T0</th><th>step</th><th>deep limit</th><th>airmass</th><th>rating</th><th>best</th></tr>
{''.join(rows)}</table>'''}
<p>{''.join(imgs)}</p>
<p class="mut">trigweb, {time.strftime('%Y-%m-%d %H:%M')} UT</p></body></html>"""
    with open(page + '.tmp', 'w') as f:
        f.write(body)
    os.replace(page + '.tmp', page)
    meta['page'] = True
    dump(os.path.join(tdir, 'trigweb.json'), meta)


# ------------------------------------------------------------------ catalogue

def events(trigs):
    """Group the telescopes' triggers into events: the same T0 within 2 min (else the name)."""
    def t0s(t):
        try:
            return time.mktime(time.strptime(t['t0'][:19], '%Y-%m-%dT%H:%M:%S'))
        except (TypeError, ValueError):
            return None
    out = []
    for t in sorted(trigs, key=lambda t: (t0s(t) is None, t0s(t) or 0)):
        s = t0s(t)
        ev = None
        for x in out[-40:]:
            if s is not None and x['_t0'] is not None and abs(x['_t0'] - s) < 120:
                ev = x
                break
            if s is None and x['event'] == t['event']:
                ev = x
                break
        if ev is None:
            ev = dict(_t0=s, t0=t['t0'], event=t['event'], ra=t['ra'], dec=t['dec'], box=t['box'], entries=[])
            out.append(ev)
        ev['entries'].append(t)
    for x in out:
        del x['_t0']
        x['status'] = max((t['status'] for t in x['entries']), key=lambda s: RANK.get(s, 0))
    out.sort(key=lambda x: x['t0'] or '', reverse=True)
    return out


def evidence_pages():
    """trigev's event pages (ev/<slug>/event.json): T0, name and per kind the real-and-new count."""
    out = []
    for p in glob.glob(os.path.join(ROOT, 'ev', '*', 'event.json')):
        m = load(p)
        if not m:
            continue
        d = os.path.dirname(p)
        pages = {}
        for k in m.get('pages') or {}:
            s = load(os.path.join(d, k, 'summary.json'), {})
            pages[k] = dict(href=f"ev/{m['slug']}/{k}/", n_cand=s.get('n_cand'), built=s.get('built'),
                            real_new=[x['id'] for x in s.get('real_new') or []])
        if pages:
            out.append(dict(slug=m['slug'], t0=m.get('t0'), name=m.get('name'), pages=pages))
    return out


def attach_evidence(evs):
    """Each browser event gets the evidence page of its T0 (within 2 min) or its name."""
    def t0s(t):
        try:
            return time.mktime(time.strptime(t[:19], '%Y-%m-%dT%H:%M:%S'))
        except (TypeError, ValueError):
            return None
    for e in evidence_pages():
        s = t0s(e['t0'])
        hit = None
        for x in evs:
            xs = t0s(x['t0'])
            if (s is not None and xs is not None and abs(xs - s) < 120) or (s is None and x['event'] == e['name']):
                hit = x
                break
        if hit is not None:
            hit['evidence'] = e['pages']


def notify():
    """Telegram for the real-time results changed since the last catalogue (trigreport scan-web:
    its rules, one state per trigger; arch/ never).  TRIGWEB_NOTIFY=0: not."""
    if os.environ.get('TRIGWEB_NOTIFY', '1') == '0':
        return
    r = subprocess.run([sys.executable, '-m', 'asarina.pipeline.trigreport', 'scan-web', ROOT],
                       cwd='/tmp', capture_output=True, text=True, timeout=300)
    if r.returncode or r.stderr.strip():
        log(f"notify: {(r.stderr or r.stdout).strip()[-300:]}")


def catalog():
    trigs = []
    for kind in KINDS:
        for tdir in sorted(glob.glob(os.path.join(ROOT, kind, '*-*'))):
            if os.path.isdir(tdir):
                t = trigger_summary(tdir)
                if t:
                    trigs.append(t)
    evs = events(trigs)
    attach_evidence(evs)
    dump(os.path.join(ROOT, 'index.json'), dict(updated=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()),
                                                sites=SITES, events=evs))
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trigweb.html')
    dst = os.path.join(ROOT, 'index.html')
    if os.path.exists(src) and (not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst)):
        shutil.copy(src, dst + '.tmp')
        os.chmod(dst + '.tmp', 0o644)
        os.replace(dst + '.tmp', dst)
    notify()
    for kind in KINDS:     # rt/ and arch/ themselves: to the browser, filtered
        d = os.path.join(ROOT, kind)
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, 'index.html')):
            with open(os.path.join(d, 'index.html'), 'w') as f:
                f.write(f'<!doctype html><meta http-equiv="refresh" content="0; url=../#kinds={kind}&rate=0">'
                        f'<a href="../#kinds={kind}&rate=0">all triggers</a>')
    return len(trigs)


# ------------------------------------------------------------------ add

def add(obsdir, kind, tag=None, note=None):
    rep = os.path.join(obsdir.rstrip('/'), 'report')
    r = load(os.path.join(rep, 'report.json'))
    if not r:
        log(f"{obsdir}: no report.json")
        return None
    oname = os.path.basename(obsdir.rstrip('/')) + (f'.{tag}' if tag else '')
    tdir = os.path.join(ROOT, kind, r['name'])
    dest = os.path.join(tdir, 'obs', oname)
    os.makedirs(dest, exist_ok=True)
    subprocess.run(['rsync', '-rLt', '--delete', '--chmod=Fa+r,Da+rx', rep + '/', dest + '/'], check=True)
    if note is not None:
        meta = load(os.path.join(tdir, 'trigweb.json'), {})
        meta['note'] = note
        dump(os.path.join(tdir, 'trigweb.json'), meta)
    return tdir


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('add')
    a.add_argument('--arch', action='store_true', help='the final reprocessing (default: real time)')
    a.add_argument('--tag', help='appended to the observation name (e.g. kin: D50 kinetic mode)')
    a.add_argument('--note', help="a line for the trigger page (e.g. the code version of a rerun)")
    a.add_argument('--no-catalog', action='store_true')
    a.add_argument('obs', nargs='+')
    p = sub.add_parser('page')
    p.add_argument('tdirs', nargs='+')
    g = sub.add_parser('register', help="list every trigger of a rerun, results or not")
    g.add_argument('--arch', action='store_true')
    g.add_argument('--done', help="the driver's done/ dir: why a trigger gave nothing")
    g.add_argument('--only', help='a file of target ids (first field): only these')
    g.add_argument('--site', action='append', help='d50, sbt, orm, ll (default all in the file)')
    g.add_argument('--note')
    g.add_argument('--log', action='append', help="the driver's log: the reason a trigger was skipped")
    g.add_argument('triggers')
    sub.add_parser('catalog')
    args = ap.parse_args(argv)
    os.makedirs(ROOT, exist_ok=True)
    lock = open(os.path.join(ROOT, '.trigweb.lock'), 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if args.cmd == 'add':
        done = set()
        for o in args.obs:
            t = add(o, 'arch' if args.arch else 'rt', args.tag, args.note)
            if t:
                done.add(t)
        for t in sorted(done):
            write_page(t)
        if not args.no_catalog:
            log(f"{len(done)} trigger(s) updated, {catalog()} in the catalogue")
    elif args.cmd == 'register':
        only = None
        if args.only:
            only = {ln.split('|')[0].split()[0] for ln in open(args.only) if ln.strip() and ln.split('|')[0].strip().isdigit()}
        ts = register(args.triggers, 'arch' if args.arch else 'rt', args.done, only, args.site, args.note, args.log)
        for t in ts:
            write_page(t)
        log(f"{len(ts)} trigger(s) registered, {catalog()} in the catalogue")
    elif args.cmd == 'page':
        for t in args.tdirs:
            write_page(t if os.path.isabs(t) else os.path.join(ROOT, t))
    else:
        log(f"{catalog()} triggers in the catalogue")


if __name__ == '__main__':
    main(sys.argv[1:])
