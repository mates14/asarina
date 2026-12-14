#!/usr/bin/env python3
"""trig-deep - the deep transient search and the pages of a site's real-time trigger chain, on
zeus (any site: FRAM LL, FRAM-ORM, ...; it was fram-ll-deep.py).

The telescope's uploader (trig-upload) ships every trigger frame here, trig-frame calibrates
and queues it for kinseries (ROOT/kin), and kinseries' step hook (ROOT/kin/step-hook) calls this
after each light-curve step.  It runs pyrt-deepfield on the newest finished step of the
observation, with the full ATLAS-RefCat2 (to ~20 mag), Gaia and Legacy Survey as known objects,
and publishes:

  ROOT/index.html                          every trigger, one line each (not published)
  ROOT/trigger/<site>-<target>/index.html  the one page of the trigger: every observation, earliest
                                           first, with the deep verdict, the quick rating, light
                                           curve and chart, and at the end every deep-search step
  ROOT/trigger/<site>-<target>/obs/<obs>   a link to that observation's quick page (<obs>/report/)
  ROOT/trigger/<site>-<target>/deep/       deepfield's output per observation and step
  ... -> WEB/<site>-<target>/ and WEB/<site>.html (hog's trigger tree: rt/ for the live root,
         arch/ for ROOT/arch, the final reprocessing), and trigweb's catalogue

  trig-deep.py --root ROOT <obsdir|obsname>  that observation, now (waits for a running one)
  trig-deep.py --root ROOT --triggers        only merge the telescope's trigger records (trig-frame)
  trig-deep.py --root ROOT --pages           only rebuild obs/<obs>/ and index.html of every trigger
Without an observation, a sweep over all of them (catch-up by hand): only steps older than
obs/.synced are taken there.  Log: ROOT/deep.log.

Site settings: ROOT/etc/trigrt.conf (an archive root ROOT/arch takes its parent's), KEY=VALUE:
  SITE   the page prefix (ll, orm)        TEL    the telescope of its trigger records (FRAM-ORM)
  TITLE  the site's name on the pages     SRC    an asarina copy to import (empty: the installed)
  WEB    the live root's web directory (default ~/public_html/trigger/rt; the archive's: .../arch)
Environment: TRIGRT_ROOT (or FRAM_LL_ROOT) instead of --root, TRIGRT_WEB, TRIGRT_PUBLISH=0 (no web copy).
"""
import fcntl, glob, html, json, os, re, subprocess, sys, time



def _args(argv):
    root = os.environ.get('TRIGRT_ROOT') or os.environ.get('FRAM_LL_ROOT') or '/storage/home/mates/fram-ll'
    if argv[:1] == ['--root']:
        root, argv = argv[1], argv[2:]
    return os.path.realpath(root), argv


def _conf(root):
    """ROOT/etc/trigrt.conf (or, for an archive root ROOT/arch, its parent's): KEY=VALUE lines."""
    for p in (os.path.join(root, 'etc', 'trigrt.conf'), os.path.join(os.path.dirname(root), 'etc', 'trigrt.conf')):
        if os.path.exists(p):
            c = {}
            for ln in open(p):
                m = re.match(r'\s*([A-Z_]+)=(.*)$', ln)
                if m:
                    v = m.group(2).split(' #')[0].strip()
                    c[m.group(1)] = v[1:-1] if len(v) > 1 and v[0] == v[-1] and v[0] in '"\'' else v
            return c
    # FRAM LL before trigrt.conf
    return dict(SITE='ll', TEL='FRAM-Auger', TITLE='FRAM Los Leones', SRC=os.path.join(root, 'src-asarina'))


ROOT, ARGV = _args(sys.argv[1:])
CONF = _conf(ROOT)
SITE = CONF.get('SITE', 'll')
TEL = CONF.get('TEL', 'FRAM-Auger')
TITLE = CONF.get('TITLE', SITE)
OBS = os.path.join(ROOT, 'obs')          # shipped kinseries observations (FRAM LL's first chain, reprocessed ones)
KIN_OBS = os.path.join(ROOT, 'kin', 'obs')   # kinseries run on zeus itself (trig-frame)
OUT = os.path.join(ROOT, 'trigger')
# publishing: the web directory hog's Apache serves (https://hog.asu.cas.cz/trigger/, the home
# is shared, so a local copy): only for a site's real roots - the real-time one (WEB, rt/) and
# the archive reprocessing (ROOT/arch -> arch/); a test root (no trigrt.conf of its own or its
# parent's archive) gets none.  Apache follows no link out of public_html (access is checked on
# the target), so the pages are copied.
_HAS_CONF = os.path.exists(os.path.join(ROOT, 'etc', 'trigrt.conf'))
_WEB_RT = CONF.get('WEB') or '/storage/home/mates/public_html/trigger/rt'
_ARCH = os.path.basename(ROOT) == 'arch' and os.path.exists(os.path.join(os.path.dirname(ROOT), 'etc', 'trigrt.conf'))
_LL_LIVE = os.path.realpath('/storage/home/mates/fram-ll')      # FRAM LL before trigrt.conf
if ROOT == _LL_LIVE:
    _HAS_CONF = True
elif ROOT == os.path.join(_LL_LIVE, 'arch'):
    _ARCH = True
WEB = (os.environ.get('TRIGRT_WEB') or os.environ.get('FRAM_LL_WEB')
       or (os.path.join(os.path.dirname(_WEB_RT), 'arch') if _ARCH else _WEB_RT if _HAS_CONF else None))
ARCHIVE = WEB is not None and WEB.endswith('/arch')
PUBLISH = (os.environ.get('TRIGRT_PUBLISH') or os.environ.get('FRAM_LL_PUBLISH', '1')) != '0'   # the web copy of a live run
TIMEOUT = 900
TRIGWEB = '/storage/home/mates/asarina/asarina/pipeline/trigweb.py'   # the catalogue of hog's trigger tree
N_CUT = 8         # deep objects in the cutout sheet
if CONF.get('SRC'):
    sys.path.insert(0, CONF['SRC'])   # trigreport.plot_cutouts from the site's asarina


def log(msg):
    print(time.strftime('%y-%m-%d %H:%M:%S'), msg, flush=True)


def merge_triggers():
    """TEL lines of the telescope's grbinfo cache into ours (zeus cannot ask its database)."""
    src = os.path.join(ROOT, f'triggers-{SITE}.dat')
    dst = os.path.expanduser('~/.config/pyrt/triggers.dat')
    if not os.path.exists(src):
        return
    have = set()
    if os.path.exists(dst):
        with open(dst) as f:
            have = {ln.strip() for ln in f}
    new = []
    with open(src) as f:
        for ln in f:
            if ln.startswith(TEL + ' ') and ln.strip() not in have:
                new.append(ln.strip())
    if new:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, 'a') as f:
            f.write(''.join(x + '\n' for x in new))
        log(f"triggers: {len(new)} new from the telescope")


def finished_steps(obs, synced):
    """Step dirs whose kinseries step and flare search are complete and fully shipped."""
    out = []
    for d in sorted(glob.glob(os.path.join(obs, 'step[0-9][0-9]'))):
        sj = os.path.join(d, 'step.json')
        need = [sj, os.path.join(d, 'flares.txt'), os.path.join(d, 'deep.fits')]
        if not all(os.path.exists(p) for p in need) or not glob.glob(os.path.join(d, '*-deep*.ecsv')):
            continue
        if max(os.path.getmtime(p) for p in need) >= synced:
            continue
        out.append(d)
    return out


def obs_target(obs):
    for p in glob.glob(os.path.join(obs, 'series', '*.json')):
        try:
            return str(json.load(open(p)).get('target'))
        except (OSError, ValueError):
            pass
    return None


def run_deepfield(obs, step, outdir):
    os.makedirs(outdir, exist_ok=True)
    sj = json.load(open(os.path.join(step, 'step.json')))
    frames = [p for p in (os.path.join(obs, 'frames', s + '.fits') for s in sj.get('frames', [])) if os.path.exists(p)]
    deep = sorted(glob.glob(os.path.join(step, '*-deep*.ecsv')))[0]
    cmd = [sys.executable, '-m', 'pyrt.cli.deepfield', deep, '--image', os.path.join(step, 'deep.fits'),
           '--known', os.path.join(os.path.dirname(outdir), 'deepfield-known.ecsv'),
           '-o', os.path.join(outdir, 'deepfield.ecsv')]
    if frames:
        cmd += ['--frames'] + frames
    t = time.time()
    try:
        r = subprocess.run(cmd, cwd=outdir, capture_output=True, text=True, timeout=TIMEOUT)
        text, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        text, rc = (e.stdout or '') if isinstance(e.stdout, str) else '', 'timeout'
    with open(os.path.join(outdir, 'deepfield.txt'), 'w') as f:
        f.write(text)
    verdict = next((ln.strip() for ln in text.splitlines() if ln.startswith('VERDICT')), f'no verdict (rc {rc})')
    info = dict(step=os.path.basename(step), frames=len(sj.get('frames', [])), frames_checked=len(frames),
                bin_seconds=sj.get('bin_seconds'), deep_limit=sj.get('deep_limit'), verdict=verdict, rc=rc,
                seconds=round(time.time() - t, 1), done=time.strftime('%Y-%m-%d %H:%M:%S UT', time.gmtime()))
    with open(os.path.join(outdir, 'done.json'), 'w') as f:
        json.dump(info, f, indent=1)
    log(f"{os.path.basename(obs)} {info['step']}: {verdict} ({info['seconds']} s, rc {rc})")
    deep_cutouts(obs, step, outdir)
    return info


def deep_cutouts(obs, step, outdir):
    """outdir/cutouts.png: the trigger position and the deep search's objects (those within two
    error-box radii first, whatever their class, then NEW and VARIABLE, then the rest; N_CUT in
    all), each in the deep image and in single frames across the step - to judge by eye."""
    try:
        import numpy as np
        from astropy.table import Table
        from astropy.time import Time
        from asarina.pipeline.trigreport import plot_cutouts
        t = Table.read(os.path.join(outdir, 'deepfield.ecsv'), format='ascii.ecsv')
        sj = json.load(open(os.path.join(step, 'step.json')))
        frames = [p for p in (os.path.join(obs, 'frames', n + '.fits') for n in sj.get('frames', [])) if os.path.exists(p)]
        trig, t0 = None, None
        try:
            trig = json.load(open(os.path.join(obs, 'report', 'report.json'))).get('trigger')
            t0 = Time(str(trig['t0']).replace(' ', 'T')).jd
        except Exception:
            pass
        db = np.nan_to_num(np.asarray(t['DIST_BOX'], float), nan=99.0) if len(t) else []
        rank = sorted(range(len(t)), key=lambda i: (db[i] > 2, str(t['CLASS'][i]) not in ('NEW', 'VARIABLE'), i))
        items = [('trigger', trig['ra'], trig['dec'])] if trig and trig.get('ra') is not None else []
        items += [(f"{t['CLASS'][i]} {t['MAG'][i]:.1f} {t['DIST'][i]:.1f}'", float(t['RA'][i]), float(t['DEC'][i]))
                  for i in rank[:N_CUT]]
        return plot_cutouts(items, os.path.join(step, 'deep.fits'), frames, os.path.join(outdir, 'cutouts.png'), t0=t0)
    except Exception as e:
        log(f"{os.path.basename(obs)}: cutouts failed: {e}")
        return False


def block(text):
    """deepfield's *** DEEPFIELD *** block (or the tail of its output)."""
    m = re.search(r'\*\*\* DEEPFIELD.*?(?=\n\*\*\*|\Z)', text, re.S)
    return m.group(0) if m else '\n'.join(text.splitlines()[-25:])


def deep_steps_html(tdir):
    """Every deep-search step of the trigger (a table and deepfield's block of each), for the
    end of the trigger page - it was a page of its own (deep/index.html)."""
    rows, sections = [], []
    for od in sorted(glob.glob(os.path.join(tdir, 'deep', '*', '')), reverse=True):
        oname = os.path.basename(od.rstrip('/'))
        for sd in sorted(glob.glob(os.path.join(od, 'step[0-9][0-9]')), reverse=True):
            try:
                i = json.load(open(os.path.join(sd, 'done.json')))
            except (OSError, ValueError):
                continue
            rel = os.path.relpath(sd, tdir)
            lim = f"{i['deep_limit']:.2f}" if isinstance(i.get('deep_limit'), (int, float)) else '?'
            rows.append(f"<tr><td>{html.escape(oname)}</td><td>{i['step']}</td><td>{i['frames']}</td>"
                        f"<td>{i.get('bin_seconds')}</td><td>{lim}</td><td>{html.escape(i['verdict'])}</td>"
                        f"<td><a href='{rel}/deepfield.txt'>log</a></td><td>{i['done']}</td></tr>")
            txt = open(os.path.join(sd, 'deepfield.txt')).read() if os.path.exists(os.path.join(sd, 'deepfield.txt')) else ''
            cut = (f"<p><a href='{rel}/cutouts.png'><img src='{rel}/cutouts.png' loading='lazy' alt='cutouts' "
                   f"style='max-width:100%'></a></p>" if os.path.exists(os.path.join(sd, 'cutouts.png')) else '')
            sections.append(f"<h3>{html.escape(oname)} {i['step']}</h3><pre>{html.escape(block(txt))}</pre>{cut}")
    if not rows:
        return ''
    return (f"<h2 id='deep'>All deep-search steps</h2><div style='overflow-x:auto'><table class='steps'><tr><th>observation</th>"
            f"<th>step</th><th>frames</th><th>bin [s]</th><th>deep limit</th><th>verdict</th><th></th><th>done</th></tr>"
            f"{''.join(rows)}</table></div><details><summary>deepfield's output of every step</summary>"
            f"{''.join(sections)}</details>")


def deep_lines(sd):
    """The verdict's detail of one deep step: the forced measurement at the trigger position
    and every CANDIDATE with its continuation lines."""
    fp = os.path.join(sd, 'deepfield.txt')
    if not os.path.exists(fp):
        return ''
    keep, cur = [], False
    for ln in block(open(fp).read()).splitlines():
        if ln.lstrip().startswith(('AT THE TRIGGER', 'CANDIDATE')):
            cur = True
            keep.append(ln.strip() if ln.lstrip().startswith('AT') else ln.rstrip())
        elif cur and ln.startswith('            '):
            keep.append(ln.rstrip())
        else:
            cur = False
    return '\n'.join(keep)


def write_top(tdir, target):
    """ROOT/trigger/<site>-<target>/index.html: every observation, earliest first - its span after
    T0, depth, the deep search's verdict with its candidates, trigreport's quick rating, the
    light curve and chart - linking each quick page (obs/<name>/) and the deep logs."""
    obs = []
    for od in glob.glob(os.path.join(tdir, 'obs', '*', '')):
        oname = os.path.basename(od.rstrip('/'))
        try:
            r = json.load(open(os.path.join(od, 'report.json')))
        except (OSError, ValueError):
            continue
        steps = r.get('steps') or []
        t1 = min((s['t_first'] for s in steps if isinstance(s.get('t_first'), (int, float))), default=None)
        t2 = max((s['t_last'] for s in steps if isinstance(s.get('t_last'), (int, float))), default=None)
        lim = max((s.get('deep_limit') or 0 for s in steps), default=0) or None
        deep, sd = None, None
        dd = sorted(glob.glob(os.path.join(tdir, 'deep', oname, 'step[0-9][0-9]', 'done.json')))
        if dd:
            deep, sd = json.load(open(dd[-1])), os.path.dirname(dd[-1])
        obs.append((t1 if t1 is not None else 1e12, oname, r, t1, t2, lim, deep, sd))
    obs.sort(key=lambda x: (x[0], x[1]))
    trig = (obs[0][2].get('trigger') or {}) if obs else {}

    def tfmt(t):
        if not isinstance(t, (int, float)):
            return '?'
        return f"{t:.0f} s" if t < 600 else f"{t / 60:.1f} min" if t < 7200 else f"{t / 3600:.1f} h"

    def num(x, fmt):
        return fmt % x if isinstance(x, (int, float)) else '?'

    secs = []
    for _, oname, r, t1, t2, lim, deep, sd in obs:
        b = r.get('best') or {}
        quick = html.escape(str(r.get('status')))
        if b:
            quick += (f": {html.escape(str(b.get('cls', '-')))} {num(b.get('mag_mean'), '%.2f')}&rarr;"
                      f"{num(b.get('mag_last'), '%.2f')}, {num(b.get('dist_arcmin'), '%.1f')}&prime; "
                      f"({num(b.get('dist_box'), '%.1f')} box radii)")
        if deep:
            verdict = html.escape(deep.get('verdict', '').replace('VERDICT: ', ''))
            rel = os.path.relpath(sd, tdir)
            verdict += (f" &middot; {html.escape(str(deep.get('step')))}, {deep.get('frames')} frames"
                        f" &middot; <a href='{rel}/deepfield.txt'>deep log</a>")
            det = deep_lines(sd)
        else:
            verdict, det = 'not run (yet)', ''
        hot = bool(deep) and 'CANDIDATE' in deep.get('verdict', '')
        dcut = (f"<details{' open' if hot else ''}><summary>deep-search cutouts (the trigger, then its objects: "
                f"deep image, single frames)</summary><a href='{os.path.relpath(sd, tdir)}/cutouts.png'>"
                f"<img class='cut' src='{os.path.relpath(sd, tdir)}/cutouts.png' loading='lazy' alt='deep cutouts'></a></details>"
                if sd and os.path.exists(os.path.join(sd, 'cutouts.png')) else '')
        qcut = (f"<details><summary>quick-search cutouts (the trigger, then its candidates)</summary>"
                f"<a href='obs/{oname}/cutouts.png'><img class='cut' src='obs/{oname}/cutouts.png' loading='lazy' "
                f"alt='quick cutouts'></a></details>" if os.path.exists(os.path.join(tdir, 'obs', oname, 'cutouts.png')) else '')
        imgs = ''.join(f"<a href='obs/{oname}/{p}'><img src='obs/{oname}/{p}' loading='lazy' alt='{p}'></a>"
                       for p in ('lc.png', 'chart.png') if os.path.exists(os.path.join(tdir, 'obs', oname, p)))
        secs.append(f"""<section{' class="hot"' if hot else ''}>
<h2>{html.escape(oname)} &middot; {html.escape(str(r.get('filter')))} &middot; T0+{tfmt(t1)} &hellip; {tfmt(t2)}
&middot; {len(r.get('steps') or [])} steps, deep limit {num(lim, '%.2f')}</h2>
<p><b>Deep search</b> (the step's coadd against ATLAS-RefCat2, Gaia, Legacy Survey/Pan-STARRS): {verdict}</p>
{f'<pre>{html.escape(det)}</pre>' if det else ''}
{dcut}
<p><b>Quick rating</b> (light curves of every bin against ATLAS-RefCat2, Gaia, Legacy Survey/Pan-STARRS): {quick}
&middot; <a href='obs/{oname}/'>quick page</a></p>
<div class="img">{imgs}</div>
{qcut}</section>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(TITLE)} {target}</title><meta http-equiv="refresh" content="300">
<style>body{{font-family:sans-serif;margin:16px;max-width:1200px;background:#fff;color:#111}}
section{{border-top:1px solid #bbb;padding:4px 0}}h2{{font-size:110%}}section.hot h2{{color:#b40}}
pre{{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:85%}}.img img{{width:49%;margin-right:1%}}img.cut{{max-width:100%}}summary{{cursor:pointer;margin:4px 0}}
@media (max-width:700px){{.img img{{width:100%}}}}
@media (prefers-color-scheme: dark){{body{{background:#111;color:#ddd}}pre{{background:#222}}a{{color:#8bf}}section.hot h2{{color:#f93}}}}</style></head><body>
<h1>{html.escape(TITLE)} target {target}: {html.escape(str(trig.get('name', '')))}</h1>
<p>T0 {html.escape(str(trig.get('t0', '?')))} UT &middot; RA {num(trig.get('ra'), '%.4f')} Dec {num(trig.get('dec'), '%.4f')}
&middot; error box {num(trig.get('errorbox_arcmin'), '%.2f')}&prime; &middot; {len(obs)} observation(s), earliest first
&middot; <a href="#deep">all deep-search steps</a> &middot; updated {time.strftime('%Y-%m-%d %H:%M:%S UT', time.gmtime())}</p>
{''.join(secs)}
{deep_steps_html(tdir)}
</body></html>"""
    with open(os.path.join(tdir, 'index.html'), 'w') as f:
        f.write(page)
    # one line for ROOT/index.html: the observation that matters most - a deep CANDIDATE,
    # then a quick candidate near the trigger, then the earliest
    def weight(o):
        _, _, r, t1, _, _, deep, _ = o
        b = r.get('best') or {}
        near = isinstance(b.get('dist_box'), (int, float)) and b['dist_box'] <= 2
        return (not (deep and 'CANDIDATE' in deep.get('verdict', '')), r.get('status') != 'likely',
                not near, t1 if t1 is not None else 1e12)
    top = min(obs, key=weight) if obs else None
    summ = dict(target=target, name=trig.get('name'), t0=trig.get('t0'), errorbox=trig.get('errorbox_arcmin'),
                n_obs=len(obs), t_first=obs[0][3] if obs else None,
                t_last=max((o[4] for o in obs if isinstance(o[4], (int, float))), default=None),
                deep_limit=max((o[5] for o in obs if isinstance(o[5], (int, float))), default=None))
    if top:
        b = top[2].get('best') or {}
        summ.update(obs=top[1], status=top[2].get('status'), cls=b.get('cls'), mag_mean=b.get('mag_mean'),
                    mag_last=b.get('mag_last'), dist_arcmin=b.get('dist_arcmin'), dist_box=b.get('dist_box'),
                    verdict=(top[6] or {}).get('verdict', '').replace('VERDICT: ', '') or None)
    with open(os.path.join(tdir, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)


def write_root(out=None, prefix='trigger/'):
    """ROOT/index.html: every trigger in one table, those with a deep-search CANDIDATE or a quick
    candidate within two error-box radii first, then the newest; each links its trigger page."""
    rows = []
    for sj in glob.glob(os.path.join(OUT, f'{SITE}-*', 'summary.json')):
        try:
            x = json.load(open(sj))
        except (OSError, ValueError):
            continue
        hot = 'CANDIDATE' in (x.get('verdict') or '')
        near = isinstance(x.get('dist_box'), (int, float)) and x['dist_box'] <= 2
        rows.append(((not hot, not (near or x.get('status') == 'likely')), x, hot, near or x.get('status') == 'likely'))
    rows.sort(key=lambda r: str(r[1].get('t0') or ''), reverse=True)     # newest first,
    rows.sort(key=lambda r: r[0])                                           # candidates before

    def num(v, fmt):
        return fmt % v if isinstance(v, (int, float)) else ''

    def tfmt(t):
        if not isinstance(t, (int, float)):
            return ''
        return f"{t:.0f} s" if t < 600 else f"{t / 60:.1f} min" if t < 7200 else f"{t / 3600:.1f} h"
    trs = []
    for _, x, hot, near in rows:
        best = ''
        if x.get('cls'):
            best = (f"{html.escape(str(x['cls']))} {num(x.get('mag_mean'), '%.2f')}&rarr;{num(x.get('mag_last'), '%.2f')}, "
                    f"{num(x.get('dist_arcmin'), '%.1f')}&prime; ({num(x.get('dist_box'), '%.1f')} box)")
        t = f"{SITE}-{x.get('target')}"
        trs.append(f"<tr class='{'hot' if hot else 'near' if near else ''}'><td><a href='{prefix}{t}/'>{html.escape(t)}</a></td>"
                   f"<td>{html.escape(str(x.get('name') or ''))}</td><td>{html.escape(str(x.get('t0') or ''))[:19]}</td>"
                   f"<td>{x.get('n_obs')}</td><td>{tfmt(x.get('t_first'))} &hellip; {tfmt(x.get('t_last'))}</td>"
                   f"<td>{num(x.get('deep_limit'), '%.2f')}</td><td>{html.escape(str(x.get('status') or ''))}</td><td>{best}</td>"
                   f"<td>{html.escape(x.get('verdict') or 'not run')}</td></tr>")
    nh = sum(1 for r in rows if r[2])
    nn = sum(1 for r in rows if r[3] and not r[2])
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(TITLE)} triggers</title><meta http-equiv="refresh" content="300">
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #bbb;padding:3px 6px;font-size:90%;vertical-align:top}}tr.hot td{{background:#fdd}}tr.near td{{background:#ffe}}
@media (prefers-color-scheme: dark){{body{{background:#111;color:#ddd}}a{{color:#8bf}}tr.hot td{{background:#422}}tr.near td{{background:#331}}}}</style></head><body>
<h1>{html.escape(TITLE)} triggers: {'final reprocessing of the archive' if ARCHIVE else 'real time'}</h1>
<p><a href="../">all triggers, all telescopes</a> &middot; {f'<a href="../rt/{SITE}.html">the real-time results</a>' if ARCHIVE else f'<a href="../arch/{SITE}.html">the final reprocessing of the archive</a>'}
&middot; {html.escape(ROOT)}</p>
<p>{len(rows)} triggers: {nh} with a deep-search candidate (red), {nn} more with a quick candidate within two
error-box radii or rated likely (yellow); then the newest first. Per trigger the observation that matters most:
its quick rating, best candidate and deep verdict - the trigger page has every observation and step.
Updated {time.strftime('%Y-%m-%d %H:%M:%S UT', time.gmtime())}.</p>
<div style="overflow-x:auto"><table><tr><th>trigger</th><th>name</th><th>T0 [UT]</th><th>obs</th><th>after T0</th>
<th>deep limit</th><th>quick</th><th>best candidate</th><th>deep search</th></tr>
{''.join(trs)}</table></div></body></html>"""
    out = out or os.path.join(ROOT, 'index.html')
    tmp = os.path.join(os.path.dirname(out), '.index.html.tmp')
    with open(tmp, 'w') as f:
        f.write(page)
    os.chmod(tmp, 0o644)
    os.replace(tmp, out)


def link_report(obs, tdir):
    """tdir/obs/<obs> -> the observation's report/ (a relative link, not a copy: one page on
    disk; publish() copies the files).  True when the report is newer than the trigger page."""
    rep = os.path.join(obs, 'report')
    if not os.path.isdir(rep):
        return False
    link = os.path.join(tdir, 'obs', os.path.basename(obs))
    os.makedirs(os.path.dirname(link), exist_ok=True)
    rel = os.path.relpath(rep, os.path.dirname(link))
    if os.path.islink(link):
        if os.readlink(link) != rel:
            os.remove(link)
    elif os.path.isdir(link):
        import shutil
        shutil.rmtree(link)          # an old copy
    if not os.path.lexists(link):
        os.symlink(rel, link)
    page = os.path.join(tdir, 'index.html')
    newest = max((os.path.getmtime(p) for p in glob.glob(os.path.join(rep, '*'))), default=0)
    return not os.path.exists(page) or newest > os.path.getmtime(page)


def rebuild_pages():
    """--pages: the quick pages into obs/<name>/ and the overview, for every trigger, from the
    kinseries observations already there (no deep search, no publishing)."""
    for obs in sorted(glob.glob(os.path.join(OBS, '2*')) + glob.glob(os.path.join(KIN_OBS, '2*'))):
        target, rep = obs_target(obs), os.path.join(obs, 'report')
        if not target or not os.path.isdir(rep):
            continue
        tdir = os.path.join(OUT, f'{SITE}-{target}')
        link_report(obs, tdir)
        for sd in glob.glob(os.path.join(tdir, 'deep', os.path.basename(obs), 'step[0-9][0-9]')):
            st = os.path.join(obs, os.path.basename(sd))
            if os.path.exists(os.path.join(sd, 'deepfield.ecsv')) and not os.path.exists(os.path.join(sd, 'cutouts.png')) \
                    and os.path.exists(os.path.join(st, 'deep.fits')):
                deep_cutouts(obs, st, sd)
    for tdir in sorted(glob.glob(os.path.join(OUT, f'{SITE}-*'))):
        if glob.glob(os.path.join(tdir, 'obs', '*')):
            write_top(tdir, tdir.rsplit('-', 1)[1])
            dpage = os.path.join(tdir, 'deep', 'index.html')
            if os.path.exists(dpage):
                os.remove(dpage)     # now the end of the trigger page
            if WEB and (PUBLISH or ARCHIVE):
                web_copy(tdir)
    write_root()


def publish(tdir):
    """The trigger page into WEB/<site>-<target>/ (the linked quick pages copied as files) and the
    overview into WEB/<site>.html."""
    if WEB and (PUBLISH or ARCHIVE):
        web_copy(tdir)


def web_copy(tdir):
    os.makedirs(WEB, exist_ok=True)
    r = subprocess.run(['rsync', '-rLt', '--chmod=Fa+r,Da+rx', tdir + '/', os.path.join(WEB, os.path.basename(tdir)) + '/'],
                       capture_output=True, text=True)
    if r.returncode:
        log(f"publish {os.path.basename(tdir)} to {WEB} failed: {r.stderr.strip()[-300:]}")
    write_root(os.path.join(WEB, f'{SITE}.html'), prefix='')   # the site's overview; index.html is trigweb's
    r = subprocess.run([sys.executable, TRIGWEB, 'catalog'], capture_output=True, text=True)
    if r.returncode:
        log(f"trigweb catalog failed: {r.stderr.strip()[-300:]}")


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    lock = open(os.path.join(ROOT, '.deep.lock'), 'w')
    if argv == ['--triggers']:
        merge_triggers()
        return
    if argv == ['--pages']:
        rebuild_pages()
        return
    if argv:
        # an event: this observation was just shipped complete; wait for a running search
        fcntl.flock(lock, fcntl.LOCK_EX)
        synced = time.time() + 1
        todo = [a.rstrip('/') if os.path.isabs(a) else os.path.join(OBS, os.path.basename(a.rstrip('/')))
                for a in argv]
        todo = [o for o in todo if os.path.isdir(o)]
    else:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        marker = os.path.join(OBS, '.synced')
        if not os.path.exists(marker):
            return
        synced = os.path.getmtime(marker)
        todo = sorted(glob.glob(os.path.join(OBS, '2*')) + glob.glob(os.path.join(KIN_OBS, '2*')),
                      key=os.path.getmtime, reverse=True)
    merge_triggers()
    for obs in todo:
        target = obs_target(obs)
        if not target:
            continue
        tdir = os.path.join(OUT, f'{SITE}-{target}')
        oname = os.path.basename(obs)
        # the observation's quick page (trigreport's report/), one per
        # observation: a trigger often has several (an early block of short exposures,
        # then longer ones), and the newest must not hide the earlier ones
        changed = link_report(obs, tdir)
        steps = finished_steps(obs, synced)
        if steps:
            newest = steps[-1]   # newest data first: an older step not done yet is skipped
            outdir = os.path.join(tdir, 'deep', oname, os.path.basename(newest))
            if not os.path.exists(os.path.join(outdir, 'done.json')):
                run_deepfield(obs, newest, outdir)
                changed = True
        if changed:
            write_top(tdir, target)
            dpage = os.path.join(tdir, 'deep', 'index.html')
            if os.path.exists(dpage):
                os.remove(dpage)
            write_root()
            publish(tdir)


if __name__ == '__main__':
    main(ARGV)
