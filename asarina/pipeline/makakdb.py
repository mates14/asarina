#!/usr/bin/env python3
"""
Makak's photometry database (PostgreSQL "makak" on hog, tablespace on storage2).

One obs row per measurement (ra, dec, img, mag, dmag, flags: fixed width, ~52 B a row),
one img row per frame with its quality.  Schema: ~/lcgen/sql/makak/create.sql; the obs
indexes and the CLUSTER after the bulk load: index.sql.

The input is the reprocess's (and morpheus's) ECSV catalogues, one directory per
night: phdb/YYYYMMDD/*.ecsv.

Two passes, because whether a frame was clouded is a comparison with the clear sky,
which needs the other nights:

  makakdb.py frames ROOT [--nights A-B]   img rows from the headers alone (fast)
  makakdb.py quality                      the clear-sky zero point per camera and month,
                                          then img.quality (cloudy, bad fit, bad astrometry)
  makakdb.py load ROOT [--nights A-B]     obs rows of the good frames, nights not yet loaded
  makakdb.py stats ROOT --nights A-B      what the cuts would drop, writes nothing
  makakdb.py sky [--out DIR]              hours of dark time by sky quality (Ondrejov's sky)

A night is the unit: load replaces a night's obs as a whole.
"""

import argparse
import io
import logging
import math
import os
import re
import sys

import numpy as np

logger = logging.getLogger('makakdb')

DBNAME = os.environ.get('MAKAKDB', 'makak')

# measurement cuts (obs rows)
MAX_DMAG = 0.156        # 7 sigma
MAX_FLAGS = 3           # SExtractor: 1 neighbours, 2 blended kept; 4 saturated and up dropped
MAX_ELL = 0.5           # trails, blends the flags missed
MAX_FWHM = 4.0          # x the frame's median FWHM_IMAGE: faults (~1%); FWHM of faint stars
                        # is noisy, 2x the median is common (13%) and not a fault
                        # (2026-12-25: no trend with the radius nor the magnitude)

# frame quality (img.quality bits).  Only HARD (failed fits) drops a frame's obs at load:
# MAG_CALIB is calibrated per frame, so a thin cloud costs depth, not truth, and where the
# clear-sky zero point is at a given time is hard to say automatically (by eye on a plot
# it is easy) - Q_CLOUDY is for the queries to filter, and can be redone.
Q_CLOUDY = 1            # the zero point jitters: clouds in the field (zp_jitter)
Q_PHOT = 2              # photometric fit failed or loose
Q_AST = 4               # astrometry not OK
CLOUD_WINDOW = 11       # frames (~2.5 min)
CLOUD_GAP = 10 / 1440   # days: a longer pause starts a new run
MAX_JITTER = 0.05       # mag; clear nights 0.01-0.02 (90% < 0.04), cloud 0.04-0.14 and up
                        # (2026-12-26, eleven nights the user knew)
MAX_DMAGZERO = 0.08
Q_ZP = 16               # MAGZERO < MIN_MAGZERO: never a good frame (usually 18-18.5)
MIN_MAGZERO = 17.0
HARD = Q_PHOT | Q_AST | Q_ZP

META = {'FITSFILE': str, 'JD': float, 'EXPTIME': float, 'MAGZERO': float, 'DMAGZERO': float,
        'MAGLIMIT': float, 'FWHM': float, 'BGSIGMA': float, 'PHQUAL': str, 'ASTQUAL': str,
        'CAMCONF': str, 'CTRRA': float, 'CTRDEC': float, 'WSSRNDF': float, 'IDNUM': int}
_meta_re = re.compile(r"^# - \{([A-Za-z0-9_-]+): (.*)\}\s*$")
COLS = ('ALPHA_J2000', 'DELTA_J2000', 'MAG_CALIB', 'MAGERR_CALIB', 'FLAGS', 'ELLIPTICITY', 'FWHM_IMAGE')


def _val(s, typ):
    s = s.strip().strip("'")
    if typ is str:
        return s
    try:
        return typ(s)
    except ValueError:
        return None


def read_header(path):
    """The meta values we keep, the column names and the number of header lines."""
    meta, names, n = {}, [], 0
    with open(path) as f:
        for line in f:
            if not line.startswith('#'):
                break
            n += 1
            if line.startswith('# - {name:'):
                names.append(line.split('{name:', 1)[1].split(',', 1)[0].strip())
                continue
            m = _meta_re.match(line)
            if m and m.group(1) in META:
                meta[m.group(1)] = _val(m.group(2), META[m.group(1)])
    return meta, names, n


def read_obs(path):
    """(meta, columns dict of COLS, the number of rows) or None."""
    meta, names, n = read_header(path)
    try:
        idx = [names.index(c) for c in COLS]
    except ValueError:
        return meta, None, 0
    try:
        a = np.loadtxt(path, comments='#', skiprows=n + 1, usecols=idx, ndmin=2)
    except (ValueError, IndexError):
        return meta, None, 0
    return meta, dict(zip(COLS, a.T)), len(a)


def keep_mask(c):
    m = (np.isfinite(c['MAG_CALIB']) & np.isfinite(c['MAGERR_CALIB'])
         & (c['MAGERR_CALIB'] > 0) & (c['MAGERR_CALIB'] <= MAX_DMAG)
         & (c['FLAGS'] <= MAX_FLAGS) & (c['ELLIPTICITY'] < MAX_ELL)
         & (np.abs(c['MAG_CALIB']) < 99) & (c['FWHM_IMAGE'] > 0))
    if m.any():
        m &= c['FWHM_IMAGE'] < MAX_FWHM * np.median(c['FWHM_IMAGE'][m])
    return m


def nights(root, spec=None):
    lo, hi = (spec.partition('-')[0], spec.partition('-')[2] or spec.partition('-')[0]) if spec else ('', '99999999')
    return sorted(d for d in os.listdir(root) if re.fullmatch(r'\d{8}', d) and lo <= d <= hi
                  and os.path.isdir(os.path.join(root, d)))


def frames_of(root, night):
    d = os.path.join(root, night)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.ecsv'))


def _night_date(n):
    return f'{n[:4]}-{n[4:6]}-{n[6:]}'


def _name(meta, path):
    n = meta.get('FITSFILE') or os.path.basename(path)
    return re.sub(r'\.(fits|ecsv)$', '', os.path.basename(n))


def connect():
    import psycopg2
    return psycopg2.connect(dbname=DBNAME)


# --- pass 1: frames ---------------------------------------------------------------

def cmd_frames(args):
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT DISTINCT night FROM img")
    have = {r[0].strftime('%Y%m%d') for r in cur.fetchall()}
    for night in nights(args.root, args.nights):
        if night in have and not args.again:
            continue
        rows = []
        for p in frames_of(args.root, night):
            meta, _, _ = read_header(p)
            if meta.get('JD') is None:
                continue
            rows.append((_name(meta, p), _night_date(night), meta['JD'], meta.get('EXPTIME'),
                         meta.get('MAGZERO'), meta.get('DMAGZERO'), meta.get('MAGLIMIT'),
                         meta.get('FWHM'), meta.get('BGSIGMA'), meta.get('CAMCONF'),
                         meta.get('PHQUAL'), meta.get('ASTQUAL'), meta.get('CTRRA'), meta.get('CTRDEC'),
                         meta.get('WSSRNDF'), meta.get('IDNUM')))
        buf = io.StringIO()
        for r in rows:
            buf.write('\t'.join(r'\N' if v is None or (isinstance(v, float) and not math.isfinite(v))
                                else str(v) for v in r) + '\n')
        buf.seek(0)
        cur.execute("""CREATE TEMP TABLE IF NOT EXISTS f (name text, night date, jd float8,
                         exptime real, magzero real, dmagzero real, limmag real, fwhm real,
                         bgsigma real, camconf text, phqual text, astqual text, ctrra real, ctrdec real,
                         wssrndf real, idnum integer)""")
        cur.execute("TRUNCATE f")
        cur.copy_from(buf, 'f', columns=('name', 'night', 'jd', 'exptime', 'magzero', 'dmagzero',
                                         'limmag', 'fwhm', 'bgsigma', 'camconf', 'phqual', 'astqual',
                                         'ctrra', 'ctrdec', 'wssrndf', 'idnum'))
        cur.execute("""INSERT INTO img (name, night, jd, exptime, magzero, dmagzero, limmag, fwhm,
                              bgsigma, camconf, phqual, astqual, ctrra, ctrdec, wssrndf, idnum, quality)
                       SELECT name, night, jd, exptime, magzero, dmagzero, limmag, fwhm,
                              bgsigma, camconf, phqual, astqual, ctrra, ctrdec, wssrndf, idnum,
                              (CASE WHEN phqual IS DISTINCT FROM 'OK' OR dmagzero IS NULL
                                         OR dmagzero > %s THEN %s ELSE 0 END)
                            | (CASE WHEN astqual IS DISTINCT FROM 'OK' THEN %s ELSE 0 END)
                            | (CASE WHEN magzero IS NULL OR magzero < %s THEN %s ELSE 0 END) FROM f
                       ON CONFLICT (name) DO UPDATE SET night=EXCLUDED.night, jd=EXCLUDED.jd,
                         exptime=EXCLUDED.exptime, magzero=EXCLUDED.magzero,
                         dmagzero=EXCLUDED.dmagzero, limmag=EXCLUDED.limmag, fwhm=EXCLUDED.fwhm,
                         bgsigma=EXCLUDED.bgsigma, camconf=EXCLUDED.camconf,
                         phqual=EXCLUDED.phqual, astqual=EXCLUDED.astqual,
                         ctrra=EXCLUDED.ctrra, ctrdec=EXCLUDED.ctrdec,
                         wssrndf=EXCLUDED.wssrndf, idnum=EXCLUDED.idnum,
                         quality=(img.quality & ~%s) | EXCLUDED.quality""",
                    (MAX_DMAGZERO, Q_PHOT, Q_AST, MIN_MAGZERO, Q_ZP, HARD))
        db.commit()
        logger.info(f'{night}: {len(rows)} frames')


# --- quality -------------------------------------------------------------------------

def zp_jitter(jd, zp, k=CLOUD_WINDOW, gap=CLOUD_GAP):
    """Robust scatter (1.48 MAD) of the zero point over the k frames around each frame, in
    runs of frames without a gap longer than `gap` days.  A cloud never leaves the zero
    point alone; a clear sky (or a uniform haze, which costs only depth) does."""
    out = np.full(len(zp), np.nan)
    cut = np.flatnonzero(np.diff(jd) > gap) + 1
    h = k // 2
    for s in np.split(np.arange(len(zp)), cut):
        z = zp[s]
        for j in range(len(s)):
            w = z[max(0, j - h):j + h + 1]
            w = w[np.isfinite(w)]
            if len(w) >= 5:
                out[s[j]] = 1.48 * np.median(np.abs(w - np.median(w)))
    return out


def cmd_quality(args):
    """img.quality's Q_CLOUDY from the zero point's jitter, night by night; and the night
    table (the cloudy fraction; the verdict column is for a person)."""
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT DISTINCT night FROM img ORDER BY 1")
    for (night,) in cur.fetchall():
        cur.execute("""SELECT id, jd, magzero, quality FROM img WHERE night = %s
                       AND NOT (quality & %s)::bool ORDER BY jd""", (night, HARD))
        r = cur.fetchall()
        if not r:
            continue
        ids = [x[0] for x in r]
        jd = np.array([x[1] for x in r], float)
        zp = np.array([np.nan if x[2] is None else x[2] for x in r], float)
        jit = zp_jitter(jd, zp)
        cloudy = ~(jit <= MAX_JITTER)          # nan (too few neighbours) counts as cloudy
        cur.execute("CREATE TEMP TABLE IF NOT EXISTS q (id integer, jitter real, c boolean)")
        cur.execute("TRUNCATE q")
        NUL = '\\N'
        buf = io.StringIO(''.join('%d\t%s\t%s\n' % (i, NUL if not np.isfinite(j) else '%.4f' % j, 't' if c else 'f')
                                  for i, j, c in zip(ids, jit, cloudy)))
        cur.copy_from(buf, 'q', columns=('id', 'jitter', 'c'))
        cur.execute("""UPDATE img SET zpjitter = q.jitter,
                         quality = (img.quality & ~%s) | (CASE WHEN q.c THEN %s ELSE 0 END)
                       FROM q WHERE img.id = q.id""", (Q_CLOUDY, Q_CLOUDY))
        cur.execute("""INSERT INTO night (night, nframes, cloudy, zp, jitter)
                       SELECT night, count(*), avg((quality & %s <> 0)::int),
                              percentile_cont(0.5) WITHIN GROUP (ORDER BY magzero),
                              percentile_cont(0.5) WITHIN GROUP (ORDER BY zpjitter)
                       FROM img WHERE night = %s GROUP BY night
                       ON CONFLICT (night) DO UPDATE SET nframes = EXCLUDED.nframes,
                         cloudy = EXCLUDED.cloudy, zp = EXCLUDED.zp, jitter = EXCLUDED.jitter""",
                    (Q_CLOUDY | HARD, night))
        db.commit()
        logger.info(f'{night}: {len(r)} frames, cloudy {cloudy.mean():.0%}')


# --- pass 2: obs ------------------------------------------------------------------------

def cmd_load(args):
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT DISTINCT night FROM img WHERE loaded")
    loaded = {r[0].strftime('%Y%m%d') for r in cur.fetchall()}
    for night in nights(args.root, args.nights):
        if night in loaded and not args.again:
            continue
        cur.execute("SELECT name, id, quality FROM img WHERE night = %s", (_night_date(night),))
        frames = {n: (i, q) for n, i, q in cur.fetchall()}
        if not frames:
            logger.warning(f'{night}: no img rows (run frames first)')
            continue
        ids = [i for i, _ in frames.values()]
        cur.execute("DELETE FROM obs WHERE img = ANY(%s)", (ids,))
        buf, nin, nout, nfr = io.StringIO(), 0, 0, 0
        for p in frames_of(args.root, night):
            meta, c, n = read_obs(p)
            f = frames.get(_name(meta, p))
            if f is None or c is None:
                continue
            i, q = f
            nin += n
            kept = 0
            if not q & HARD:
                m = keep_mask(c)
                kept = int(m.sum())
                for ra, de, mg, dm, fl in zip(c['ALPHA_J2000'][m], c['DELTA_J2000'][m],
                                              c['MAG_CALIB'][m], c['MAGERR_CALIB'][m], c['FLAGS'][m]):
                    buf.write(f'{ra:.6f}\t{de:.6f}\t{i}\t{mg:.4f}\t{dm:.4f}\t{int(fl)}\n')
                nfr += 1
            nout += kept
            cur.execute("UPDATE img SET nstars = %s, nkept = %s WHERE id = %s", (n, kept, i))
        buf.seek(0)
        cur.copy_from(buf, 'obs', columns=('ra', 'dec', 'img', 'mag', 'dmag', 'flags'))
        cur.execute("UPDATE img SET loaded = true WHERE night = %s", (_night_date(night),))
        db.commit()
        logger.info(f'{night}: {nfr}/{len(frames)} frames, {nout}/{nin} measurements')


# --- sky: how much of the dark time had which sky -------------------------------------

SITE = dict(lat=49.9090806, lon=14.7819092, height=530)   # Ondrejov (the ECSV headers)
SUN_ALT = -12.0         # Makak observes from nautical dusk (2026-10-27: 16:45 UT on)
CLEAR_JITTER = 0.02     # mag; the excellent nights' median is 0.015-0.020
FRAME_GAP = 60 / 86400  # a frame covers the time to the next one, at most this
STATE = '~/proc/makak/reproc/state.sqlite'
SKY_FAILED = ('nosolve', 'astqual', 'dophot', 'saturated')   # the camera ran, the sky did not let it


def failed_frames(state):
    """{night date: [jd]} of the reprocess's object frames that failed because of the sky
    (no astrometric solution, mostly clouds): they have no catalogue, so no img row."""
    import datetime as dt
    import sqlite3
    c = sqlite3.connect(f'file:{os.path.expanduser(state)}?mode=ro', uri=True)
    out = {}
    q = "SELECT night, name FROM frames WHERE status = 'failed' AND reason IN (%s)" % ','.join('?' * len(SKY_FAILED))
    for night, name in c.execute(q, SKY_FAILED):
        m = re.match(r'(\d{4})(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)', name)
        if not m:
            continue
        t = dt.datetime(*map(int, m.groups()), tzinfo=dt.timezone.utc)
        jd = t.timestamp() / 86400 + 2440587.5
        out.setdefault(dt.date(int(night[:4]), int(night[4:6]), int(night[6:])), []).append(jd)
    return out


METEO = '~/meteo'       # D50's rts2-meteo-YYYYMMDD.log (the CLOUD sensor), see makak/README
SLOT = 5 / 1440
SOURCE = 'Makak'    # whose frames the sky statistics are from (set by sky)         # days: the statistics' time step
CLOUD_CLEAR_PCT = 10    # the thick-cloud limit of a month: this percentile of the sensor
                        # in that month's slots Makak saw clear


def cloud_sensor(first, last, meteo=METEO):
    """(jd array, value array) of the CLOUD sensor (sky minus ambient; clear ~10-13, thick
    cloud low, seasonal) from first to last (dates)."""
    import datetime as dt
    d, jd, v = first - dt.timedelta(days=1), [], []
    while d <= last + dt.timedelta(days=1):
        f = os.path.join(os.path.expanduser(meteo), f'rts2-meteo-{d:%Y%m%d}.log')
        if os.path.exists(f):
            with open(f, errors='replace') as fh:
                for line in fh:
                    if not line.startswith('CLOUD '):
                        continue
                    t = line.split()
                    try:
                        k = t.index('true') if 'true' in t else t.index('false')
                        x = float(t[k + 1])
                        stamp = t[1][:23] if 'T' in t[1] else f'{t[1]}T{t[2][:12]}'    # 'T' until 2018
                        ts = dt.datetime.fromisoformat(stamp).replace(tzinfo=dt.timezone.utc)
                    except (ValueError, IndexError):
                        continue
                    jd.append(ts.timestamp() / 86400 + 2440587.5)
                    v.append(x)
        d += dt.timedelta(days=1)
    jd, v = np.array(jd), np.array(v)
    o = np.argsort(jd)
    return jd[o], v[o]


def sun_alt(jd):
    from astropy.coordinates import EarthLocation, AltAz, get_sun
    from astropy.time import Time
    import astropy.units as u
    loc = EarthLocation(lat=SITE['lat'] * u.deg, lon=SITE['lon'] * u.deg, height=SITE['height'] * u.m)
    t = Time(jd, format='jd')
    return get_sun(t).transform_to(AltAz(obstime=t, location=loc)).alt.deg


CATS = ('clear', 'good', 'cloudy')
SENSOR_BIN = 1.0        # the cloud sensor's value bins for its calibration on Makak
SENSOR_ERAS = ('2019-01-01',)   # the sensor changed (none in the D50 log 2018-08..2019-06):
                                # each era is calibrated on its own
SENSOR_MIN_N = 30       # slots a (month, bin) needs, else the season's (3 months') bins
SENSOR_LOW_PCT = 5      # below this percentile of the sensor in the month's watched steps a
                        # closed step is cloudy: when it is ugly Makak is closed, so the ugly
                        # end is hardly sampled (2024: closed median 1.8, watched 8.7)


def cmd_sky(args):
    """The dark time (Sun below SUN_ALT) in SLOT steps.  A step with Makak frames takes the
    frames' majority: clear (zpjitter <= CLEAR_JITTER), good (<= MAX_JITTER) or cloudy (more,
    a failed fit, MAGZERO < 17, or no astrometric solution).  Makak takes no frames with the
    dome closed: those steps get the sky from D50's cloud sensor, calibrated on Makak - in
    the steps Makak watched, the share of clear/good/cloudy for each calendar month and
    sensor value - and are counted with those shares (mostly cloudy, a few per cent fine
    while Makak stood).  Unknown: no frames and no sensor."""
    import datetime as dt
    global CATS, SOURCE
    SOURCE = 'Makak' if args.source == 'makak' else args.source + (' (raw)' if args.raw else '')
    db = connect()
    cur = db.cursor()
    cur.execute("SELECT jd, zpjitter, quality FROM img ORDER BY jd")
    rows = cur.fetchall()
    mjd = np.array([r[0] for r in rows])
    jit = np.array([np.nan if r[1] is None else r[1] for r in rows])
    q = np.array([r[2] for r in rows])
    mcat = np.where((q != 0) | ~(jit <= MAX_JITTER), 2, np.where(jit <= CLEAR_JITTER, 0, 1))
    if args.state:
        f = failed_frames(args.state)
        fj = np.array([x for v in f.values() for x in v])
        mjd, mcat = np.concatenate([mjd, fj]), np.concatenate([mcat, np.full(len(fj), 2)])
    if args.source != 'makak':
        # a telescope's raw archive (skyframes): solved = something seen, the null version;
        # converted to clear/good/cloudy by Makak on the steps both watched (unless --raw)
        if args.raw:
            CATS = ('seen', '-', 'unsolved')
        cur.execute("SELECT jd, solved FROM frames WHERE telescope = %s ORDER BY jd", (args.source,))
        rows = cur.fetchall()
        jd = np.array([r[0] for r in rows])
        cat = np.where(np.array([r[1] for r in rows]), 0, 2)
    else:
        jd, cat = mjd, mcat
    first = dt.date.fromisoformat(args.since) if args.since else None
    j0 = np.floor(jd.min() - 0.5) + 0.5 if first is None else \
        (dt.datetime(first.year, first.month, first.day, 12, tzinfo=dt.timezone.utc).timestamp() / 86400 + 2440587.5)
    j1 = np.floor(jd.max() - 0.5) + 1.5
    grid = np.arange(j0, j1, SLOT)
    dark = grid[sun_alt(grid + SLOT / 2) < SUN_ALT]
    # Makak: the majority category of the frames in each step
    idx = np.searchsorted(dark, jd, side='right') - 1
    ok = (idx >= 0) & (jd < dark[np.clip(idx, 0, None)] + SLOT)
    counts = np.zeros((len(dark), 3))
    np.add.at(counts, (idx[ok], cat[ok]), 1)
    seen = counts.sum(1) > 0
    slot = np.full(len(dark), -1)
    slot[seen] = counts[seen].argmax(1)
    wp = np.zeros((len(dark), 3))           # the watched steps' categories, as weights
    wp[seen, slot[seen]] = 1
    conv = []
    if args.source != 'makak' and not args.raw:
        wp, conv = convert_by_makak(dark, seen, slot, mjd, mcat)
    # the cloud sensor, the step median
    to_date = lambda j: dt.datetime.fromtimestamp((j - 2440587.5) * 86400, dt.timezone.utc).date()
    sj, sv = cloud_sensor(to_date(dark[0]), to_date(dark[-1]), args.meteo)
    si = np.searchsorted(dark, sj, side='right') - 1
    sok = (si >= 0) & (sj < dark[np.clip(si, 0, None)] + SLOT)
    ii, vv = si[sok], sv[sok]
    sens = np.full(len(dark), np.nan)
    if len(ii):
        o = np.argsort(ii, kind='stable')
        ii, vv = ii[o], vv[o]
        keys, starts = np.unique(ii, return_index=True)
        for k, a0, a1 in zip(keys, starts, np.append(starts[1:], len(ii))):
            sens[k] = np.median(vv[a0:a1])
    night = np.array([to_date(j - 0.5) for j in dark])          # the night starts at noon UT
    era = np.searchsorted(np.array(SENSOR_ERAS, dtype='datetime64[D]'), np.array(night, dtype='datetime64[D]'), side='right')
    month = np.array([d.month for d in night]) + 100 * era      # calendar month, per sensor era
    sbin = np.where(np.isfinite(sens), np.floor(np.nan_to_num(sens) / SENSOR_BIN), -999).astype(int)
    # calibration: P(category | calendar month, sensor bin) from the watched steps
    cal = seen & np.isfinite(sens)
    table3 = {}
    MONTHS = [e * 100 + m for e in range(len(SENSOR_ERAS) + 1) for m in range(1, 13)]
    for m in MONTHS:
        for b in np.unique(sbin[cal & (month == m)]):
            sel = cal & (month == m) & (sbin == b)
            if sel.sum() < SENSOR_MIN_N:      # widen to the season
                e, mm = divmod(m, 100)
                near = np.isin(month, [e * 100 + (mm - 2) % 12 + 1, m, e * 100 + mm % 12 + 1])
                sel = cal & near & (sbin == b)
            if sel.sum() >= SENSOR_MIN_N:
                table3[m, b] = wp[sel].sum(0) / sel.sum()
    # a bin without enough watched steps: below the month's calibrated range it is cloudy -
    # when it is ugly Makak is simply closed, so the low (ugly) end is barely sampled and the
    # nearest calibrated bin would be too optimistic; above the range (or in a hole) the
    # nearest bin.  (The IR sensor also takes a large column of clear water vapour for a
    # cloud; the calibration where Makak watched carries that.)
    def prob(m, b):
        if (m, b) in table3:
            return table3[m, b]
        bs = [k[1] for k in table3 if k[0] == m]
        if not bs:
            return None
        if b < min(bs):
            return np.array([0.0, 0.0, 1.0])
        return table3[m, min(bs, key=lambda x: abs(x - b))]
    low = {m: (np.percentile(sens[cal & (month == m)], SENSOR_LOW_PCT)
               if (cal & (month == m)).sum() > 50 else np.nan) for m in MONTHS}
    est = np.zeros((len(dark), 3))
    known = np.zeros(len(dark), bool)
    for k in np.flatnonzero(~seen & np.isfinite(sens)):
        pr = np.array([0.0, 0.0, 1.0]) if sens[k] < low[month[k]] else prob(month[k], sbin[k])
        if pr is not None:
            est[k] = pr
            known[k] = True
    hdr = [f"closed steps below the sensor's {SENSOR_LOW_PCT}th percentile of the watched ones are cloudy; "
           "by month (era.month): " + ' '.join(f'{m // 100}.{m % 100}:{low[m]:.1f}' for m in MONTHS if np.isfinite(low[m])),
           "cloud sensor calibrated on the telescope, P(category) by sensor value (all months), per sensor era:"]
    for e in range(len(SENSOR_ERAS) + 1):
        hdr.append(f" era {e} ({'until' if e == 0 else 'from'} {SENSOR_ERAS[min(e, len(SENSOR_ERAS) - 1)]}):")
        for b in sorted({k[1] for k in table3 if k[0] // 100 == e}):
            sel = cal & (sbin == b) & (month // 100 == e)
            if sel.sum() >= SENSOR_MIN_N:
                pc = wp[sel].sum(0) / sel.sum()
                hdr.append(f"  sensor {b * SENSOR_BIN:5.1f}..{(b + 1) * SENSOR_BIN:<5.1f} n {sel.sum():6d}  "
                           + '  '.join(f'{c} {x:4.0%}' for c, x in zip(CATS, pc) if c != '-'))
    print('\n'.join(hdr))

    def table(key, label):
        kk = np.array([key(d) for d in night])
        lines = [f"{label:8s} {'dark h':>6s} | {SOURCE.split()[0][:5]:>5s}: {'clear':>5s} {'good':>5s} {'cloudy':>6s} | "
                 f"closed, by the sensor: {'clear':>5s} {'good':>5s} {'cloudy':>6s} | unknown | "
                 f"share: clear  good cloudy"]
        for k in sorted(set(kk)):
            m = kk == k
            mk = [wp[m & seen, i].sum() * SLOT * 24 for i in range(3)]
            es = [est[m & known, i].sum() * SLOT * 24 for i in range(3)]
            unk = (m & ~seen & ~known).sum() * SLOT * 24
            tot = sum(mk) + sum(es)
            fr = '  '.join(f'{(x + y) / tot:5.0%}' if tot else '    -' for x, y in zip(mk, es))
            lines.append(f"{k:8s} {m.sum() * SLOT * 24:6.0f} |        {mk[0]:5.0f} {mk[1]:5.0f} {mk[2]:6.0f} | "
                         f"                       {es[0]:5.0f} {es[1]:5.0f} {es[2]:6.0f} | {unk:7.0f} |  {fr}")
        return lines

    lines = hdr + [''] + table(lambda d: f'{d.year}', 'year') + [''] + \
        table(lambda d: f'{d.month:02d}', 'month') + [''] + \
        conv + persistence(night, seen, wp, est, known) + [''] + \
        losses(night, dark, seen, wp, est, known) + [''] + \
        table(lambda d: f'{d.year}-{d.month:02d}', 'yyyy-mm')
    print('\n'.join(lines[len(hdr):]))
    if args.out:
        _sky_page(night, seen, wp, est, known, lines, args.out)
    if args.export:
        export_steps(args.export, dark, night, seen, wp, est, known)


GOOD_NIGHT = (0.25, 0.5, 0.75)   # a good night: this share of its dark time usable (clear+good)
MAX_UNKNOWN = 0.2               # a night with more unknown time breaks the series
SEASONS = (('DJF', (12, 1, 2)), ('MAM', (3, 4, 5)), ('JJA', (6, 7, 8)), ('SON', (9, 10, 11)), ('all', tuple(range(1, 13))))


def export_steps(path, dark, night, seen, wp, est, known):
    """Every dark step: its start (JD, UTC), the night (date of its evening), where its sky comes
    from (W watched, S the cloud sensor while closed, U unknown) and P(clear, good, cloudy) - for
    the weather simulations of the scheduler (docs/weather-simulation.md)."""
    import gzip
    import datetime as dt
    src = np.where(seen, 'W', np.where(known, 'S', 'U'))
    p = np.where(seen[:, None], wp, np.where(known[:, None], est, np.nan))
    with gzip.open(path, 'wt') as f:
        f.write(f"# Ondřejov dark time (Sun < {SUN_ALT:g} deg) in {SLOT * 1440:g}-min steps, source {SOURCE}, "
                f"written {dt.datetime.now(dt.timezone.utc):%Y-%m-%d}\n")
        f.write("# jd_start night src p_clear p_good p_cloudy\n")
        for j, n, s_, q in zip(dark, night, src, p):
            f.write(f"{j:.6f} {n:%Y-%m-%d} {s_} " + ' '.join('nan' if np.isnan(x) else f'{x:.3f}' for x in q) + '\n')


CONV_MIN_N = 50     # common steps a (calendar month, seen/unsolved) needs, else all months


def convert_by_makak(dark, seen, slot, mjd, mcat):
    """Another telescope's seen (0) / unsolved (2) steps as P(clear, good, cloudy), the share of
    Makak's categories on the steps both watched, by calendar month: astrometry passes through
    some cloud, and the clear/good ratio is seasonal (winter ~85% clear, summer ~50%).  Returns
    (weights, report lines)."""
    import datetime as dt
    idx = np.searchsorted(dark, mjd, side='right') - 1
    ok = (idx >= 0) & (mjd < dark[np.clip(idx, 0, None)] + SLOT)
    c = np.zeros((len(dark), 3))
    np.add.at(c, (idx[ok], mcat[ok]), 1)
    mseen = c.sum(1) > 0
    mslot = c.argmax(1)
    month = np.array([dt.datetime.fromtimestamp((j - 2440587.5) * 86400 - 43200, dt.timezone.utc).month
                      for j in dark])
    both = seen & mseen
    wp = np.zeros((len(dark), 3))
    out = ["converted to Makak's clear/good/cloudy on the steps both watched (by calendar month):",
           f"{'month':6s} {'n seen':>7s} {'clear':>6s} {'good':>6s} {'cloudy':>6s} | {'n unsolved':>10s} {'clear':>6s} {'good':>6s} {'cloudy':>6s}"]
    for m in range(1, 13):
        row = []
        for d in (0, 2):
            sel = both & (slot == d) & (month == m)
            if sel.sum() < CONV_MIN_N:
                sel = both & (slot == d)
            p = np.bincount(mslot[sel], minlength=3) / max(sel.sum(), 1)
            wp[seen & (slot == d) & (month == m)] = p
            row.append((sel.sum(), p))
        out.append(f"{m:02d}     {row[0][0]:7d} " + ' '.join(f'{x:6.0%}' for x in row[0][1]) +
                   f" | {row[1][0]:10d} " + ' '.join(f'{x:6.0%}' for x in row[1][1]))
    return wp, out + ['']


def losses(night, dark, seen, wp, est, known):
    """The usable time (by the cloud sensor) the telescope did not watch, by where it lies:
    whole nights without a frame, before the night's first frame (opened late: it waits for
    a person every night), after its last (closed by something and not opened again without a
    person), between (opened again later).  Expected hours: the sensor's P(clear+good)."""
    use = np.where(known & ~seen, est[:, 0] + est[:, 1], 0.0) * SLOT * 24
    keys = np.array([d.toordinal() for d in night])
    first, last = {}, {}
    for k, j in zip(keys[seen], dark[seen]):
        first[k] = min(first.get(k, 9e9), j)
        last[k] = max(last.get(k, -9e9), j)
    where = np.full(len(dark), 'none', dtype=object)
    for i in np.flatnonzero(use > 0):
        k = keys[i]
        if k not in first:
            where[i] = 'whole'
        elif dark[i] < first[k]:
            where[i] = 'before'
        elif dark[i] > last[k]:
            where[i] = 'after'
        else:
            where[i] = 'inside'
    out = ["usable time not watched (hours expected from the cloud sensor), by where it lies in the night:",
           f"{'year':6s} {'watched':>8s} {'lost':>6s} {'share':>6s} | {'whole nights':>12s} {'opened late':>11s} "
           f"{'closed early':>12s} {'gaps':>6s}"]
    yr = np.array([d.year for d in night])
    for y in sorted(set(yr)):
        m = yr == y
        lost = use[m].sum()
        wat = wp[m & seen, :2].sum() * SLOT * 24
        w = [use[m & (where == x)].sum() for x in ('whole', 'before', 'after', 'inside')]
        sh = lost / (wat + lost) if wat + lost else float('nan')
        out.append(f"{y:<6d} {wat:8.0f} {lost:6.0f} {sh:6.0%} | {w[0]:12.0f} {w[1]:11.0f} {w[2]:12.0f} {w[3]:6.0f}")
    return out


def persistence(night, seen, wp, est, known):
    """For long-term scheduling: is a good night followed by a good one?  Per night the
    usable share of the dark time (Makak's clear+good, plus the sensor's estimate for the
    closed time); for several limits of a good night, by season: P(good tonight), P(good
    tomorrow | good tonight), P(good tomorrow | bad tonight), and the lengths of the good and
    bad series (consecutive nights; an unknown night ends a series)."""
    import datetime as dt
    use = np.where(seen, wp[:, 0] + wp[:, 1], 0) + np.where(known & ~seen, est[:, 0] + est[:, 1], 0)
    unk = ~seen & ~known
    days = sorted(set(night))
    d0 = days[0]
    n = (days[-1] - d0).days + 1
    frac = np.full(n, np.nan)
    ni = np.array([(d - d0).days for d in night])
    tot = np.bincount(ni, minlength=n)
    u = np.bincount(ni, weights=use, minlength=n)
    un = np.bincount(ni, weights=unk.astype(float), minlength=n)
    ok = (tot > 0) & (un <= MAX_UNKNOWN * np.maximum(tot, 1))
    frac[ok] = u[ok] / np.maximum(tot[ok] - un[ok], 1)
    mon = np.array([(d0 + dt.timedelta(days=int(i))).month for i in range(n)])
    out = ["night to night (for scheduling): a night is good when at least the limit of its dark time",
           "is usable (clear+good; the closed time by the sensor); nights with > %d%% unknown break the series" % (MAX_UNKNOWN * 100),
           f"{'limit':>5s} {'season':6s} {'nights':>6s} {'P(good)':>7s} {'P(g|g)':>6s} {'P(g|b)':>6s} "
           f"{'good series: mean':>17s} {'1':>4s} {'2':>4s} {'3':>4s} {'4-6':>4s} {'7+':>4s} | "
           f"{'bad series: mean':>16s} {'1':>4s} {'2':>4s} {'3':>4s} {'4-6':>4s} {'7+':>4s}"]
    for lim in GOOD_NIGHT:
        g = np.where(np.isfinite(frac), (frac >= lim).astype(float), np.nan)
        for sname, ms in SEASONS:
            ins = np.isin(mon, ms)
            sel = ins & np.isfinite(g)
            if sel.sum() < 20:
                continue
            a, b = g[:-1], g[1:]
            pair = ins[:-1] & np.isfinite(a) & np.isfinite(b)
            pgg = (b[pair & (a == 1)] == 1).mean() if (pair & (a == 1)).any() else np.nan
            pgb = (b[pair & (a == 0)] == 1).mean() if (pair & (a == 0)).any() else np.nan
            runs = {1: [], 0: []}
            cur, length, start_ok = None, 0, False
            for i in range(n + 1):
                v = g[i] if i < n else np.nan
                if np.isfinite(v) and v == cur:
                    length += 1
                    continue
                if cur is not None and start_ok:
                    runs[int(cur)].append(length)
                if np.isfinite(v):
                    cur, length, start_ok = v, 1, bool(ins[i])
                else:
                    cur, length, start_ok = None, 0, False

            def hist(r):
                r = np.array(r)
                if not len(r):
                    return f"{'-':>17s}" + ' ' * 25
                h = [(r == 1).mean(), (r == 2).mean(), (r == 3).mean(), ((r >= 4) & (r <= 6)).mean(), (r >= 7).mean()]
                return f"{r.mean():17.1f} " + ' '.join(f'{x:4.0%}' for x in h)
            out.append(f"{lim:5.0%} {sname:6s} {sel.sum():6d} {np.nanmean(g[sel]):7.0%} {pgg:6.0%} {pgb:6.0%} "
                       + hist(runs[1]) + ' | ' + hist(runs[0]).replace(f"{'-':>17s}", f"{'-':>16s}"))
        out.append('')
    return out


YEAR_MAX_UNKNOWN = 0.2     # a month enters the average year when at most this share is unknown


def _year_plot(months, parts, tot, unk, outdir, plt):
    """The average year: for each calendar month the shares summed over the months with at most
    YEAR_MAX_UNKNOWN unknown (so the sensor's gaps do not bias it), the hours = the shares times
    the month's mean dark time.  Writes year.png; returns the years used per calendar month."""
    cal = months % 12
    use = unk <= YEAR_MAX_UNKNOWN * (tot + unk)
    share = np.zeros((len(parts), 12))
    dark = np.zeros(12)
    nyear = np.zeros(12, int)
    for m in range(12):
        sel = (cal == m) & use
        nyear[m] = sel.sum()
        dark[m] = (tot + unk)[cal == m].mean()
        if sel.any():
            share[:, m] = [p[3][sel].sum() / tot[sel].sum() for p in parts]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(12)
    names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    for ax, hours in zip(axs, (True, False)):
        bottom = np.zeros(12)
        for (lab, col, hatch, _), v in zip(parts, share):
            v = v * dark if hours else v
            ax.bar(x, v, bottom=bottom, color=col, hatch=hatch, label=lab, width=0.8,
                   edgecolor='white' if hatch else 'none', linewidth=0)
            bottom += v
        usable = sum(share[i] for i, p in enumerate(parts) if not p[0].startswith('cloudy'))
        for m in range(12):
            top = usable[m] * (dark[m] if hours else 1)
            ax.text(m, top, f'{usable[m] * dark[m]:.0f} h' if hours else f'{usable[m]:.0%}',
                    ha='center', va='bottom', fontsize=8, color='#1a4f73')
        ax.set_xticks(x, names)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('hours a month, Sun < %g\u00b0' % SUN_ALT)
    axs[0].set_title('average month: usable (clear+good) hours on top', fontsize=10)
    axs[1].set_ylabel('share of the dark time')
    axs[1].set_title('years used: ' + ' '.join(str(n) for n in nyear), fontsize=10)
    axs[0].legend(ncol=3, fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'year.png'), dpi=110)
    plt.close(fig)
    return nyear


def _sky_page(night, seen, wp, est, known, lines, outdir):
    import html as H
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    ym = np.array([d.year * 12 + d.month - 1 for d in night])
    months = np.arange(ym.min(), ym.max() + 1)
    hs = SLOT * 24
    parts = []          # (label, colour, hatch, hours per month), bottom up: each category
    src = SOURCE.split()[0]     # measured, then its estimate from the sensor
    for i, (c, col) in enumerate(zip(CATS, ('#2a7fb8', '#8cc5e3', '#9a9a9a'))):
        if c == '-':
            continue
        parts.append((f'{c} ({src})', col, None,
                      np.array([wp[(ym == m) & seen, i].sum() * hs for m in months])))
        parts.append((f'{c} (sensor, closed)', col, '////',
                      np.array([est[(ym == m) & known, i].sum() * hs for m in months])))
    unk = np.array([((ym == m) & ~seen & ~known).sum() * hs for m in months])
    fig, axs = plt.subplots(2, 1, figsize=(max(9, len(months) * 0.2), 7.5), sharex=True)
    x = np.arange(len(months))
    tot = sum(p[3] for p in parts)
    for ax, frac in zip(axs, (False, True)):
        bottom = np.zeros(len(months))
        for lab, col, hatch, v in parts + ([] if frac else [('unknown', '#f0f0f0', None, unk)]):
            v = v / np.maximum(tot, 1e-9) if frac else v
            ax.bar(x, v, bottom=bottom, color=col, hatch=hatch, label=lab, width=0.85,
                   edgecolor='white' if hatch else 'none', linewidth=0)
            bottom += v
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('hours, Sun < %g\u00b0' % SUN_ALT)
    axs[1].set_ylabel('share of the dark time (unknown left out)')
    axs[0].legend(ncol=4, fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))
    labels = [f'{m // 12}-{m % 12 + 1:02d}' for m in months]
    axs[1].set_xticks(x[::3], labels[::3], rotation=90, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'sky.png'), dpi=110)
    plt.close(fig)
    nyear = _year_plot(months, parts, tot, unk, outdir, plt)
    with open(os.path.join(outdir, 'index.html'), 'w') as f:
        f.write(f"""<!doctype html><meta charset=utf-8><title>The Ondřejov sky, by Makak</title>
<style>body{{font-family:sans-serif;max-width:1200px;margin:1em auto;padding:0 1em}} pre{{font-size:12px}}</style>
<h1>The Ondřejov sky, as {SOURCE.split()[0]} saw it</h1>
{"" if SOURCE == 'Makak' else "<p><b>%s, converted by Makak:</b> a step is seen when at least one of its frames was solved by astrometry.net, unsolved when it took frames but none was solved (the archive's bad directories). Each is turned into clear / good / cloudy by the shares Makak saw on the steps both watched, for each calendar month (the table under the plot): astrometry passes through some cloud, and the share of clear among the usable time is seasonal, about 85%% in winter and 50%% in summer. So single years are smoothed; the averages and the season hold. The cloud sensor is calibrated on these converted steps. Before 2019 the sensor is an older one, with no Makak to compare.</p>" % SOURCE if 'raw' not in SOURCE else "<p><b>D50, the null version:</b> a step is <b>seen</b> when at least one of D50's frames in it was solved by astrometry.net, <b>unsolved</b> when D50 took frames but none was solved (the archive's bad directories). The Makak definitions below (clear/good/cloudy by the zero point's jitter) do not apply; the cloud sensor's part does, calibrated on D50.</p>"}
<p>The dark time (Sun below {SUN_ALT:g}°) in {SLOT * 1440:g}-minute steps. A step with Makak
frames (one every ~13 s) is <b>clear</b> when the frames' zero point scatters by &le; {CLEAR_JITTER} mag
over 11 neighbours (~2.5 min), <b>good</b> when &le; {MAX_JITTER}, else <b>cloudy</b>
(also failed fits, zero point &lt; {MIN_MAGZERO:g}, frames without an astrometric solution).</p>
<p>Makak takes no frames with the dome closed. Those steps (hatched) get the sky from D50's cloud
sensor (infrared: it also takes a large column of clear water vapour for a cloud). When it is
ugly Makak is simply closed, so the sensor's ugly end is hardly sampled: a closed step below the
{SENSOR_LOW_PCT}th percentile of the sensor in that month's watched steps is cloudy. Above that the
sensor is calibrated on Makak: in the steps Makak watched, the shares of clear, good and cloudy for
each calendar month and sensor value - the time that may have been fine while Makak stood. <b>unknown</b>: no frames and no sensor; the shares leave it out.
A sensor value of 1-2 with Makak observing is the sensor dewed by a humid surface layer, with the
limits moved by hand to get something observed: high humidity, a borderline sky.</p>
<p>Below the tables by year and month: night to night, for long-term scheduling - the chance
that a good night is followed by a good one (P(g|g)), that a bad one is followed by a good one
(P(g|b)), and the lengths of the good and bad series, for several limits of a good night.</p>
<h2>The average year</h2>
<p>Each calendar month over the years with at most {YEAR_MAX_UNKNOWN:.0%} of its dark time unknown
(years used per month above the right plot); hours = the shares times the month's mean dark time.</p>
<img src=year.png style="max-width:100%">
<h2>Month by month</h2>
<img src=sky.png style="max-width:100%">
<pre>{H.escape(chr(10).join(lines))}</pre>
""")


# --- stats (writes nothing) ---------------------------------------------------------

def cmd_stats(args):
    tot = dict(frames=0, meas=0, flags=0, dmag=0, ell=0, kept=0, phq=0, astq=0)
    zps = []
    for night in nights(args.root, args.nights):
        for p in frames_of(args.root, night):
            meta, c, n = read_obs(p)
            tot['frames'] += 1
            tot['phq'] += meta.get('PHQUAL') != 'OK'
            tot['astq'] += meta.get('ASTQUAL') != 'OK'
            if meta.get('MAGZERO') is not None:
                zps.append((night, meta['MAGZERO'], meta.get('DMAGZERO') or np.nan, meta.get('MAGLIMIT') or np.nan))
            if c is None:
                continue
            tot['meas'] += n
            tot['flags'] += int((c['FLAGS'] > MAX_FLAGS).sum())
            tot['dmag'] += int(((c['MAGERR_CALIB'] > MAX_DMAG) | ~np.isfinite(c['MAGERR_CALIB'])).sum())
            tot['ell'] += int((c['ELLIPTICITY'] >= MAX_ELL).sum())
            tot['fwhm'] = tot.get('fwhm', 0) + int((c['FWHM_IMAGE'] <= 0).sum()
                + (c['FWHM_IMAGE'] >= MAX_FWHM * np.median(c['FWHM_IMAGE'][c['FWHM_IMAGE'] > 0] if (c['FWHM_IMAGE'] > 0).any() else [1])).sum())
            tot['kept'] += int(keep_mask(c).sum())
    print(tot)
    if zps:
        z = np.array([x[1] for x in zps]); dz = np.array([x[2] for x in zps]); lim = np.array([x[3] for x in zps])
        print(f'zero point: median {np.nanmedian(z):.2f}')
        for pc in (5, 25, 50, 75, 95):
            print(f'  zp p{pc}: {np.nanpercentile(z, pc):.2f}  lim p{pc}: {np.nanpercentile(lim, pc):.2f}'
                  f'  dmagzero p{pc}: {np.nanpercentile(dz, pc):.3f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('frames', 'load', 'stats'):
        s = sub.add_parser(name)
        s.add_argument('root')
        s.add_argument('--nights', help='YYYYMMDD or YYYYMMDD-YYYYMMDD')
        s.add_argument('--again', action='store_true', help='redo nights already done')
    sub.add_parser('quality')
    k = sub.add_parser('sky')
    k.add_argument('--since', help='YYYY-MM-DD')
    k.add_argument('--out', help='write index.html and sky.png here')
    k.add_argument('--export', help='write every dark step and its P(clear, good, cloudy) here (.txt.gz)')
    k.add_argument('--raw', action='store_true', help="another telescope's seen/unsolved as they are, not converted by Makak")
    k.add_argument('--source', default='makak', help="makak, or a telescope in table frames (skyframes), e.g. D50")
    k.add_argument('--meteo', default=METEO, help="D50's meteo logs (the cloud sensor)")
    k.add_argument('--state', default=STATE, help='the reprocess state (failed frames = cloudy); "" for none')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
    {'frames': cmd_frames, 'quality': cmd_quality, 'sky': cmd_sky, 'load': cmd_load,
     'stats': cmd_stats}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
