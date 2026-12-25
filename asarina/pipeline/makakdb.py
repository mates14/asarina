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
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
    {'frames': cmd_frames, 'quality': cmd_quality, 'load': cmd_load, 'stats': cmd_stats}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
