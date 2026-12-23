#!/usr/bin/env python3
"""asarina-evidence: candidate-centred evidence pages of a trigger (prototype).

A candidate is a place on the sky, not the output of one method.  From one or more observations of
the same trigger (filters, telescopes: their reports share T0), it gathers

  - the candidates of every method and step: the report's list and each step's afterglow.ecsv
    (trails and deep objects); those within an association radius are one;
  - every measurement there is at that place: single frames (the imgproc ECSV in phdb, the step's
    deeper re-extraction of the frame), bins of every step, deep images; a limit where not seen;
  - for and against, each with its numbers:
      error box; which methods found it; seen where it should be (single frames and bins deep
      enough to show it); position scatter against what its S/N and the field stars' astrometry
      allow; fixed to the chip (pixel position holds while the sky position follows the field's
      drift: a hot/RTS pixel); light in the brightest pixel against the stars'; light measured off
      its position (a neighbour's light given to it); catalogues (the observation's known.ecsv,
      VSX, proper motion); variability against a constant and against log t; the colour term:
      only once the airmass range makes a colour term larger than the photometry resolves, the
      time-only and colour-term-only descriptions are compared - the colour term fixed from the
      field stars' slope against ATLAS g-i, no free parameter to trade with the time.

Writes OUT/index.html, OUT/candNN.html (+ plots) and OUT/evidence.json: the whole collection in a
form meant to be handed on (an AI drafting the GCN circular, later).  Nothing in the reports, their
verdicts, the web pages or Telegram changes.

  python3 -m asarina.pipeline.evidence OBSDIR [OBSDIR ...] -o OUTDIR
"""
import argparse
import glob
import html
import json
import os
import re
import warnings

import numpy as np

warnings.filterwarnings('ignore')

CUT = 18             # cutout half size [px]
CUT_FRAMES = 10      # frames in the cutout strip
ASSOC = 3.0          # [arcsec] candidates of different methods within this are one
MAX_PER_STEP = 8     # afterglow.ecsv rows taken per step (by S)
DC_UNKNOWN = 1.5     # [mag g-i] colour excess assumed for a candidate of unknown colour (an M dwarf)

STEPCAT = re.compile(r'^(\d{14}-\d{3})-(.+)-([fk])(\d{3})b(\d+)\.ecsv$')
DEEPCAT = re.compile(r'^(\d{14}-\d{3})-deep(\d+)\.ecsv$')


# ---------------------------------------------------------------- reading

def _load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def _f(x, nd=3):
    try:
        x = float(x)
        return round(x, nd) if np.isfinite(x) else None
    except Exception:
        return None


def _xy(ra, dec, ra0, dec0):
    """Tangent-plane offsets [arcsec]."""
    return (np.asarray(ra, float) - ra0) * np.cos(np.radians(dec0)) * 3600, (np.asarray(dec, float) - dec0) * 3600


def read_cat(path, kind):
    """One catalogue: arrays and the meta that matters."""
    from astropy.table import Table
    t = Table.read(path, format='ascii.ecsv')
    if 'FORCED' in t.colnames:
        t = t[~np.asarray(t['FORCED'], bool)]
    m = t.meta
    fl = np.asarray(t['FLAGS']) if 'FLAGS' in t.colnames else np.zeros(len(t), int)
    fw = np.asarray(t['FWHM_IMAGE'], float) if 'FWHM_IMAGE' in t.colnames else np.full(len(t), np.nan)
    mag = np.asarray(np.ma.filled(t['MAG_CALIB'], np.nan), float)
    err = np.asarray(np.ma.filled(t['MAGERR_CALIB'], np.nan), float)
    ok = (fl == 0) & (fw > 0) & np.isfinite(mag) & (err < 0.05)
    nan = np.full(len(t), np.nan)
    return dict(path=path, kind=kind, n=1, jd0=float(m.get('JD', np.nan)), exptime=float(m.get('EXPTIME', 0) or 0),
                airmass=float(m.get('AIRMASS', np.nan) or np.nan), filter=str(m.get('FILTER', '')),
                lim=float(m.get('MAGLIMIT', np.nan) or np.nan), pix=abs(float(m.get('PIXEL', 0) or 0)) or 1.0,
                fwhm_star=float(np.nanmedian(fw[ok])) if ok.sum() >= 5 else float(m.get('FWHM', np.nan) or np.nan),
                ra=np.asarray(t['ALPHA_J2000'], float), dec=np.asarray(t['DELTA_J2000'], float),
                mag=mag, err=err, fwhm=fw, flags=fl,
                ell=np.asarray(t['ELLIPTICITY'], float) if 'ELLIPTICITY' in t.colnames else nan,
                x=np.asarray(t['X_IMAGE'], float) if 'X_IMAGE' in t.colnames else nan,
                y=np.asarray(t['Y_IMAGE'], float) if 'Y_IMAGE' in t.colnames else nan)


def _span(cat, frames, first, count, t0):
    """Time span [s from T0] and mean airmass of a step catalogue from the frames it holds."""
    if first is not None and first + count - 1 < len(frames):
        fs = frames[first:first + count]
        cat['t1'], cat['t2'] = fs[0]['t1'], fs[-1]['t2']
        cat['airmass'] = float(np.nanmean([f['airmass'] for f in fs]))
    elif np.isfinite(cat['jd0']):
        cat['t1'] = (cat['jd0'] - t0) * 86400
        cat['t2'] = cat['t1'] + cat['exptime']
    else:
        cat['t1'] = cat['t2'] = None
    cat['t'] = float(np.sqrt(max(cat['t1'], 1) * max(cat['t2'], 1))) if cat['t1'] is not None else None
    cat['n'] = count


class Obs:
    """One observation (one telescope, one filter): its report, frames and every catalogue."""

    def _relocate(self, p):
        """A path recorded where the run was made, the run since moved (a rerun root renamed): the
        same part under the run's present root (what precedes kin/obs/ in this observation's path)."""
        if not p or os.path.exists(p) or '/kin/obs/' not in self.path:
            return p
        root = self.path.split('/kin/obs/')[0]
        parts = p.strip('/').split('/')
        for i in range(len(parts) - 1):      # the longest tail that exists under the root (a copy
            q = os.path.join(root, *parts[i:])   # pushed to zeus: <root>/phdb-rt/26/1121/x.ecsv)
            if os.path.exists(q) or os.path.exists(q + '.fz'):
                return q
        return p

    def __init__(self, path, trig=None):
        from astropy.time import Time
        from astropy.table import Table
        self.path = path.rstrip('/')
        self.rep = _load(os.path.join(self.path, 'report', 'report.json'), {})
        # a report without its trigger (a rerun before the trigger cache): the other observations'
        self.trig = self.rep.get('trigger') or trig or {}
        self.t0 = Time(self.trig['t0'], format='isot', scale='utc').jd if self.trig.get('t0') else None
        self.frames = []
        for p in sorted(glob.glob(os.path.join(self.path, 'series', '*.json'))):
            r = _load(p)
            if r:
                for k in ('ecsv', 'fits', 'raw'):
                    r[k] = self._relocate(r.get(k))
            if not r or not r.get('ecsv') or not os.path.exists(r['ecsv']):
                continue
            try:
                c = read_cat(r['ecsv'], 'frame')
            except Exception:
                continue
            c['stem'], c['fits'], c['raw'] = r['stem'], r.get('fits'), r.get('raw')
            self.frames.append(c)
        if self.t0 is None and self.frames:
            self.t0 = self.frames[0]['jd0']
        for c in self.frames:
            c['t1'] = (c['jd0'] - self.t0) * 86400
            c['t2'] = c['t1'] + c['exptime']
            c['t'] = (c['t1'] + c['t2']) / 2
        self.site = self.rep.get('site') or '?'
        self.filter = self.rep.get('filter') or (self.frames[0]['filter'] if self.frames else '?')
        self.label = f"{self.site} {self.filter}"
        # step catalogues: single frames re-extracted (b1), bins, deep images; each file once
        self.cats, seen = [], set()
        for p in sorted(glob.glob(os.path.join(self.path, 'step*', '*.ecsv'))):
            b = os.path.basename(p)
            m, d = STEPCAT.match(b), DEEPCAT.match(b)
            if b in seen or not (m or d):
                continue
            try:
                if m:
                    first, count = int(m.group(4)), int(m.group(5))
                    c = read_cat(p, 'single' if count == 1 else 'bin')
                    c['first'] = first
                else:
                    first, count = 0, int(d.group(2))
                    c = read_cat(p, 'deep')
                _span(c, self.frames, first, count, self.t0)
                if c['kind'] == 'single' and first < len(self.frames):
                    c['stem'] = self.frames[first]['stem']
                self.cats.append(c)
                seen.add(b)
            except Exception:
                continue
        try:
            k = Table.read(os.path.join(self.path, 'known.ecsv'), format='ascii.ecsv')
            self.known = (np.asarray(k['RA'], float), np.asarray(k['DEC'], float), np.asarray(k['MAG'], float),
                          np.asarray(k['SRC']).astype(str))
        except Exception:
            self.known = None

    def shift_time(self, sec):
        for c in self.frames + self.cats:
            for k in ('t', 't1', 't2'):
                if c.get(k) is not None:
                    c[k] += sec

    def candidates(self):
        """(ra, dec, source, info) of every method and step."""
        from astropy.table import Table
        out = []
        for c in self.rep.get('candidates') or []:
            out.append((c['ra'], c['dec'], f"{self.label}: report {c.get('kind')} {c.get('cls')} step {c.get('step')}", c))
        for p in sorted(glob.glob(os.path.join(self.path, 'step*', 'afterglow.ecsv'))):
            k = os.path.basename(os.path.dirname(p))
            try:
                t = Table.read(p, format='ascii.ecsv')
            except Exception:
                continue
            if 'S' in t.colnames:
                t.sort('S', reverse=True)
            for r in t[:MAX_PER_STEP]:
                mot = float(r['MOTION'])
                how = 'deep object' if mot == 0 else f'trail, motion {mot:.1f}σ'
                out.append((float(r['RA']), float(r['DEC']),
                            f"{self.label}: afterglow {k} {r['CLASS']} S={float(r['S']):.1f} ({how})",
                            dict(mag_mean=_f(r['MAG_MEAN']), motion=_f(mot, 2))))
        return out


# ---------------------------------------------------------------- candidates and measurements

def associate(cands, radius=ASSOC):
    """Candidates within radius of each other are one: [dict(ra, dec, sources, infos)]."""
    n = len(cands)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    ra = np.array([c[0] for c in cands]); de = np.array([c[1] for c in cands])
    for i in range(n):
        d = np.hypot((ra - ra[i]) * np.cos(np.radians(de[i])), de - de[i]) * 3600
        for j in np.flatnonzero(d < radius):
            parent[root(j)] = root(i)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for g in groups.values():
        rep = [i for i in g if ': report ' in cands[i][2]]
        i0 = rep[0] if rep else g[0]
        out.append(dict(ra=cands[i0][0], dec=cands[i0][1], sources=[cands[i][2] for i in g],
                        infos=[cands[i][3] for i in g]))
    return out


def measure(c, cat):
    """The candidate in one catalogue: a detection within 0.7 FWHM (>= 2"), else the limit; and the
    nearest source within 3 FWHM (whose light a search at this place may have measured)."""
    fwa = (cat['fwhm_star'] if np.isfinite(cat['fwhm_star']) else 3) * cat['pix']
    r = max(2.0, 0.7 * fwa)
    dx, dy = _xy(cat['ra'], cat['dec'], c['ra'], c['dec'])
    d = np.hypot(dx, dy)
    row = dict(kind=cat['kind'], t=cat.get('t'), t1=cat.get('t1'), t2=cat.get('t2'), airmass=cat['airmass'],
               lim=cat['lim'], n=cat['n'], pix=cat['pix'], fwhm_star=cat['fwhm_star'], det=False,
               stem=cat.get('stem'))
    if len(d):
        i = int(np.argmin(d))
        if d[i] <= 3 * fwa and np.isfinite(cat['mag'][i]):
            row['near'] = dict(dist=float(d[i]), mag=float(cat['mag'][i]))
        if d[i] <= r and np.isfinite(cat['mag'][i]):
            row.update(det=True, mag=float(cat['mag'][i]), err=float(cat['err'][i]), fwhm=float(cat['fwhm'][i]),
                       ell=float(cat['ell'][i]), flags=int(cat['flags'][i]), dx=float(dx[i]), dy=float(dy[i]),
                       x=float(cat['x'][i]), y=float(cat['y'][i]),
                       sharp=float(cat['fwhm'][i] / _fwhm_at(cat, cat['mag'][i])))
    return row


def _fwhm_at(cat, mag):
    """Median FWHM of clean sources within 0.75 mag of mag (a faint image is widened by its noise)."""
    g = (cat['flags'] == 0) & (cat['fwhm'] > 0) & (np.abs(cat['mag'] - mag) < 0.75)
    return float(np.median(cat['fwhm'][g])) if g.sum() >= 5 else cat['fwhm_star']


# ---------------------------------------------------------------- field stars

def atlas_gi(ra0, dec0, radius, ras, decs):
    """ATLAS g-i at the given places (NaN where none)."""
    out = np.full(len(ras), np.nan)
    try:
        from pyrt.catalog.catalog import Catalog
        cat = Catalog(ra=ra0, dec=dec0, width=radius, height=radius, mlim=19.0, catalog=Catalog.ATLAS)
        cra, cde = np.asarray(cat['radeg'], float), np.asarray(cat['decdeg'], float)
        g_, r_, i_ = (np.asarray(cat[k], float) for k in ('Sloan_g', 'Sloan_r', 'Sloan_i'))
        gi = g_ - i_
        # a colour no star has (r-i < -0.4 or g-r < -0.5: a bad band, a saturated or blended entry)
        # is no colour: EP 261124a's flare star, a red dwarf of 127 mas/yr, g-r 1.22 but r-i -1.33
        gi[(r_ - i_ < -0.4) | (g_ - r_ < -0.5)] = np.nan
    except Exception:
        return out
    if not len(cra):
        return out
    from scipy.spatial import cKDTree
    cx, cy = _xy(cra, cde, ra0, dec0)
    x, y = _xy(ras, decs, ra0, dec0)
    d, i = cKDTree(np.c_[cx, cy]).query(np.c_[x, y], distance_upper_bound=2.5)
    hit = np.isfinite(d)
    out[hit] = gi[i[hit]]
    return out


class Field:
    """Per observation: field-star astrometric scatter by brightness, airmass slopes, colour term."""

    def __init__(self, obs, nmin=0.7):
        from scipy.spatial import cKDTree
        frames = obs.frames
        self.ok = len(frames) >= 5
        self.cterm = None
        if not self.ok:
            return
        ra0 = obs.trig.get('ra', float(np.median(frames[0]['ra'])))
        dec0 = obs.trig.get('dec', float(np.median(frames[0]['dec'])))
        ref = max(frames, key=lambda f: np.isfinite(f['mag']).sum())
        ok = (ref['flags'] == 0) & np.isfinite(ref['mag']) & (ref['err'] < 0.1)
        rra, rde = ref['ra'][ok], ref['dec'][ok]
        rx, ry = _xy(rra, rde, ra0, dec0)
        M = np.full((len(rra), len(frames)), np.nan)
        P = np.full((len(rra), len(frames), 2), np.nan)
        tree = cKDTree(np.c_[rx, ry])
        for j, f in enumerate(frames):
            g = (f['flags'] == 0) & np.isfinite(f['mag'])
            x, y = _xy(f['ra'][g], f['dec'][g], ra0, dec0)
            if not len(x):
                continue
            d, i = tree.query(np.c_[x, y], distance_upper_bound=max(3.0, 1.5 * f['pix']))
            hit = np.isfinite(d)
            M[i[hit], j] = f['mag'][g][hit]
            P[i[hit], j, 0] = x[hit] - rx[i[hit]]
            P[i[hit], j, 1] = y[hit] - ry[i[hit]]
        keep = np.isfinite(M).mean(axis=1) >= nmin
        self.ra, self.dec, M, P = rra[keep], rde[keep], M[keep], P[keep]
        self.mag = np.nanmedian(M, axis=1)
        self.pscat = np.array([np.hypot(np.nanstd(p[:, 0]), np.nanstd(p[:, 1])) for p in P])
        self.X = np.array([f['airmass'] for f in frames])
        self.dm = M - self.mag[:, None]
        self.slope = np.full(len(M), np.nan)
        for k, m in enumerate(M):
            g = np.isfinite(m) & np.isfinite(self.X)
            if g.sum() >= 5 and np.ptp(self.X[g]) > 0.02:
                self.slope[k] = np.polyfit(self.X[g], m[g] - np.median(m[g]), 1)[0]
        rad = float(np.max(np.hypot(*_xy(self.ra, self.dec, ra0, dec0))) / 3600 * 1.1) if len(self.ra) else 0.3
        self.gi = atlas_gi(ra0, dec0, rad, self.ra, self.dec)
        g = np.isfinite(self.slope) & np.isfinite(self.gi)
        if g.sum() >= 15:
            k = np.polyfit(self.gi[g], self.slope[g], 1)
            res = self.slope[g] - np.polyval(k, self.gi[g])
            self.cterm = dict(k=[float(k[0]), float(k[1])], sigma=float(1.4826 * np.median(np.abs(res))),
                              gi_med=float(np.median(self.gi[g])))

    def scatter_at(self, mag):
        if not self.ok or not len(self.pscat) or mag is None:
            return None
        near = np.abs(self.mag - mag) < 1.0
        return float(np.nanmedian(self.pscat[near])) if near.sum() >= 5 else float(np.nanmedian(self.pscat))


# ---------------------------------------------------------------- evidence

def _wfit(x, y, e):
    w = 1 / np.maximum(e, 0.005) ** 2
    A = np.c_[np.ones_like(x), x]
    M = A.T @ (A * w[:, None])
    if len(x) < 2 or np.ptp(x) == 0 or abs(np.linalg.det(M)) < 1e-12 * max(M[0, 0] * M[1, 1], 1e-300):
        # no spread in x (one time, one airmass): the mean, no slope to speak of
        return np.array([np.sum(w * y) / np.sum(w), 0.0]), np.array([np.sum(w) ** -0.5, np.inf])
    C = np.linalg.inv(M)
    p = C @ (A.T @ (w * y))
    return p, np.sqrt(np.diag(C))


def _chi(m, e):
    w = 1 / np.maximum(e, 0.005) ** 2
    mu = np.sum(w * m) / np.sum(w)
    return float(np.sum(w * (m - mu) ** 2) / max(len(m) - 1, 1))


def concentration(c, obs, nmax=8, nstar=30):
    """Light in the brightest pixel over that within 2 px: the candidate's and the field stars' median
    (in the calibrated frames, where kept)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    def frac(d, x, y):
        x, y = int(round(x)), int(round(y))
        if x < 4 or y < 4 or x >= d.shape[1] - 4 or y >= d.shape[0] - 4:
            return np.nan
        box = d[y - 4:y + 5, x - 4:x + 5].astype(float)
        bg = np.median(np.r_[box[0], box[-1], box[:, 0], box[:, -1]])
        core = box[2:7, 2:7] - bg
        tot = core.sum()
        return float(core.max() / tot) if tot > 0 else np.nan
    fs = [f for f in obs.frames if f.get('fits') and os.path.exists(f['fits'])]
    if not fs:
        return None
    fs = [fs[k] for k in np.unique(np.linspace(0, len(fs) - 1, min(nmax, len(fs))).astype(int))]
    cf, sf = [], []
    for f in fs:
        try:
            d = fits.getdata(f['fits']).astype(float)
            x, y = WCS(fits.getheader(f['fits'])).all_world2pix(c['ra'], c['dec'], 0)
        except Exception:
            continue
        v = frac(d, float(x), float(y))
        if not np.isfinite(v):
            continue
        cf.append(v)
        ok = (f['flags'] == 0) & np.isfinite(f['mag']) & (f['err'] < 0.03)
        o = np.argsort(f['mag'][ok])[np.sum(ok) // 5:][:nstar]
        st = [frac(d, a - 1, b - 1) for a, b in zip(f['x'][ok][o], f['y'][ok][o])]
        st = [q for q in st if np.isfinite(q)]
        if st:
            sf.append(float(np.median(st)))
    if len(cf) < 2 or not sf:
        return None
    return float(np.median(cf)), float(np.median(sf)), len(cf)


def obs_evidence(c, obs, rows, field, gi_cand):
    """For and against from one observation: [(sign, title, text)], numbers."""
    ev, num = [], {}
    L = obs.label
    det = [r for r in rows if r['det']]
    ref = float(np.median([r['mag'] for r in det])) if det else None
    num['detected'] = {k: [sum(r['det'] for r in rows if r['kind'] == k), sum(r['kind'] == k for r in rows)]
                       for k in ('frame', 'single', 'bin', 'deep')}

    # seen where it should be
    found_here = any(src.startswith(L + ':') for src in c['sources'])
    if ref is not None:
        parts, sign = [], None
        for kind, name in (('single', 'frames re-extracted'), ('frame', 'frames'), ('bin', 'bins')):
            deep = [r for r in rows if r['kind'] == kind and np.isfinite(r['lim']) and r['lim'] > ref + 0.5]
            if len(deep) >= 3:
                s = sum(r['det'] for r in deep)
                parts.append(f"{s}/{len(deep)} {name}")
                if sign is None:      # the deepest kind of single measurement decides
                    sign = 1 if s >= 0.8 * len(deep) else (-1 if s < 0.5 * len(deep) else 0)
        if parts:
            ev.append((sign, f'{L}: seen', f"where deep enough to show its {ref:.2f} (+0.5): " + ', '.join(parts)
                       + (' – noise or a stack artefact?' if sign < 0 else ''), 'real'))
    elif found_here:
        n = num['detected']
        ev.append((-1, f'{L}: seen', f"found here, but at its place nothing in {n['frame'][1]} frames, "
                                     f"{n['bin'][1]} bins, {n['deep'][1]} deep images", 'real'))
    else:
        n = num['detected']
        ev.append((0, f'{L}: seen', f"not detected ({n['frame'][1]} frames, {n['bin'][1]} bins, "
                                    f"{n['deep'][1]} deep images; limits on the photometry plot)", 'info'))

    # position: chi2 against S/N and the field's astrometry; fixed to the chip
    sd = [r for r in det if r['kind'] in ('frame', 'single')]
    if len(sd) >= 4:
        dx = np.array([r['dx'] for r in sd]); dy = np.array([r['dy'] for r in sd])
        ast = max(field.scatter_at(ref) or 0.1, 0.05) / np.sqrt(2)
        sig = np.array([np.hypot(0.7 * r['fwhm'] * r['pix'] * max(r['err'], 0.002) / 1.0857, ast) for r in sd])
        w = 1 / sig ** 2
        chi = float((np.sum(w * (dx - np.sum(w * dx) / np.sum(w)) ** 2) + np.sum(w * (dy - np.sum(w * dy) / np.sum(w)) ** 2))
                    / max(2 * len(sd) - 2, 1))
        sc = float(np.hypot(np.std(dx), np.std(dy)))
        num['position'] = dict(scatter=_f(sc, 2), expected=_f(float(np.median(sig)) * np.sqrt(2), 2), chi2=_f(chi, 1))
        ev.append((-1 if chi > 5 else (1 if chi < 2 else 0), f'{L}: position',
                   f"scatter {sc:.2f}″ over {len(sd)} frames, χ²/dof {chi:.1f} against its S/N and the "
                   f"field's astrometry ({np.median(sig) * np.sqrt(2):.2f}″)" + (': it wanders' if chi > 5 else ''), 'real'))
        ph = [r for r in sd if r['kind'] == 'frame' and np.isfinite(r['x'])]
        if len(ph) >= 4:
            s_pix = float(np.hypot(np.std([r['x'] for r in ph]), np.std([r['y'] for r in ph]))) * ph[0]['pix']
            s_sky = float(np.hypot(np.std([r['dx'] for r in ph]), np.std([r['dy'] for r in ph])))
            num['chip'] = dict(pixel=_f(s_pix, 2), sky=_f(s_sky, 2))
            if s_sky > 0.5 and s_pix < s_sky / 3:
                ev.append((-1, f'{L}: fixed to the chip', f"its pixel position scatters {s_pix:.2f}″, its sky position "
                           f"{s_sky:.2f}″ with the field's drift: a detector defect (hot/RTS pixel)", 'real'))

    # light measured off its position
    nr = [r['near'] for r in rows if r.get('near') and not r['det'] and r['kind'] in ('frame', 'single')]
    if found_here and len(nr) >= 3 and len(nr) > len(sd):
        dd = float(np.median([n['dist'] for n in nr])); mm = float(np.median([n['mag'] for n in nr]))
        num['neighbour'] = dict(dist=_f(dd, 1), mag=_f(mm, 2), n=len(nr))
        ev.append((-1, f'{L}: neighbour', f"in {len(nr)} single frames nothing at its place, a source of {mm:.2f} mag "
                                          f"{dd:.1f}″ away: its light may be the neighbour's", 'real'))

    # shape
    sh = [r['sharp'] for r in sd if np.isfinite(r.get('sharp', np.nan))]
    if len(sh) >= 3:
        s = float(np.median(sh))
        num['fwhm_ratio'] = _f(s, 2)
        if not 0.6 <= s <= 1.6:
            ev.append((-1, f'{L}: width', f"FWHM {s:.2f}× that of sources of its brightness in the single frames", 'real'))
    co = concentration(c, obs) if len(sd) >= 3 else None
    if co:
        num['peak_fraction'] = [_f(co[0], 2), _f(co[1], 2)]
        bad = co[0] > 1.8 * co[1]
        ev.append((-1 if bad else 1, f'{L}: concentration',
                   f"{co[0]:.2f} of its light in the brightest pixel, stars {co[1]:.2f} ({co[2]} frames)"
                   + (': a single-pixel event, not a star image' if bad else ''), 'real'))

    # variability and the colour term (single frames if they show it, else bins)
    pts = sd if len(sd) >= 5 else [r for r in det if r['kind'] == 'bin']
    if len(pts) >= 5:
        t = np.array([r['t'] for r in pts], float); m = np.array([r['mag'] for r in pts])
        e = np.hypot(np.array([r['err'] for r in pts]), 0.005); X = np.array([r['airmass'] for r in pts])
        # two photometries (imgproc's frames, the steps' re-extracted frames) differ in their zero:
        # each on its own weighted mean, so only the change over time counts
        kinds = np.array([r['kind'] for r in pts])
        for kd in set(kinds):
            q = kinds == kd
            m[q] -= np.sum(m[q] / e[q] ** 2) / np.sum(1 / e[q] ** 2)
        # a known colour: the field's colour term in airmass taken out before any test (a red star
        # brightens towards the horizon against a calibration made of bluer stars; EP 261221, MCC 446
        # g-i 1.64: chi2/dof 4.3 -> 1.0); its uncertainty (the field's scatter about the relation) added
        m_raw, X_ok = m.copy(), np.isfinite(X)
        # (over a small airmass range the correction is small whatever the slope: no guard needed)
        if field.ok and field.cterm and np.isfinite(gi_cand) and X_ok.sum() >= 5:
            pred = field.cterm['k'][0] * gi_cand + field.cterm['k'][1]
            dXm = np.where(X_ok, X - np.median(X[X_ok]), 0.0)
            m = m - pred * dXm
            e = np.hypot(e, field.cterm['sigma'] * np.abs(dXm))
            num['colour_corrected'] = dict(gi=_f(gi_cand, 2), slope=_f(pred, 4), chi2_raw=_f(_chi(m_raw, e), 2),
                                           chi2_corrected=_f(_chi(m, e), 2),
                                           airmass=[_f(np.min(X[X_ok]), 2), _f(np.max(X[X_ok]), 2)])
        chi = _chi(m, e)
        num['_series'] = dict(t=t, m=m, e=e, raw=m_raw, kind=kinds, X=X)
        lt = np.log10(np.maximum(t, 1))
        (_, b), (_, eb) = _wfit(lt, m, e)
        num['variability'] = dict(chi2_const=_f(chi, 2), mag_per_dex=_f(b), err=_f(eb), points=len(pts))
        zt = b / eb if eb > 0 else 0
        # one exposure carrying it all (a cosmic ray next to the source, a satellite): leave each
        # exposure out in turn (a frame and its re-extraction together)
        one = None
        t1s = np.array([r.get('t1') if r.get('t1') is not None else r['t'] for r in pts], float)
        if chi > 3 and len(np.unique(t1s)) >= 5:
            best = min(((_chi(m[t1s != u], e[t1s != u]), u) for u in np.unique(t1s)), key=lambda x: x[0])
            if best[0] <= max(2.0, chi / 5):
                u = best[1]; k = t1s == u
                off = float(np.median(m[k]) - np.median(m[~k]))
                nb = sum(1 for r in rows if r['kind'] in ('bin', 'deep') and r['det'] and r.get('t1') is not None
                         and r['t1'] <= u <= r['t2'])
                one = dict(t=_f(float(np.median([r['t'] for r, kk in zip(pts, k) if kk])), 0), offset=_f(off, 2),
                           chi2_without=_f(best[0], 2), bins_containing=nb)
                num['one_exposure'] = one
        cc = num.get('colour_corrected')
        ev.append((0 if one else (1 if chi > 3 and abs(zt) > 3 else (-1 if cc and cc['chi2_raw'] > 3 and chi < 2 else 0)),
                   f'{L}: variability',
                   f"χ²/dof {chi:.1f} against a constant, {b:+.3f} ± {eb:.3f} mag per dex of time"
                   + ((' (fading)' if zt > 3 else ' (rising)' if zt < -3 else '') if chi > 2 else '')
                   + (f"; colour-corrected (g−i {cc['gi']:.2f}: {cc['slope']:+.3f} mag per airmass from the field, "
                      f"airmass {cc['airmass'][0]:.2f}–{cc['airmass'][1]:.2f}), uncorrected χ²/dof {cc['chi2_raw']:.1f}"
                      + (': constant once the colour term is out' if cc['chi2_raw'] > 3 and chi < 2 else '') if cc else ''), 'new'))
        if one:
            ev.append((-1, f'{L}: one exposure', f"the change rests on one exposure at +{one['t']:.0f} s ({one['offset']:+.2f} mag "
                       f"against the rest); without it χ²/dof {chi:.1f} → {one['chi2_without']:.1f}"
                       + (f"; it is also in {nb} bin(s)/stack(s) containing that exposure" if nb else '')
                       + ': a cosmic ray or a satellite by the source?', 'new'))
        # an extended source (a galaxy): its aperture magnitude follows the seeing, not the source
        see = np.array([(r.get('fwhm_star') or np.nan) * r['pix'] for r in pts], float)
        fs = np.isfinite(see)
        if (num.get('fwhm_ratio') or 0) > EXTENDED and fs.sum() >= 5 and np.ptp(see[fs]) > 0:
            (_, ss), (_, ess) = _wfit(see[fs] - np.median(see[fs]), m[fs], e[fs])
            chi_s = _chi(m[fs] - ss * (see[fs] - np.median(see[fs])), e[fs])
            rho = float(np.corrcoef(lt[fs], see[fs])[0, 1])
            num['seeing'] = dict(slope=_f(ss, 3), err=_f(ess, 3), chi2_after=_f(chi_s, 2), corr_time_seeing=_f(rho, 2),
                                 range=[_f(np.min(see[fs]), 2), _f(np.max(see[fs]), 2)])
            explained = chi > 2 and abs(ss) > 3 * ess and chi_s < max(1.5, chi / 2)
            ev.append((-1 if explained else 0, f'{L}: seeing',
                       f"extended: {ss:+.3f} ± {ess:.3f} mag per arcsec of seeing ({np.min(see[fs]):.1f}–{np.max(see[fs]):.1f}″, "
                       f"correlated with time {rho:+.2f}); the seeing taken out, χ²/dof {chi:.1f} → {chi_s:.1f}"
                       + (': the change is the seeing in its aperture, not the source' if explained else ''), 'new'))
        good = np.isfinite(X)
        dX = float(np.ptp(X[good])) if good.sum() >= 5 else 0.0
        if field.ok and field.cterm and dX > 0 and not np.isfinite(gi_cand):   # a known colour: corrected above
            k = field.cterm['k']
            known_c = np.isfinite(gi_cand)
            gi_use = gi_cand if known_c else field.cterm['gi_med'] + DC_UNKNOWN
            dc = gi_use - field.cterm['gi_med']
            pred = k[0] * gi_use + k[1]
            amp = abs(k[0] * dc) * dX                       # the most a colour term changes it over the range
            (_, sx), (_, esx) = _wfit(X[good] - np.median(X[good]), m[good], e[good])
            resol = 3 * esx * dX                             # what the points resolve over that range
            ct = dict(airmass=[_f(np.min(X[good]), 2), _f(np.max(X[good]), 2)], field_k=_f(k[0], 4),
                      dcolour=_f(dc, 2), colour_known=bool(known_c), amplitude=_f(amp, 3), resolvable=_f(resol, 3),
                      slope=_f(sx, 3), slope_err=_f(esx, 3), predicted=_f(pred, 3))
            num['colour_term'] = ct
            src = f"g−i {gi_cand:.2f}" if known_c else f"colour unknown, taken {DC_UNKNOWN} redder than the field"
            if amp < resol:
                ev.append((0, f'{L}: colour term', f"not decidable yet: airmass {np.min(X[good]):.2f}–{np.max(X[good]):.2f} "
                           f"changes a colour term by at most {amp:.3f} mag ({src}), the points resolve {resol:.3f}", 'new'))
            else:
                mc = m - pred * (X - np.nanmedian(X))
                chi_c = _chi(mc[good], e[good])
                zx = (sx - pred) / np.hypot(esx, field.cterm['sigma'])
                rho = float(np.corrcoef(lt[good], X[good])[0, 1]) if np.ptp(lt) > 0 else np.nan
                ct.update(chi2_after=_f(chi_c, 2), z=_f(zx, 1), corr_time_airmass=_f(rho, 2))
                explained = chi > 3 and chi_c < max(2.0, chi / 3) and abs(zx) < 3
                ev.append((-1 if explained else (1 if chi_c > 3 and abs(zx) > 3 else 0), f'{L}: colour term',
                           f"airmass {np.min(X[good]):.2f}–{np.max(X[good]):.2f}: {sx:+.3f} ± {esx:.3f} mag per airmass, "
                           f"field stars of its colour ({src}) {pred:+.3f}, {zx:+.1f}σ; the colour term taken out, "
                           f"χ²/dof {chi:.1f} → {chi_c:.1f}" + (': the change is the colour term, not the source' if explained else ''), 'new'))

    if obs.known is not None:
        kra, kde, kmag, ksrc = obs.known
        d = np.hypot((kra - c['ra']) * np.cos(np.radians(c['dec'])), kde - c['dec']) * 3600
        if len(d):
            i = int(np.argmin(d))
            if d[i] < 2.5:
                num['known'] = dict(src=str(ksrc[i]), mag=_f(kmag[i], 2), dist=_f(d[i], 1))
    return ev, num


def global_evidence(c, obs_list):
    ev = []
    rep = next((i for i in c['infos'] if i and 'kind' in i), {})
    tr = obs_list[0].trig
    db = rep.get('dist_box')
    if db is None and tr.get('ra') is not None and tr.get('errorbox_arcmin'):
        d = np.hypot((c['ra'] - tr['ra']) * np.cos(np.radians(tr['dec'])), c['dec'] - tr['dec']) * 60
        db = round(float(d / tr['errorbox_arcmin']), 2)
    c['dist_box'] = db
    if db is not None:
        ev.append((1 if db <= 1 else (0 if db <= 2 else -1), 'error box', f"{db} error-box radii from the position", 'where'))
    ev.append((0, 'found by', '; '.join(c['sources']), 'info'))
    k = rep.get('known')
    if k:
        ev.append((-1, 'catalogue', f"{k.get('src')} {k.get('mag')} at {k.get('dist_arcsec')}″", 'new'))
    elif c.get('known'):
        k = c['known']
        ev.append((-1, 'catalogue', f"{k['src']} {k['mag']} at {k['dist']}″", 'new'))
    elif rep.get('kind') != 'flare':
        ev.append((1, 'catalogue', "nothing in the observations' catalogues (ATLAS, Gaia, PS1) at its place", 'new'))
    if rep.get('vsx'):
        ev.append((-1, 'catalogue', f"VSX: {rep['vsx']}", 'new'))
    if rep.get('catmag') is not None:
        ev.append((0, 'catalogue', f"catalogue magnitude {rep['catmag']}, excess {rep.get('excess')} ± {rep.get('excess_err')}", 'new'))
    if rep.get('pm'):
        ev.append((0, 'catalogue', f"proper motion {rep['pm']:.0f} mas/yr" + (', red' if rep.get('red') else ''), 'info'))
    if rep.get('demoted'):
        ev.append((-1, 'report', f"demoted: {rep['demoted']}", 'new'))
    return ev


# ---------------------------------------------------------------- plots

MK = {'frame': ('o', 4), 'single': ('.', 6), 'bin': ('s', 6), 'deep': ('D', 8)}
EXTENDED = 1.4   # FWHM against sources of its brightness above which it counts as extended
ARCHIVE = 'https://alasky.cds.unistra.fr/hips-image-services/hips2fits'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11})
    return plt


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=100)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return name


def plot_candidate(c, per_obs, out, n):
    """Separate figures: photometry (full width), airmass, colour term, shape, position."""
    plt = _plt()
    names = []
    # every measurement
    fig, a = plt.subplots(figsize=(13, 5.5))
    for j, (obs, rows, field, gi, ev, num) in enumerate(per_obs):
        col = f'C{j}'
        for kind, (mk, ms) in MK.items():
            d = [r for r in rows if r['kind'] == kind and r['det'] and r['t']]
            u = [r for r in rows if r['kind'] == kind and not r['det'] and r['t'] and np.isfinite(r['lim'])]
            if d:
                a.errorbar([r['t'] for r in d], [r['mag'] for r in d], [r['err'] for r in d], fmt=mk, ms=ms,
                           color=col, alpha=0.8, label=f"{obs.label}: {kind}")
                if kind in ('bin', 'deep'):
                    a.hlines([r['mag'] for r in d], [max(r['t1'], 1) for r in d], [r['t2'] for r in d], color=col, lw=1)
            if u and kind in ('frame', 'bin', 'deep'):
                a.plot([r['t'] for r in u], [r['lim'] for r in u], 'v', ms=ms, color=col, alpha=0.3)
    a.set_xscale('log'); a.invert_yaxis(); a.set_xlabel('t − T0 [s]'); a.set_ylabel('mag')
    a.set_title('every measurement: ○ frame  · frame re-extracted  □ bin  ◇ deep;  ▽ limit where not seen')
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8, ncol=3, loc='best')
    a.grid(alpha=0.3)
    names.append(_save(fig, out, f'cand{n:02d}-lc.png'))

    # what the variability test sees: each photometry about its own mean, the colour term out
    ser = [(j, o, num['_series'], num.get('colour_corrected')) for j, (o, _r, _f, _g, _e, num) in enumerate(per_obs)
           if num.get('_series') is not None]
    if ser:
        fig, a = plt.subplots(figsize=(13, 4.5))
        for j, o, sv, cc in ser:
            for kd in sorted(set(sv['kind'])):
                q = sv['kind'] == kd
                mk, ms = MK.get(kd, ('o', 4))
                a.errorbar(sv['t'][q], sv['m'][q], sv['e'][q], fmt=mk, ms=ms, color=f'C{j}', alpha=0.8,
                           label=f"{o.label}: {kd}" + (" (colour term out)" if cc else ''))
                if cc:
                    a.plot(sv['t'][q], sv['raw'][q], mk, ms=ms, mfc='none', color=f'C{j}', alpha=0.35)
        a.axhline(0, color='0.5', lw=0.8)
        a.set_xscale('log'); a.invert_yaxis(); a.set_xlabel('t − T0 [s]'); a.set_ylabel('mag − mean of its photometry')
        a.set_title('what the variability test sees (hollow: before the colour term is taken out)')
        a.legend(fontsize=8, ncol=3, loc='best'); a.grid(alpha=0.3)
        names.append(_save(fig, out, f'cand{n:02d}-var.png'))

    best = max(per_obs, key=lambda p: sum(r['det'] and r['kind'] in ('frame', 'single') for r in p[1]))
    obs, rows, field, gi, ev, num = best
    d = [r for r in rows if r['det'] and r['kind'] in ('frame', 'single') and np.isfinite(r['airmass'])]
    ct = num.get('colour_term')
    # against airmass
    if d and field.ok:
        fig, a = plt.subplots(figsize=(6.5, 5))
        edges = np.linspace(np.nanmin(field.X), np.nanmax(field.X), 9)
        mid, lo, md, hi = [], [], [], []
        for x0, x1 in zip(edges[:-1], edges[1:]):
            g = (field.X >= x0) & (field.X <= x1)
            v = field.dm[:, g].ravel(); v = v[np.isfinite(v)]
            if len(v) > 10:
                mid.append((x0 + x1) / 2); lo.append(np.percentile(v, 16)); md.append(np.median(v)); hi.append(np.percentile(v, 84))
        if mid:
            a.fill_between(mid, lo, hi, color='0.88', label='field stars 16–84 %'); a.plot(mid, md, color='0.5')
        m = np.array([r['mag'] for r in d]); X = np.array([r['airmass'] for r in d])
        sc = a.scatter(X, m - np.median(m), c=np.log10(np.maximum([r['t'] for r in d], 1)), s=18, cmap='viridis',
                       label='candidate')
        fig.colorbar(sc, ax=a).set_label('log (t − T0)')
        cc = num.get('colour_corrected')
        pr = ct['predicted'] if ct and ct.get('predicted') is not None else (cc['slope'] if cc else None)
        if pr is not None:
            xx = np.array([X.min(), X.max()])
            a.plot(xx, pr * (xx - np.median(X)), 'r--', lw=1.5,
                   label='colour term of its colour' + (f" (g−i {cc['gi']:.2f})" if cc else ' (colour assumed)'))
        a.invert_yaxis(); a.set_xlabel('airmass'); a.set_ylabel('mag − median')
        a.set_title(f'{obs.label}: brightness against airmass'); a.legend(fontsize=8); a.grid(alpha=0.3)
        names.append(_save(fig, out, f'cand{n:02d}-airmass.png'))
    # slope against colour
    g = (np.isfinite(field.slope) & np.isfinite(field.gi)) if field.ok else np.array([], bool)
    if g.sum() >= 10:
        fig, a = plt.subplots(figsize=(6.5, 5))
        a.scatter(field.gi[g], field.slope[g], s=10, color='0.6', label='field stars')
        if field.cterm:
            xx = np.linspace(np.nanmin(field.gi[g]), np.nanmax(field.gi[g]), 5)
            a.plot(xx, np.polyval(field.cterm['k'], xx), color='C0', lw=1.5, label='field fit')
        if ct and np.isfinite(gi):
            a.errorbar([gi], [ct['slope']], [ct['slope_err']], fmt='*', ms=16, color='C3', label='candidate')
        a.set_xlabel('ATLAS g − i'); a.set_ylabel('mag per airmass'); a.set_title(f'{obs.label}: airmass slope against colour')
        a.legend(fontsize=8); a.grid(alpha=0.3)
        names.append(_save(fig, out, f'cand{n:02d}-colour.png'))
    # shape
    fig, a = plt.subplots(figsize=(6.5, 5))
    for j, (o, rows_, *_r) in enumerate(per_obs):
        dd = [r for r in rows_ if r['det'] and r['kind'] in ('frame', 'single') and np.isfinite(r.get('sharp', np.nan))]
        if dd:
            a.plot([r['t'] for r in dd], [r['sharp'] for r in dd], 'o', ms=4, color=f'C{j}', label=f'{o.label}: FWHM / sources of its mag')
            a.plot([r['t'] for r in dd], [r['ell'] for r in dd], 'x', ms=4, color=f'C{j}', alpha=0.5)
    a.axhline(1, color='0.6', lw=0.8)
    a.set_xscale('log'); a.set_xlabel('t − T0 [s]'); a.set_title('shape (× ellipticity)'); a.grid(alpha=0.3)
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8)
        names.append(_save(fig, out, f'cand{n:02d}-shape.png'))
    else:
        plt.close(fig)
    # position
    fig, a = plt.subplots(figsize=(6.5, 5))
    lim, any_ = 2.0, False
    for j, (o, rows_, *_r) in enumerate(per_obs):
        dd = [r for r in rows_ if r['det'] and r['kind'] in ('frame', 'single')]
        if dd:
            any_ = True
            dx = [r['dx'] for r in dd]; dy = [r['dy'] for r in dd]
            a.plot(dx, dy, 'o', ms=4, color=f'C{j}', alpha=0.7, label=o.label)
            lim = max(lim, float(np.max(np.abs(np.r_[dx, dy]))) * 1.2)
        nr = [r['near'] for r in rows_ if r.get('near') and not r['det'] and r['kind'] in ('frame', 'single')]
        if nr:
            a.add_patch(plt.Circle((0, 0), float(np.median([q['dist'] for q in nr])), fill=False, color=f'C{j}', ls=':'))
    if any_:
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect('equal'); a.grid(alpha=0.3)
        a.set_xlabel('ΔRA [″]'); a.set_ylabel('ΔDec [″]'); a.set_title('position in single frames (dotted: a neighbour)')
        a.legend(fontsize=8)
        names.append(_save(fig, out, f'cand{n:02d}-pos.png'))
    else:
        plt.close(fig)
    return names


def _ecsv_wcs(path):
    """The WCS imgproc solved for a frame, from its ECSV's meta (and the image size)."""
    from astropy.io import fits
    from astropy.table import Table
    from astropy.wcs import WCS
    m = Table.read(path, format='ascii.ecsv').meta
    h = fits.Header()
    for k, v in m.items():
        if isinstance(v, (str, int, float)) and len(k) <= 8 and re.match(r'^(CTYPE|CRVAL|CRPIX|CD\d|CDELT|CUNIT|PC\d|PV\d|A_|B_|AP_|BP_|LONPOLE|LATPOLE|RADESYS|EQUINOX)', k) \
                and not k.endswith('T'):
            h[k] = v
    return WCS(h), (m.get('IMAGEH') or m.get('NAXIS2')), (m.get('IMAGEW') or m.get('NAXIS1'))


def _section(s):
    m = re.match(r'\[(\d+):(\d+),(\d+):(\d+)\]', str(s or ''))
    return tuple(int(x) for x in m.groups()) if m else None


def _image_cut(path, ra, dec, half=CUT, wcs_from=None, wcs=None):
    """(cutout, its WCS) of an image around ra, dec; None if outside.  wcs_from: an ECSV whose WCS
    to use (a raw frame: cut to its DATASEC first, as calibration does)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(path) as h:
        k = next(i for i, x in enumerate(h) if x.data is not None and x.data.ndim == 2)
        d = h[k].data
        if wcs_from:
            w, ny, nx = _ecsv_wcs(wcs_from)
            sec = _section(h[k].header.get('DATASEC'))
            if sec and (ny, nx) != d.shape:
                d = d[sec[2] - 1:sec[3], sec[0] - 1:sec[1]]
            if ny and nx and d.shape != (int(ny), int(nx)):
                return None
        elif wcs is not None:
            w = wcs
        else:
            w = WCS(h[k].header)
        x, y = w.all_world2pix(ra, dec, 0)
        x, y = int(round(float(x))), int(round(float(y)))
        if not (0 <= x < d.shape[1] and 0 <= y < d.shape[0]):
            return None
        # always the full square with the place in its centre: what the chip does not cover is
        # blank (NaN), so the circle and the archive's view stay on the place at the chip's edge
        cut = np.full((2 * half + 1, 2 * half + 1), np.nan)
        y0, x0 = max(0, y - half), max(0, x - half)
        y1, x1 = min(d.shape[0], y + half + 1), min(d.shape[1], x + half + 1)
        cut[y0 - (y - half):y1 - (y - half), x0 - (x - half):x1 - (x - half)] = d[y0:y1, x0:x1]
        wc = w.deepcopy()
        wc.wcs.crpix = wc.wcs.crpix - np.array([x - half, y - half])
        if wc.sip is not None:
            wc.sip = type(wc.sip)(wc.sip.a, wc.sip.b, wc.sip.ap, wc.sip.bp, wc.wcs.crpix)
        return cut, wc


def archive_cut(c, wcs, shape, path):
    """The archive's view of the same piece of sky, in the cutout's own projection (hips2fits:
    Pan-STARRS colour north of -30, DSS2 colour south)."""
    import urllib.parse
    import urllib.request
    if os.path.exists(path):
        return path
    hips = 'CDS/P/PanSTARRS/DR1/color-i-r-g' if c['dec'] > -29.5 else 'CDS/P/DSS2/color'
    scale = 4   # the archive at 4x our sampling
    M = wcs.celestial.pixel_scale_matrix / scale          # deg per archive pixel (CD), any PC/CDELT form
    cx, cy = (shape[1] - 1) / 2, (shape[0] - 1) / 2       # the cutout's centre, 0-based
    ra_c, de_c = wcs.celestial.all_pix2world(cx, cy, 0)
    hdr = dict(NAXIS=2, NAXIS1=shape[1] * scale, NAXIS2=shape[0] * scale, CTYPE1='RA---TAN', CTYPE2='DEC--TAN',
               CRVAL1=float(ra_c), CRVAL2=float(de_c), CRPIX1=shape[1] * scale / 2 + 0.5, CRPIX2=shape[0] * scale / 2 + 0.5,
               CD1_1=float(M[0, 0]), CD1_2=float(M[0, 1]), CD2_1=float(M[1, 0]), CD2_2=float(M[1, 1]))
    q = urllib.parse.urlencode(dict(hips=hips, wcs=json.dumps(hdr, default=float), format='jpg', stretch='asinh'))
    try:
        with urllib.request.urlopen(f'{ARCHIVE}?{q}', timeout=60) as r, open(path, 'wb') as f:
            f.write(r.read())
        return path
    except Exception:
        return None


def _deep_cut(obs, ra, dec, nmax=60):
    """Our own deep view: the last step's deep image (on the observation's grid), else the mean of
    the frames projected onto that grid (proj/)."""
    from astropy.io import fits as _fits
    from astropy.wcs import WCS as _WCS
    for dp in sorted(glob.glob(os.path.join(obs.path, 'step[0-9][0-9]', 'deep.fits')))[-1:]:
        try:
            hd = _fits.getheader(dp)
            w = _WCS(hd) if hd.get('CTYPE1') else _WCS(_fits.Header.fromtextfile(os.path.join(obs.path, 'skel.hdr')))
            r = _image_cut(dp, ra, dec, wcs=w)
            if r is not None:
                return r[0] - np.nanmedian(r[0]), r[1], f"step {os.path.basename(os.path.dirname(dp))[4:]}"
        except Exception:
            pass
    ps = sorted(glob.glob(os.path.join(obs.path, 'proj', '*.fits')))
    if not ps:
        return None
    ps = [ps[k] for k in np.unique(np.linspace(0, len(ps) - 1, min(nmax, len(ps))).astype(int))]
    from astropy.io import fits
    from astropy.wcs import WCS
    try:      # the projected frames carry no WCS: the observation's grid does
        grid = WCS(fits.Header.fromtextfile(os.path.join(obs.path, 'skel.hdr')))
    except Exception:
        return None
    acc, w0 = [], None
    for p in ps:
        try:
            r = _image_cut(p, ra, dec, wcs=grid)
        except Exception:
            continue
        if r is None or (acc and r[0].shape != acc[0].shape):
            continue
        acc.append(r[0] - np.nanmedian(r[0])); w0 = w0 or r[1]
    if len(acc) < 2:
        return None
    return np.nanmean(acc, axis=0), w0, len(acc)


def plot_cutouts(c, obs, out, n, j, nmax=CUT_FRAMES):
    """One strip per observation: archive (same projection), our deep view, the frames over time."""
    plt = _plt()
    srcs = [f for f in obs.frames if f.get('fits') and os.path.exists(f['fits'])]
    raw = not srcs
    if raw:   # the calibrated frames are gone (the runner's cleanup): the raw ones with imgproc's WCS
        srcs = []
        for f in obs.frames:
            for q in (f.get('raw'), (f.get('raw') or '') + '.fz', (f.get('raw') or '')[:-3] if (f.get('raw') or '').endswith('.fz') else None):
                if q and os.path.exists(q):
                    f['raw'] = q
                    srcs.append(f)
                    break
    deep = _deep_cut(obs, c['ra'], c['dec'])
    if not srcs and deep is None:
        return None
    panels = []
    ref_wcs = ref_shape = None
    if deep is not None:
        ref_wcs, ref_shape = deep[1], deep[0].shape
        panels.append(('deep', deep[0], f"our deep ({deep[2]})" if isinstance(deep[2], str) else f"our deep ({deep[2]} frames)"))
    idx = np.unique(np.linspace(0, len(srcs) - 1, min(nmax, len(srcs))).astype(int)) if srcs else []
    for i in idx:
        f = srcs[i]
        try:
            r = _image_cut(f['raw'], c['ra'], c['dec'], wcs_from=f['path']) if raw else _image_cut(f['fits'], c['ra'], c['dec'])
        except Exception:
            r = None
        if r is None:
            continue
        if ref_wcs is None:
            ref_wcs, ref_shape = r[1], r[0].shape
        panels.append(('frame', r[0], f"+{f['t']:.0f} s" + (' raw' if raw else '')))
    arch = archive_cut(c, ref_wcs, ref_shape, os.path.join(out, f'cand{n:02d}-arch{j}.jpg')) if ref_wcs is not None else None
    if not panels:      # outside this telescope's field
        return None
    k = len(panels) + (1 if arch else 0)
    fig, ax = plt.subplots(1, k, figsize=(2.3 * k, 2.6))
    ax = np.atleast_1d(ax)
    i0 = 0
    if arch:
        import matplotlib.image as mpimg
        ax[0].imshow(mpimg.imread(arch), origin='upper')
        sz = mpimg.imread(arch).shape
        ax[0].add_patch(plt.Circle((sz[1] / 2, sz[0] / 2), 4 * sz[1] / ref_shape[1], fill=False, color='w', lw=1))
        ax[0].set_title('PS1' if c['dec'] > -29.5 else 'DSS2', fontsize=9)
        i0 = 1
    for a, (kind, cut, title) in zip(ax[i0:], panels):
        lo, hi = np.nanpercentile(cut, [5, 99.5])
        cm = plt.get_cmap('gray_r').copy(); cm.set_bad('#d8e4f0')       # off the chip
        a.imshow(cut, origin='lower', cmap=cm, vmin=lo, vmax=hi)
        a.add_patch(plt.Circle((cut.shape[1] / 2 - 0.5, cut.shape[0] / 2 - 0.5), 4, fill=False, color='r', lw=1))
        a.set_title(title, fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    # (the archive's jpg has its rows top-down: origin='upper' puts it as our origin='lower' cutouts,
    # checked by cross-correlation against our deep image on SBT and D50, opposite parities)
    fig.suptitle(f"{obs.label}  (same orientation in all panels)", fontsize=10)
    return _save(fig, out, f'cand{n:02d}-cut{j}.png')


# ---------------------------------------------------------------- pages

CSS = """body{font-family:sans-serif;margin:1.5em;max-width:1400px}table{border-collapse:collapse}
td,th{padding:3px 8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.grid img{width:100%}.p{color:#080}.m{color:#b00}.z{color:#666}.badge{font-size:82%;margin-right:.5em;white-space:nowrap}img{max-width:100%}"""
SIGN = {1: ('p', '✔'), -1: ('m', '✘'), 0: ('z', '·')}


def _head(title):
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>"


def _badges(ev):
    return ' '.join(f"<span class='badge {SIGN[s][0]}' title='{html.escape(x)}'>{SIGN[s][1]} {html.escape(t)}</span>"
                    for s, t, x, k in ev if s)


def _all_ev(it):
    return it['gev'] + [e for p in it['per_obs'] for e in p[4]]


PLOT_TOP = 25      # candidates drawn (plots, cutouts): the best by score; the rest have their page only


def build(paths, out, link=None, plot_top=PLOT_TOP):
    """The evidence pages of one trigger's observations into out/.  link(obs) -> the URL of the
    observation's own page (trigweb's), shown in the index."""
    trig = next((t for t in (_load(os.path.join(p.rstrip('/'), 'report', 'report.json'), {}).get('trigger')
                             for p in paths) if t), None)
    obs_list = [o for o in (Obs(p, trig) for p in paths) if o.frames or o.cats]
    if not obs_list:      # observed, nothing measured (no solved frame, no catalogue): say so
        os.makedirs(out, exist_ok=True)
        tr = trig or {}
        with open(os.path.join(out, 'index.html'), 'w') as f:
            f.write(_head(tr.get('name') or 'evidence') + f"<h2>{html.escape(tr.get('name') or '')}</h2><p>"
                    + ', '.join(html.escape(os.path.basename(p.rstrip('/'))) for p in paths)
                    + ": no catalogue of any frame (none solved or measured): no candidates to weigh.</p></body></html>")
        with open(os.path.join(out, 'evidence.json'), 'w') as f:
            json.dump(dict(schema='asarina-evidence/1', trigger=tr, observations=[], candidates=[]), f, indent=1)
        return []
    t0 = obs_list[0].t0
    for o in obs_list[1:]:      # one time axis: the first observation's T0
        if o.t0 and t0 and abs(o.t0 - t0) > 1e-7:
            o.shift_time((o.t0 - t0) * 86400)
    fields = {o.path: Field(o) for o in obs_list}
    cands = associate([x for o in obs_list for x in o.candidates()])
    os.makedirs(out, exist_ok=True)
    items = []
    for n, c in enumerate(cands, 1):
        gi = atlas_gi(c['ra'], c['dec'], 0.01, np.array([c['ra']]), np.array([c['dec']]))[0]
        per_obs = []
        for o in obs_list:
            rows = [measure(c, cat) for cat in o.frames + o.cats]
            ev, num = obs_evidence(c, o, rows, fields[o.path], gi)
            if num.get('known') and not c.get('known'):
                c['known'] = num['known']
            per_obs.append((o, rows, fields[o.path], gi, ev, num))
        gev = global_evidence(c, obs_list)
        # extended in more than one observation: an extended object (a galaxy, or something on one),
        # its width no argument against reality, and no magnitude of ours comparable with a survey's
        ext = [p[0].label for p in per_obs if (p[5].get('fwhm_ratio') or 0) > EXTENDED]
        sharp = [p[0].label for p in per_obs if 0 < (p[5].get('fwhm_ratio') or 0) <= 1.2]
        if len(ext) >= 2 and len(ext) > len(sharp):
            for p in per_obs:
                p[4][:] = [(0, w, t + ' – as in the others: extended', k) if w.endswith(': width') and sg < 0
                           else (sg, w, t, k) for sg, w, t, k in p[4]]
            gev.append((1, 'extended', f"wider than stars in {', '.join(ext)}: an extended object (a galaxy, or a "
                        f"source on one); our aperture magnitudes cannot be compared with a survey's", 'real'))
            gev.append((0, 'extended', 'a transient on a galaxy is possible: the nucleus or an offset point source '
                        'would show as a change against the galaxy, not as the galaxy itself', 'new'))
        it = dict(n=n, c=c, gi=gi, gev=gev, per_obs=per_obs, cuts=[],
                  ndet={o.label: sum(r['det'] for r in rows) for o, rows, *_ in per_obs},
                  nall={o.label: len(rows) for o, rows, *_ in per_obs})
        it['real'] = sum(s for s, _, _, k in _all_ev(it) if k == 'real')
        it['new'] = sum(s for s, _, _, k in _all_ev(it) if k == 'new')
        it['score'] = it['real'] + it['new']
        it['plots'] = []
        items.append(it)
    for rank, it in enumerate(sorted(items, key=lambda i: -i['score'])):
        if rank < plot_top:
            it['plots'] = plot_candidate(it['c'], it['per_obs'], out, it['n'])
            for j, o in enumerate(obs_list):
                p = plot_cutouts(it['c'], o, out, it['n'], j)
                if p:
                    it['cuts'].append(p)
        else:
            it['unplotted'] = plot_top
        write_cand_page(out, it)
    write_index(out, obs_list, items, link)
    with open(os.path.join(out, 'evidence.json'), 'w') as f:
        json.dump(to_json(obs_list, items), f, indent=1, default=lambda x: _f(x, 4))
    return items


def to_json(obs_list, items):
    """The collection for whoever reads it next (an AI drafting the GCN): plain facts and numbers."""
    obs = []
    for o in obs_list:
        obs.append(dict(label=o.label, site=o.site, filter=o.filter, report_status=o.rep.get('status'),
                        frames=len(o.frames),
                        t_first=_f(min((f['t1'] for f in o.frames), default=np.nan), 0),
                        t_last=_f(max((f['t2'] for f in o.frames), default=np.nan), 0),
                        steps=[{k: s.get(k) for k in ('step', 't_first', 't_last', 'deep_limit', 'bin_limit', 'fwhm_arcsec',
                                                      'airmass', 'moon_illum', 'moon_dist_deg', 'sky_mag_arcsec2')}
                               for s in o.rep.get('steps') or []]))
    cands = []
    for it in sorted(items, key=lambda i: -i['score']):
        c = it['c']
        cands.append(dict(id=it['n'], ra=_f(c['ra'], 6), dec=_f(c['dec'], 6), dist_box=c.get('dist_box'),
                          found_by=c['sources'], score=it['score'],
                          real=it['real'], new=it['new'],
                          evidence=[dict(sign=s, what=t, text=x, question=k) for s, t, x, k in _all_ev(it)],
                          numbers={p[0].label: {k: v for k, v in p[5].items() if not k.startswith('_')}
                                   for p in it['per_obs']}))
    return dict(schema='asarina-evidence/1', trigger=obs_list[0].trig, observations=obs, candidates=cands)


def write_index(out, obs_list, items, link=None):
    tr = obs_list[0].trig
    h = [_head(tr.get('name') or 'evidence')]
    h.append(f"<h2>{html.escape(tr.get('name') or '')}</h2><p>T0 {tr.get('t0')}, RA {tr.get('ra')} Dec {tr.get('dec')}, "
             f"error box {tr.get('errorbox_arcmin')}′.  Every candidate of every telescope, the evidence for and against it; "
             f"the ratings are the reports', the evidence advisory, nothing here verified.</p>")
    h.append("<table><tr><th>observation</th><th>frames</th><th>t − T0</th><th>deepest</th><th>report</th></tr>")
    for o in obs_list:
        st = o.rep.get('steps') or []
        dl = max((s.get('deep_limit') or 0 for s in st), default=None)
        t1 = min((f['t1'] for f in o.frames), default=np.nan); t2 = max((f['t2'] for f in o.frames), default=np.nan)
        u = link(o) if link else None
        lab = f"<a href='{html.escape(u)}'>{html.escape(o.label)}</a>" if u else html.escape(o.label)
        h.append(f"<tr><td>{lab}</td><td>{len(o.frames)}</td><td>{t1:.0f}–{t2:.0f} s</td><td>{dl}</td>"
                 f"<td>{o.rep.get('status')}</td></tr>")
    both = [it for it in items if it['real'] > 0 and it['new'] > 0]
    h.append("</table><p><b>Real and new: " + (', '.join(f"<a href='cand{it['n']:02d}.html'>#{it['n']}</a> "
             f"(real {it['real']:+d}, new {it['new']:+d}, {it['c'].get('dist_box')} box)" for it in
             sorted(both, key=lambda i: -i['new'])) if both else 'none') + "</b></p>")
    h.append("<h3>candidates</h3><table><tr><th>#</th><th>real</th><th>new</th><th>box</th><th>found by</th>"
             "<th>detections</th><th>is it real? (not an artefact)</th><th>is it new? (a transient)</th></tr>")
    for it in sorted(items, key=lambda i: -i['score']):
        c = it['c']
        found = ' | '.join(s.split(': ', 1)[1] if ': ' in s else s for s in c['sources'])
        dets = ', '.join(f"{k} {v}/{it['nall'][k]}" for k, v in it['ndet'].items())
        ev = _all_ev(it)
        h.append(f"<tr><td><a href='cand{it['n']:02d}.html'>{it['n']}</a></td><td>{it['real']:+d}</td><td>{it['new']:+d}</td>"
                 f"<td>{c.get('dist_box')}</td><td class=z>{html.escape(found[:160])}</td><td>{html.escape(dets)}</td>"
                 f"<td>{_badges([e for e in ev if e[3] == 'real'])}</td><td>{_badges([e for e in ev if e[3] == 'new'])}</td></tr>")
    h.append("</table><p class=z>real / new: the sums of the signs (for − against) on each question; detections: catalogues showing it / "
             "all catalogues (frames, re-extracted frames, bins, deep images).</p></body></html>")
    with open(os.path.join(out, 'index.html'), 'w') as f:
        f.write('\n'.join(h))


def write_cand_page(out, it):
    c = it['c']
    h = [_head(f"candidate {it['n']}"), "<p><a href='index.html'>← all candidates</a></p>"]
    h.append(f"<h2>#{it['n']} RA {c['ra']:.5f} Dec {c['dec']:.5f} <span class=z>real {it['real']:+d}, new {it['new']:+d}"
             + (f", ATLAS g−i {it['gi']:.2f}" if np.isfinite(it['gi']) else '') + "</span></h2><table>")
    for q, name in (('where', 'where'), ('real', 'is it real? (not an artefact)'), ('new', 'is it new? (a transient)'), ('info', 'more')):
        evq = [e for e in _all_ev(it) if e[3] == q]
        if evq:
            h.append(f"<tr><th colspan=3>{name}</th></tr>")
        for s, t, x, k in evq:
            h.append(f"<tr><td class={SIGN[s][0]}>{SIGN[s][1]}</td><td>{html.escape(t)}</td><td>{html.escape(x)}</td></tr>")
    h.append("</table>")
    if it.get('unplotted'):
        h.append(f"<p class=z>not drawn: only the first {it['unplotted']} candidates by score are</p>")
    else:
        h += [f"<p><img src='{cu}'></p>" for cu in it['cuts']] or ["<p class=z>calibrated frames not kept: no cutouts</p>"]
    pl = it['plots']
    wide = [p for p in pl if p.endswith(('-lc.png', '-var.png'))]
    h += [f"<p><img src='{p}' style='width:100%'></p>" for p in wide]
    h.append("<div class=grid>")
    h += [f"<img src='{p}'>" for p in pl if p not in wide]
    h.append("</div><h3>numbers</h3><table>")
    for o, rows, field, gi, ev, num in it['per_obs']:
        for k, v in num.items():
            if k.startswith('_'):
                continue
            h.append(f"<tr><td>{html.escape(o.label)}</td><td>{html.escape(k)}</td><td><code>{html.escape(json.dumps(v, default=lambda x: _f(x, 4)))}</code></td></tr>")
    h.append("</table></body></html>")
    with open(os.path.join(out, f"cand{it['n']:02d}.html"), 'w') as f:
        f.write('\n'.join(h))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('obs', nargs='+', help='observation directories of one trigger')
    ap.add_argument('-o', '--out', required=True)
    a = ap.parse_args(argv)
    items = build(a.obs, a.out)
    for it in sorted(items, key=lambda i: -i['score']):
        print(f"{it['n']:3d} real {it['real']:+3d} new {it['new']:+3d} box {it['c'].get('dist_box')} | "
              + '; '.join(f"{'+' if s > 0 else '-'}{t}" for s, t, _, k in _all_ev(it) if s))
    print('->', a.out)


if __name__ == '__main__':
    main()
