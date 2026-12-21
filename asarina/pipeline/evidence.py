#!/usr/bin/env python3
"""asarina-evidence: candidate-centred evidence pages of one trigger observation (prototype).

The report (report/report.json) is organised by the search steps.  This page is organised by the
candidates: for each one it collects what speaks for and against it, from every single frame of
the observation (series/*.json -> the frame's ECSV, its calibrated FITS):

  - photometry in every frame, an upper limit where it is not detected, the report's bins over it;
  - brightness against airmass, beside that of field stars of similar brightness: a red star
    follows the airmass (colour term) where a fading source follows the time;
  - the shape (FWHM over that of the stars in the same frame, ellipticity): a hot pixel or a
    cosmic ray is far sharper than any star;
  - position scatter against what its S/N allows: noise wanders;
  - the fraction of frames deep enough to show it that do show it: noise is seen only sometimes;
  - catalogues and the report's own rules (known, VSX, proper motion, colour, why demoted).

Nothing here changes the report, its verdict, the web page or Telegram.

  python3 -m asarina.pipeline.evidence OBSDIR [-o OUTDIR] [--max-cands N]
"""
import argparse
import glob
import html
import json
import os
import warnings

import numpy as np

warnings.filterwarnings('ignore')

CUT = 18            # cutout half size (pixels)
CUT_FRAMES = 10     # frames in the cutout strip
MAX_CANDS = 12


# ---------------------------------------------------------------- data

def _load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def frames_of(obs):
    """The observation's frames in time order: series/*.json records (stem, ecsv, fits, ...)."""
    out = []
    for p in sorted(glob.glob(os.path.join(obs, 'series', '*.json'))):
        r = _load(p)
        if not r or not r.get('ecsv'):
            continue
        if not os.path.exists(r['ecsv']):
            # the step's per-frame catalogue as a stand-in
            alt = glob.glob(os.path.join(obs, 'step*', f"{r.get('stem')}-*-f[0-9][0-9][0-9]b*.ecsv"))
            if not alt:
                continue
            r['ecsv'] = sorted(alt)[0]
        out.append(r)
    return out


def read_frame(rec, t0):
    from astropy.table import Table
    t = Table.read(rec['ecsv'], format='ascii.ecsv')
    m = t.meta
    exp = float(m.get('EXPTIME', rec.get('exptime', 0)) or 0)
    jd = float(m['JD']) + exp / 2 / 86400
    fl = np.asarray(t['FLAGS'])
    fw = np.asarray(t['FWHM_IMAGE'], float)
    mag = np.asarray(t['MAG_CALIB'], float)
    err = np.asarray(t['MAGERR_CALIB'], float)
    ok = (fl == 0) & (fw > 0) & np.isfinite(mag) & (err < 0.05)
    return dict(
        stem=rec['stem'], fits=rec.get('fits'), filter=str(m.get('FILTER', rec.get('filter'))),
        jd=jd, t=(jd - t0) * 86400 if t0 else None, exptime=exp,
        airmass=float(m.get('AIRMASS', np.nan) or np.nan),
        lim=float(m.get('MAGLIMIT', np.nan) or np.nan),
        pix=abs(float(m.get('PIXEL', 0) or 0)) or None,
        fwhm_star=float(np.nanmedian(fw[ok])) if ok.sum() >= 5 else np.nan,
        ra=np.asarray(t['ALPHA_J2000'], float), dec=np.asarray(t['DELTA_J2000'], float),
        mag=mag, err=err, fwhm=fw, ell=np.asarray(t['ELLIPTICITY'], float), flags=fl,
        x=np.asarray(t['X_IMAGE'], float), y=np.asarray(t['Y_IMAGE'], float))


def _xy(ra, dec, ra0, dec0):
    """Tangent-plane offsets (arcsec)."""
    return (np.asarray(ra) - ra0) * np.cos(np.radians(dec0)) * 3600, (np.asarray(dec) - dec0) * 3600


def candidate_rows(c, frames):
    """The candidate in every frame: a detection (mag, err, shape, offset) or the frame's limit."""
    rows = []
    for f in frames:
        pix = f['pix'] or 1.0
        r = max(3.0, 2.0 * pix)
        dx, dy = _xy(f['ra'], f['dec'], c['ra'], c['dec'])
        d = np.hypot(dx, dy)
        row = dict(stem=f['stem'], t=f['t'], jd=f['jd'], airmass=f['airmass'], lim=f['lim'],
                   fwhm_star=f['fwhm_star'], pix=pix, det=False)
        if len(d):
            i = int(np.argmin(d))
            if d[i] <= r and np.isfinite(f['mag'][i]):
                row.update(det=True, mag=float(f['mag'][i]), err=float(f['err'][i]),
                           fwhm=float(f['fwhm'][i]), ell=float(f['ell'][i]), flags=int(f['flags'][i]),
                           dx=float(dx[i]), dy=float(dy[i]), x=float(f['x'][i]), y=float(f['y'][i]),
                           sharp=float(f['fwhm'][i] / f['fwhm_star']) if f['fwhm_star'] > 0 else np.nan)
        rows.append(row)
    return rows


def field_stars(frames, ra0, dec0, nmin=0.7):
    """Field stars seen in at least nmin of the frames: their magnitude per frame (NaN if not seen)."""
    from scipy.spatial import cKDTree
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
        d, i = tree.query(np.c_[x, y], distance_upper_bound=max(3.0, 1.5 * (f['pix'] or 1)))
        hit = np.isfinite(d)
        M[i[hit], j] = f['mag'][g][hit]
        P[i[hit], j, 0] = x[hit] - rx[i[hit]]
        P[i[hit], j, 1] = y[hit] - ry[i[hit]]
    keep = np.isfinite(M).mean(axis=1) >= nmin
    return rra[keep], rde[keep], M[keep], P[keep]


def airmass_slopes(M, X):
    """d(mag)/d(airmass) of each star, its magnitude relative to its median."""
    s = np.full(len(M), np.nan)
    for k, m in enumerate(M):
        g = np.isfinite(m) & np.isfinite(X)
        if g.sum() >= 5 and np.ptp(X[g]) > 0.03:
            s[k] = np.polyfit(X[g], m[g] - np.median(m[g]), 1)[0]
    return s


def catalog_colours(ra0, dec0, radius, ras, decs):
    """ATLAS g-i of the given stars (NaN where not matched or no catalogue)."""
    out = np.full(len(ras), np.nan)
    try:
        from pyrt.catalog.catalog import Catalog
        cat = Catalog(ra=ra0, dec=dec0, width=radius, height=radius, mlim=19.0, catalog=Catalog.ATLAS)
        cra = np.asarray(cat['radeg'], float)
        cde = np.asarray(cat['decdeg'], float)
        gi = np.asarray(cat['Sloan_g'], float) - np.asarray(cat['Sloan_i'], float)
    except Exception:
        return out
    from scipy.spatial import cKDTree
    cx, cy = _xy(cra, cde, ra0, dec0)
    tree = cKDTree(np.c_[cx, cy])
    x, y = _xy(ras, decs, ra0, dec0)
    d, i = tree.query(np.c_[x, y], distance_upper_bound=2.5)
    hit = np.isfinite(d)
    out[hit] = gi[i[hit]]
    return out


def concentration(c, frames, recs, nmax=8, nstar=30):
    """The fraction of the light within 2 px that falls in the brightest pixel, the candidate's and
    the median of field stars of the same frames (calibrated FITS; None if not kept).  A star image
    spreads over several pixels, a hot pixel or a cosmic ray puts most of its light in one."""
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

    idx = [i for i, r in enumerate(recs) if r.get('fits') and os.path.exists(r['fits'])]
    if not idx:
        return None
    idx = [idx[k] for k in np.unique(np.linspace(0, len(idx) - 1, min(nmax, len(idx))).astype(int))]
    cf, sf = [], []
    for i in idx:
        f = frames[i]
        try:
            d = fits.getdata(recs[i]['fits']).astype(float)
            hdr = fits.getheader(recs[i]['fits'])
            x, y = WCS(hdr).all_world2pix(c['ra'], c['dec'], 0)
        except Exception:
            continue
        v = frac(d, float(x), float(y))
        if not np.isfinite(v):
            continue
        cf.append(v)
        ok = (f['flags'] == 0) & np.isfinite(f['mag']) & (f['err'] < 0.03)
        o = np.argsort(f['mag'][ok])[len(np.flatnonzero(ok)) // 5:][:nstar]
        xs, ys = f['x'][ok][o] - 1, f['y'][ok][o] - 1
        st = [frac(d, a, b) for a, b in zip(xs, ys)]
        st = [q for q in st if np.isfinite(q)]
        if st:
            sf.append(float(np.median(st)))
    if len(cf) < 2 or not sf:
        return None
    return float(np.median(cf)), float(np.median(sf)), len(cf)


# ---------------------------------------------------------------- evidence

def _wfit(x, y, e):
    w = 1 / np.maximum(e, 0.01) ** 2
    A = np.c_[np.ones_like(x), x]
    C = np.linalg.inv(A.T @ (A * w[:, None]))
    p = C @ (A.T @ (w * y))
    return p, np.sqrt(np.diag(C))


def evidence(c, rows, field, slopes, colours, cand_colour, fmag=None, pscat=None, conc=None):
    """[(sign, title, text)] sign: +1 for, -1 against, 0 neutral; and the numbers behind them."""
    ev, num = [], {}
    det = [r for r in rows if r['det']]
    ref = c.get('mag_mean') or (np.median([r['mag'] for r in det]) if det else None)

    # in the error box
    db = c.get('dist_box')
    if db is not None:
        num['dist_box'] = db
        ev.append((1 if db <= 1 else (0 if db <= 2 else -1), 'error box',
                   f"{c.get('dist_arcmin')}′ from the position, {db} error-box radii"))

    # seen where it should be
    if ref is not None:
        deep = [r for r in rows if np.isfinite(r['lim']) and r['lim'] > ref + 0.5]
        if deep:
            seen = sum(r['det'] for r in deep) / len(deep)
            num['seen_frac'] = round(seen, 2)
            ev.append((1 if seen >= 0.8 else (-1 if seen < 0.5 else 0), 'seen in single frames',
                       f"in {sum(r['det'] for r in deep)} of {len(deep)} frames whose limit is deeper "
                       f"than its {ref:.2f} + 0.5 mag" + (' – noise or a stack artefact?' if seen < 0.5 else '')))
        else:
            ev.append((0, 'seen in single frames',
                       f"no single frame reaches {ref:.2f} + 0.5 mag: only the stacks can show it"))

    # shape
    sh = [r['sharp'] for r in det if np.isfinite(r.get('sharp', np.nan))]
    if len(sh) >= 3:
        s = float(np.median(sh))
        num['sharpness'] = round(s, 2)
        ell = float(np.median([r['ell'] for r in det]))
        num['ellipticity'] = round(ell, 2)
        if s < 0.7:
            ev.append((-1, 'shape', f"FWHM {s:.2f}× that of the stars ({len(sh)} frames): a hot pixel, "
                                    f"cosmic ray or other defect"))
        elif s > 1.6:
            ev.append((-1, 'shape', f"FWHM {s:.2f}× that of the stars: extended, a blend or a ghost"))
        else:
            ev.append((1, 'shape', f"FWHM {s:.2f}× that of the stars, ellipticity {ell:.2f}: star-like"))
    if c.get('sharpness') is not None:
        num['sharpness_report'] = c['sharpness']
    if conc:
        cc_, st_, n_ = conc
        num['peak_fraction'] = [round(cc_, 2), round(st_, 2)]
        if cc_ > 1.8 * st_:
            ev.append((-1, 'concentration', f"{cc_:.2f} of its light in the brightest pixel, stars of the frames "
                                            f"{st_:.2f} ({n_} frames): a single-pixel event, not a star image"))
        else:
            ev.append((1 if cc_ < 1.3 * st_ else 0, 'concentration',
                       f"{cc_:.2f} of its light in the brightest pixel, stars {st_:.2f} ({n_} frames)"))

    # position
    if len(det) >= 3:
        dx = np.array([r['dx'] for r in det]); dy = np.array([r['dy'] for r in det])
        sc = float(np.hypot(np.std(dx), np.std(dy)))
        exp_ = float(np.median([0.7 * (r['fwhm'] * r['pix']) * max(r['err'], 0.003) / 1.0857 for r in det])) * np.sqrt(2)
        mref = np.median([r['mag'] for r in det])
        if fmag is not None and pscat is not None and len(pscat):
            near = np.abs(fmag - mref) < 1.0
            if near.sum() >= 5:
                exp_ = max(exp_, float(np.nanmedian(pscat[near])))
        # fixed to the chip: the pixel position holds while the sky position follows the field's drift
        px = np.array([r['x'] for r in det]); py = np.array([r['y'] for r in det])
        pix = float(np.median([r['pix'] for r in det]))
        s_pix = float(np.hypot(np.std(px), np.std(py))) * pix
        if sc > 3 * max(exp_, 0.1) and s_pix < sc / 3:
            num['chip_fixed'] = [round(s_pix, 2), round(sc, 2)]
            ev.append((-1, 'fixed to the chip', f"its pixel position scatters {s_pix:.2f}″ while its sky "
                       f"position wanders {sc:.2f}″ with the field: a detector defect (hot/RTS pixel)"))
        num['pos_scatter'] = round(sc, 2)
        num['pos_expected'] = round(exp_, 2)
        q = sc / max(exp_, 0.05)
        ev.append((-1 if q > 3 else (1 if q < 1.5 else 0), 'position',
                   f"scatter {sc:.2f}″ over {len(det)} frames, {q:.1f}× what its S/N allows ({exp_:.2f}″)"))

    # brightness change: time against airmass
    if len(det) >= 5:
        t = np.array([r['t'] for r in det], float)
        m = np.array([r['mag'] for r in det]); e = np.array([r['err'] for r in det])
        X = np.array([r['airmass'] for r in det])
        w = 1 / np.maximum(e, 0.005) ** 2
        mu = np.sum(w * m) / np.sum(w)
        chi = float(np.sum(w * (m - mu) ** 2) / max(len(m) - 1, 1))
        num['chi2_const'] = round(chi, 2)
        lt = np.log10(np.maximum(t, 1))
        if np.ptp(lt) > 0.05:
            (a, b), (ea, eb) = _wfit(lt, m, np.sqrt(e ** 2 + 0.005 ** 2))
            num['mag_per_dex'] = [round(b, 3), round(eb, 3)]
            z = b / eb if eb > 0 else 0
            ev.append((1 if (chi > 3 and abs(z) > 3) else (0 if chi > 3 else -1), 'variability',
                       f"χ²/dof {chi:.1f} against a constant; {b:+.3f} ± {eb:.3f} mag per dex of time"
                       + (' (fading)' if z > 3 else ' (rising)' if z < -3 else '')))
        if np.ptp(X) > 0.03:
            (_, sx), (_, esx) = _wfit(X, m, np.sqrt(e ** 2 + 0.005 ** 2))
            num['mag_per_airmass'] = [round(sx, 3), round(esx, 3)]
            g = np.isfinite(slopes)
            pred = None
            gc = g & np.isfinite(colours) if len(colours) == len(slopes) else np.zeros(len(slopes), bool)
            if gc.sum() >= 15 and np.isfinite(cand_colour):
                k = np.polyfit(colours[gc], slopes[gc], 1)
                res = slopes[gc] - np.polyval(k, colours[gc])
                pred = float(np.polyval(k, cand_colour))
                num['colour_term'] = [round(k[0], 4), round(k[1], 4)]
            if pred is not None:
                mad = float(1.4826 * np.median(np.abs(res))) or 0.01
                zx = (sx - pred) / np.hypot(mad, esx)
                num['airmass_z_colour'] = round(zx, 1)
                mc = m - pred * (X - np.median(X))
                chi_c = float(np.sum(w * (mc - np.sum(w * mc) / np.sum(w)) ** 2) / max(len(m) - 1, 1))
                num['chi2_after_colour'] = round(chi_c, 2)
                ok = abs(zx) <= 3
                ev.append((-1 if ok and chi > 3 and chi_c < chi / 3 else 0, 'airmass',
                           f"{sx:+.3f} ± {esx:.3f} mag per airmass; field stars of its colour (g−i {cand_colour:.2f}) "
                           f"{pred:+.3f}: {zx:+.1f}σ.  With the colour term taken out χ²/dof {chi:.1f} → {chi_c:.1f}"
                           + (': the change is the colour term, not the source' if ok and chi > 3 and chi_c < chi / 3 else '')))
            elif g.sum() >= 10:
                med = float(np.median(slopes[g]))
                mad = float(1.4826 * np.median(np.abs(slopes[g] - med))) or 0.01
                zx = (sx - med) / np.hypot(mad, esx)
                num['airmass_z'] = round(zx, 1)
                cc = np.corrcoef(lt, X)[0, 1] if np.ptp(lt) > 0 else np.nan
                txt = (f"{sx:+.3f} ± {esx:.3f} mag per airmass, field stars {med:+.3f} (spread {mad:.3f}): "
                       f"{zx:+.1f}σ")
                if np.isfinite(cand_colour):
                    txt += f"; its g−i {cand_colour:.2f}"
                if abs(zx) > 3:
                    txt += (' – a colour term: the change follows the airmass' +
                            (f" (time and airmass correlate, r = {cc:.2f})" if np.isfinite(cc) else ''))
                ev.append((-1 if abs(zx) > 3 else 0, 'airmass', txt))

    # catalogues
    k = c.get('known')
    if k:
        ev.append((-1, 'catalogue', f"{k.get('src')} {k.get('mag')} at {k.get('dist_arcsec')}″"))
    if c.get('vsx'):
        ev.append((-1, 'catalogue', f"VSX: {c['vsx']}"))
    if c.get('catmag') is not None:
        ev.append((0, 'catalogue', f"catalogue magnitude {c['catmag']}, excess {c.get('excess')} ± "
                                   f"{c.get('excess_err')} mag"))
    if c.get('pm'):
        ev.append((0, 'catalogue', f"proper motion {c['pm']:.0f} mas/yr" + (', red' if c.get('red') else '')
                   + (', dwarf' if c.get('dwarf') else '')))
    if not (k or c.get('vsx') or c.get('catmag') is not None) and c.get('kind') == 'afterglow':
        ev.append((1, 'catalogue', 'nothing in Gaia, PS1, ATLAS or VSX at its place'))

    # the report's own rules
    if c.get('demoted'):
        ev.append((-1, 'report', f"demoted: {c['demoted']}"))
    return ev, num


# ---------------------------------------------------------------- plots

def plot_candidate(c, rows, bins_lc, field_X, field_dm, slopes, colours, cand_colour, path, flt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    det = [r for r in rows if r['det']]
    und = [r for r in rows if not r['det'] and np.isfinite(r['lim'])]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    a = ax[0, 0]
    if det:
        a.errorbar([r['t'] for r in det], [r['mag'] for r in det], [r['err'] for r in det], fmt='o', ms=3,
                   color='C0', label='single frames')
    if und:
        a.plot([r['t'] for r in und], [r['lim'] for r in und], 'v', color='0.6', ms=4, label='frame limit (not seen)')
    if bins_lc:
        b = np.array(bins_lc, float)
        a.errorbar(b[:, 0], b[:, 1], b[:, 2], fmt='s', color='C1', ms=5, label='report bins')
    a.set_xscale('log'); a.invert_yaxis(); a.set_xlabel('t − T0 [s]'); a.set_ylabel(f'{flt} [mag]')
    a.set_title('photometry'); a.legend(fontsize=8)

    a = ax[0, 1]
    if len(field_dm):
        Xs = np.asarray(field_X)
        edges = np.linspace(np.nanmin(Xs), np.nanmax(Xs), 9)
        mid, lo, md, hi = [], [], [], []
        for x0, x1 in zip(edges[:-1], edges[1:]):
            g = (Xs >= x0) & (Xs <= x1)
            v = field_dm[:, g].ravel(); v = v[np.isfinite(v)]
            if len(v) > 10:
                mid.append((x0 + x1) / 2); lo.append(np.percentile(v, 16)); md.append(np.median(v)); hi.append(np.percentile(v, 84))
        if mid:
            a.fill_between(mid, lo, hi, color='0.85', label='field stars 16–84 %')
            a.plot(mid, md, color='0.5')
    if det:
        m = np.array([r['mag'] for r in det]); X = np.array([r['airmass'] for r in det])
        t = np.array([r['t'] for r in det])
        sc = a.scatter(X, m - np.median(m), c=np.log10(np.maximum(t, 1)), cmap='viridis', s=14, label='candidate')
        cb = fig.colorbar(sc, ax=a); cb.set_label('log t − T0')
    a.invert_yaxis(); a.set_xlabel('airmass'); a.set_ylabel('mag − median'); a.set_title('brightness against airmass')
    a.legend(fontsize=8)

    a = ax[0, 2]
    g = np.isfinite(slopes)
    if g.sum():
        if np.isfinite(colours[g]).sum() > 10:
            a.scatter(colours[g], slopes[g], s=6, color='0.6', label='field stars')
            a.set_xlabel('ATLAS g − i')
            if np.isfinite(cand_colour) and 'mag_per_airmass' in c.get('_num', {}):
                s, e = c['_num']['mag_per_airmass']
                a.errorbar([cand_colour], [s], [e], fmt='*', ms=14, color='C3', label='candidate')
        else:
            a.hist(slopes[g], bins=30, color='0.7', label='field stars')
            a.set_xlabel('mag per airmass')
            if 'mag_per_airmass' in c.get('_num', {}):
                a.axvline(c['_num']['mag_per_airmass'][0], color='C3', label='candidate')
        a.set_ylabel('mag per airmass' if np.isfinite(colours[g]).sum() > 10 else 'stars')
        if 'colour_term' in c.get('_num', {}):
            k = c['_num']['colour_term']
            xx = np.linspace(np.nanmin(colours[g]), np.nanmax(colours[g]), 5)
            a.plot(xx, np.polyval(k, xx), color='C0', lw=1, label='field fit')
        a.legend(fontsize=8)
    else:
        a.text(0.5, 0.5, 'airmass range too small\nfor a colour term', ha='center', va='center',
               transform=a.transAxes, color='0.4')
    a.set_title('airmass slope (colour term)')

    a = ax[1, 0]
    if det:
        a.plot([r['t'] for r in det], [r['sharp'] for r in det], 'o', ms=3, label='FWHM / stars')
        a.plot([r['t'] for r in det], [r['ell'] for r in det], 'x', ms=3, label='ellipticity')
        a.axhline(1, color='0.7', lw=0.8); a.axhline(0.7, color='C3', lw=0.8, ls=':')
    a.set_xscale('log'); a.set_xlabel('t − T0 [s]'); a.set_title('shape'); a.legend(fontsize=8)

    a = ax[1, 1]
    if det:
        dx = np.array([r['dx'] for r in det]); dy = np.array([r['dy'] for r in det])
        a.scatter(dx, dy, c=np.log10(np.maximum([r['t'] for r in det], 1)), cmap='viridis', s=12)
        fw = np.median([r['fwhm'] * r['pix'] for r in det])
        a.add_patch(plt.Circle((0, 0), fw / 2, fill=False, color='0.6', ls='--'))
        lim = max(fw, np.nanmax(np.abs(np.r_[dx, dy])) * 1.2)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect('equal')
    a.set_xlabel('ΔRA [″]'); a.set_ylabel('ΔDec [″]'); a.set_title('position in single frames (circle: FWHM/2)')

    a = ax[1, 2]
    a.axis('off')
    txt = '\n'.join(f"{k}: {v}" for k, v in c.get('_num', {}).items())
    a.text(0, 1, txt, va='top', family='monospace', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot_cutouts(c, frames, path, nmax=CUT_FRAMES):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from astropy.wcs import WCS
    fs = [f for f in frames if f.get('fits') and os.path.exists(f['fits'])]
    if not fs:
        return False
    idx = np.unique(np.linspace(0, len(fs) - 1, min(nmax, len(fs))).astype(int))
    fig, ax = plt.subplots(1, len(idx), figsize=(1.6 * len(idx), 1.9))
    ax = np.atleast_1d(ax)
    for a, i in zip(ax, idx):
        f = fs[i]
        a.set_xticks([]); a.set_yticks([])
        try:
            with fits.open(f['fits']) as h:
                d, hdr = h[0].data, h[0].header
                x, y = WCS(hdr).all_world2pix(c['ra'], c['dec'], 0)
                x, y = int(round(float(x))), int(round(float(y)))
                cut = d[max(0, y - CUT):y + CUT + 1, max(0, x - CUT):x + CUT + 1].astype(float)
            lo, hi = np.nanpercentile(cut, [5, 99.5])
            a.imshow(cut, origin='lower', cmap='gray_r', vmin=lo, vmax=hi)
            a.add_patch(plt.Circle((min(x, CUT), min(y, CUT)), 4, fill=False, color='r', lw=0.8))
            a.set_title(f"+{f['t']:.0f} s", fontsize=8)
        except Exception as e:
            a.set_title(str(e)[:20], fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- pages

CSS = """body{font-family:sans-serif;margin:1.5em;max-width:1200px}table{border-collapse:collapse}
td,th{padding:3px 8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}
.p{color:#080}.m{color:#b00}.z{color:#666}.badge{font-size:85%;margin-right:.6em;white-space:nowrap}
img{max-width:100%}"""
SIGN = {1: ('p', '✔'), -1: ('m', '✘'), 0: ('z', '·')}


def _badges(ev):
    return ' '.join(f"<span class='badge {SIGN[s][0]}' title='{html.escape(x)}'>{SIGN[s][1]} {html.escape(t)}</span>"
                    for s, t, x in ev)


def build(obs, out, max_cands=MAX_CANDS):
    from astropy.time import Time
    rep = _load(os.path.join(obs, 'report', 'report.json'), {})
    trig = rep.get('trigger') or {}
    t0 = Time(trig['t0'], format='isot', scale='utc').jd if trig.get('t0') else None
    recs = frames_of(obs)
    frames = [read_frame(r, t0) for r in recs]
    if t0 is None and frames:
        t0 = frames[0]['jd'] - frames[0]['exptime'] / 2 / 86400
        for f in frames:
            f['t'] = (f['jd'] - t0) * 86400
    flt = frames[0]['filter'] if frames else rep.get('filter', '')
    os.makedirs(out, exist_ok=True)
    cands = (rep.get('candidates') or [])[:max_cands]
    ra0 = trig.get('ra', cands[0]['ra'] if cands else 0)
    dec0 = trig.get('dec', cands[0]['dec'] if cands else 0)

    sra, sde, M, P = field_stars(frames, ra0, dec0) if frames else (np.array([]), np.array([]), np.zeros((0, 0)), None)
    pscat = np.array([np.hypot(np.nanstd(p[:, 0]), np.nanstd(p[:, 1])) for p in P]) if len(M) else np.array([])
    X = np.array([f['airmass'] for f in frames])
    slopes = airmass_slopes(M, X) if len(M) else np.array([])
    rad = float(np.max(np.hypot(*_xy(sra, sde, ra0, dec0))) / 3600 * 1.1) if len(sra) else 0.3
    colours = catalog_colours(ra0, dec0, rad, sra, sde) if len(sra) else np.array([])
    dm = M - np.nanmedian(M, axis=1)[:, None] if len(M) else M

    items = []
    for n, c in enumerate(cands, 1):
        rows = candidate_rows(c, frames)
        cm = c.get('mag_mean')
        sim = np.abs(np.nanmedian(M, axis=1) - cm) < 1.5 if (cm and len(M)) else np.ones(len(M), bool)
        s_sim = slopes[sim] if sim.sum() >= 10 else slopes
        cc = catalog_colours(c['ra'], c['dec'], 0.01, np.array([c['ra']]), np.array([c['dec']]))[0]
        conc = concentration(c, frames, recs)
        ev, num = evidence(c, rows, M, slopes, colours, cc, np.nanmedian(M, axis=1) if len(M) else None,
                           pscat, conc)
        c['_num'] = num
        png = f'cand{n:02d}.png'
        plot_candidate(c, rows, c.get('lightcurve'), X, dm[sim] if sim.sum() >= 10 else dm,
                       slopes, colours, cc, os.path.join(out, png), flt)
        cut = f'cand{n:02d}-cut.png'
        has_cut = plot_cutouts(c, [dict(f, fits=r.get('fits')) for f, r in zip(frames, recs)],
                               os.path.join(out, cut))
        items.append(dict(n=n, c=c, ev=ev, num=num, png=png, cut=cut if has_cut else None,
                          ndet=sum(r['det'] for r in rows), nfr=len(rows)))
        write_cand_page(out, rep, trig, items[-1])

    write_index(out, obs, rep, trig, items, len(frames), flt)
    with open(os.path.join(out, 'evidence.json'), 'w') as f:
        json.dump([dict(n=i['n'], ra=i['c']['ra'], dec=i['c']['dec'], cls=i['c'].get('cls'),
                        evidence=[dict(sign=s, title=t, text=x) for s, t, x in i['ev']], numbers=i['num'])
                   for i in items], f, indent=1, default=float)
    return items


def _head(title):
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>"


def write_index(out, obs, rep, trig, items, nframes, flt):
    h = [_head(trig.get('name') or os.path.basename(obs))]
    h.append(f"<h2>{html.escape(trig.get('name') or '')} – {html.escape(os.path.basename(obs))}</h2>")
    h.append(f"<p>T0 {trig.get('t0')}, error box {trig.get('errorbox_arcmin')}′; {nframes} frames in {html.escape(flt)}; "
             f"report status <b>{rep.get('status')}</b>.  Evidence prototype: the report's verdict is unchanged.</p>")
    h.append("<table><tr><th>#</th><th>class</th><th>mag</th><th>box</th><th>frames</th><th>for / against</th></tr>")
    order = sorted(items, key=lambda i: -sum(s for s, _, _ in i['ev']))
    for i in order:
        c = i['c']
        h.append(f"<tr><td><a href='cand{i['n']:02d}.html'>{i['n']}</a></td><td>{html.escape(str(c.get('cls')))} "
                 f"<span class=z>{c.get('kind')}</span></td><td>{c.get('mag_mean')}</td><td>{c.get('dist_box')}</td>"
                 f"<td>{i['ndet']}/{i['nfr']}</td><td>{_badges(i['ev'])}</td></tr>")
    h.append("</table><p class=z>Rows ordered by the sum of the evidence signs (for − against).</p></body></html>")
    with open(os.path.join(out, 'index.html'), 'w') as f:
        f.write('\n'.join(h))


def write_cand_page(out, rep, trig, i):
    c = i['c']
    h = [_head(f"candidate {i['n']}")]
    h.append(f"<p><a href='index.html'>← all candidates</a></p>")
    h.append(f"<h2>#{i['n']} {html.escape(str(c.get('cls')))} {c.get('mag_mean')} mag "
             f"<span class=z>({c.get('kind')}, RA {c['ra']:.5f} Dec {c['dec']:.5f})</span></h2>")
    h.append("<table>")
    for s, t, x in i['ev']:
        h.append(f"<tr><td class={SIGN[s][0]}>{SIGN[s][1]}</td><td>{html.escape(t)}</td><td>{html.escape(x)}</td></tr>")
    h.append("</table>")
    if i['cut']:
        h.append(f"<h3>frames</h3><img src='{i['cut']}'>")
    else:
        h.append("<p class=z>calibrated frames not kept: no cutouts</p>")
    h.append(f"<h3>single-frame evidence ({i['ndet']} of {i['nfr']} frames)</h3><img src='{i['png']}'>")
    h.append("</body></html>")
    with open(os.path.join(out, f"cand{i['n']:02d}.html"), 'w') as f:
        f.write('\n'.join(h))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('obs')
    ap.add_argument('-o', '--out')
    ap.add_argument('--max-cands', type=int, default=MAX_CANDS)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.obs, 'evidence')
    items = build(a.obs, out, a.max_cands)
    for i in items:
        print(i['n'], i['c'].get('cls'), i['c'].get('mag_mean'), f"{i['ndet']}/{i['nfr']}",
              '; '.join(f"{'+' if s > 0 else '-' if s < 0 else '0'}{t}" for s, t, _ in i['ev']))
    print('->', out)


if __name__ == '__main__':
    main()
