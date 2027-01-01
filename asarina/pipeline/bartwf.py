#!/usr/bin/env python3
"""
The old BART wide field (SBIG ST-8, ~17"/px; the INTEGRAL OMC simulator, for a while two identical
cameras with V and I): gather every frame of it - objects, darks, flats, failed ones - from the
old scattered trees into one archive ordered by date (~/bart-omc, an RTS2-style tree).

  bartwf.py scan DB ROOT...      header (and data fingerprint) of every FITS of ST-8 shape under ROOTs
  bartwf.py hot DB               hot pixels of each distinct frame that has none yet
  bartwf.py report DB            what was found: by year, shape, type, filter, duplicates
  bartwf.py undark DEST          for every frame RTS1 dark-subtracted (DEST/engine-calibrated.tsv, DARK only):
                                 is the dark it names still there, and is it the one subtracted?
                                 DEST/undark.tsv: the dark's hot pixels left in the frame (0 when it
                                 is), in frame + dark (1), pixels clipped at 0; raw = frame + dark
  bartwf.py rows DEST            frames whose first / last rows belong to another exposure (a 64 KiB
                                 buffer of another file written over them): DEST/damaged-rows.tsv
  bartwf.py masterdarks DEST     master darks per camera, night, exposure and readout window
                                 (DEST/calib/darks/..., DEST/calib/darks.tsv), then darkfor
  bartwf.py darkfor DEST         the dark of every raw object (DEST/calib/darkfor.tsv): a master of
                                 the same exposure within DARK_NEAR nights, else one of another
                                 exposure scaled with a bias (DEST/calib/bias.tsv: camera A's 1 s
                                 masters, else two exposures of one night), else the nearest of the same
                                 exposure; objects of a shifted readout window get a shifted master
  bartwf.py cloudscan DEST       level, noise, star count of every raw object (DEST/calib/clouds.tsv)
  bartwf.py flats DEST           pixel-to-pixel flats per camera epoch (DEST/calib/flats/, flats.tsv)
                                 from real flats and cloud frames; see FLAT_EPOCHS
  bartwf.py calframe DEST OUTDIR PATH...   calibrated frames for asarina-imgproc --precalibrated:
                                 (raw - dark) / flat, masked pixels set to the background, a
                                 header of today's keywords (DATE-OBS, JD, EXPTIME in s, FILTER,
                                 ORIRA/ORIDEC, CCD_NAME BART-ST8A/B, GAIN, SATFRAC)
  bartwf.py build DB LIST DEST [--execute]
                                 the archive: the frames of LIST (path + arcsec/px, e.g. ~/ssz)
                                 at 15.5-18.5"/px, unbinned; the unsolved frames beside them; the
                                 darks and flats within 15 days (not of the narrow field); copied
                                 to DEST/YYYY/YYYYMMDD/<slot>/{<target>,darks,flats}/, one copy per
                                 distinct frame; DEST/manifest.tsv lists every source path

The headers do not always tell which camera took a frame (several ST-8s, two at once with V and I),
so each frame also keeps its hot pixels (the strongest single-pixel excesses over a 5x5 median, in
full-resolution coordinates): a camera is recognised by its hot-pixel signature, clustering the
frames by how many hot pixels they share.

The frames are recognised by the detector (1530x1020 / 1536x1024 and their 2x2, 3x3 binnings),
not by their pixel scale: darks and flats have no WCS.  A copy of the same frame in another format
(.fits, .fitz, .gz) has the same data fingerprint (md5 of the pixel values as float32) - unless a
lossy compression changed them; then (time, exposure, shape) tells.  Nothing is moved: the
sources stay as they are.
"""

import hashlib
import json
import os
import sqlite3
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

SHAPES = {(1530, 1020), (1536, 1024), (765, 510), (768, 512), (510, 340), (512, 341)}
EXTS = ('.fits', '.fit', '.fts', '.fitz', '.fits.gz', '.fit.gz', '.fts.gz', '.fz', '.fits.fz',
        '.fits.bz2', '.fz.gz')
SKIP_DIRS = {'.git', '__pycache__', 'ecsv', 'lost+found', '.snapshot', '.zfs'}

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, size INTEGER, mtime REAL, hdu INTEGER,
    nx INTEGER, ny INTEGER, bitpix INTEGER, md5 TEXT, header BLOB, error TEXT, scanned REAL,
    hot BLOB, nhot INTEGER);
CREATE TABLE IF NOT EXISTS other (path TEXT PRIMARY KEY, nx INTEGER, ny INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS roots (root TEXT PRIMARY KEY, started REAL, finished REAL, nfiles INTEGER);
CREATE INDEX IF NOT EXISTS files_md5 ON files (md5);
"""


def is_fits(name):
    n = name.lower()
    return n.endswith(EXTS)


def walk(root):
    for dirpath, dirnames, files in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for f in sorted(files):
            if is_fits(f):
                p = os.path.join(dirpath, f)
                if not os.path.islink(p):
                    yield p


HOT = os.environ.get('BARTWF_HOT', '0') == '1'   # hot pixels in the scan (slow); else 'hot' later
NHOT = 300          # the strongest hot pixels kept per frame
HOT_SIGMA = 8       # their excess over the 5x5 median, in robust sigmas of the frame


def hot_pixels(data, nx):
    """Indices (y * full width + x, full resolution) of the NHOT strongest isolated excesses."""
    import numpy as np
    from scipy.ndimage import median_filter
    d = np.asarray(data, dtype='f4')
    r = d - median_filter(d, size=5, mode='nearest')
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 or 1.0
    cand = np.flatnonzero(r > HOT_SIGMA * mad)
    if len(cand) > NHOT:
        cand = cand[np.argsort(r.ravel()[cand])[::-1][:NHOT]]
    b = max(1, round(1530 / nx))            # binning: back to full-resolution coordinates
    y, x = np.divmod(cand, d.shape[1])
    return np.sort((y * b * 1536 + x * b).astype('<i4'))


def look(path):
    """(path, record) - record: dict for an ST-8 frame, or ('other', nx, ny, error)."""
    import numpy as np
    from astropy.io import fits
    warnings.simplefilter('ignore')
    try:
        st = os.stat(path)
        with fits.open(path, memmap=False, lazy_load_hdus=True) as h:
            for i, hdu in enumerate(h):
                hd = hdu.header
                if hd.get('NAXIS', 0) == 2:
                    break
            else:
                return path, ('other', None, None, 'no 2-d image')
            nx, ny = hd.get('NAXIS1'), hd.get('NAXIS2')
            if (nx, ny) not in SHAPES:
                return path, ('other', nx, ny, None)
            data = hdu.data
            md5 = hashlib.md5(np.ascontiguousarray(data, dtype='<f4').tobytes()).hexdigest()
            # the primary header too when the image is in an extension (tile compression)
            text = (h[0].header.tostring(sep='\n') + '\n' if i else '') + hd.tostring(sep='\n')
            hot = hot_pixels(data, nx) if HOT else np.zeros(0, '<i4')
            return path, dict(size=st.st_size, mtime=st.st_mtime, hdu=i, nx=nx, ny=ny,
                              bitpix=hd.get('BITPIX'), md5=md5,
                              header=zlib.compress(text.encode('ascii', 'replace')), error=None,
                              hot=zlib.compress(hot.tobytes()) if HOT else None,
                              nhot=len(hot) if HOT else None)
    except Exception as e:      # unreadable: kept, a failed frame is still a frame
        return path, ('other', None, None, f'{type(e).__name__}: {e}'[:300])


def _batched_map(ex, fn, items, batch=500):
    """ex.map over an iterator in batches: Executor.map takes all of it first (a whole tree)."""
    import itertools
    it = iter(items)
    while True:
        chunk = list(itertools.islice(it, batch))
        if not chunk:
            return
        yield from ex.map(fn, chunk, chunksize=8)


def dbkey(path):
    """The path as stored: text, or its raw bytes (BLOB) when the name is not UTF-8 (old Czech
    names in Latin-2) - SQLite text must be valid UTF-8, the bytes keep the file reachable."""
    try:
        path.encode('utf-8')
        return path
    except UnicodeEncodeError:
        return os.fsencode(path)


def _store(db, key, r):
    if isinstance(r, dict):
        db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (key, r['size'], r['mtime'], r['hdu'], r['nx'], r['ny'], r['bitpix'],
                    r['md5'], r['header'], r['error'], time.time(), r['hot'], r['nhot']))
    else:
        err = r[3] and r[3].encode('utf-8', 'backslashreplace').decode('utf-8')
        db.execute("INSERT OR REPLACE INTO other VALUES (?,?,?,?)", (key, r[1], r[2], err))


def cmd_scan(dbpath, roots, workers=2):
    db = sqlite3.connect(dbpath, timeout=3600)   # a reader may hold it (NFS)
    db.executescript(SCHEMA)
    done = {r[0] for r in db.execute("SELECT path FROM files UNION SELECT path FROM other")}
    for root in roots:
        root = os.path.realpath(root)
        db.execute("INSERT OR REPLACE INTO roots VALUES (?, ?, NULL, NULL)", (root, time.time()))
        db.commit()
        todo = (p for p in walk(root) if dbkey(p) not in done)
        n = 0
        with ProcessPoolExecutor(workers) as ex:
            for path, r in _batched_map(ex, look, todo):
                key = dbkey(path)
                try:
                    _store(db, key, r)
                except Exception as e:     # one bad row must not stop the scan
                    print(f'{time.strftime("%F %T")} {path!r}: not stored: {e}', file=sys.stderr, flush=True)
                done.add(key)
                n += 1
                if n % 2000 == 0:
                    db.commit()
                    print(f'{time.strftime("%F %T")} {root}: {n} files', file=sys.stderr, flush=True)
        db.execute("UPDATE roots SET finished = ?, nfiles = ? WHERE root = ?", (time.time(), n, root))
        db.commit()
        print(f'{time.strftime("%F %T")} {root}: done, {n} files', file=sys.stderr, flush=True)


def header(blob):
    from astropy.io import fits
    return fits.Header.fromstring(zlib.decompress(blob).decode('ascii', 'replace'), sep='\n')


def cmd_report(dbpath):
    import collections
    db = sqlite3.connect(dbpath, timeout=3600)   # a reader may hold it (NFS)
    n, u = db.execute("SELECT count(*), count(DISTINCT md5) FROM files").fetchone()
    print(f"ST-8 shaped files {n}, distinct data {u}")
    print("other FITS:", db.execute("SELECT count(*), sum(error IS NOT NULL) FROM other").fetchone())
    for row in db.execute("SELECT nx, ny, count(*), count(DISTINCT md5) FROM files GROUP BY 1, 2"):
        print("  shape %dx%d: %d files, %d distinct" % row)
    for row in db.execute("SELECT root, nfiles, finished IS NOT NULL FROM roots"):
        print("  root", *row)
    keys = collections.Counter()
    for (blob,) in db.execute("SELECT header FROM files ORDER BY random() LIMIT 3000"):
        keys.update(header(blob).keys())
    print("header keys in a sample of 3000:", ' '.join(f'{k}:{c}' for k, c in keys.most_common(60)))


def cmd_hot(dbpath, workers=2, prefixes=()):
    """The hot-pixel signature of one file of each distinct frame (md5) that has none yet
    (only of frames with a copy under one of prefixes, when given)."""
    db = sqlite3.connect(dbpath, timeout=3600)   # a reader may hold it (NFS)
    rows = db.execute("SELECT min(path), md5 FROM files GROUP BY md5 HAVING max(hot IS NOT NULL) = 0").fetchall()
    if prefixes:
        keep = {r[0] for r in db.execute("SELECT DISTINCT md5 FROM files WHERE "
                                         + " OR ".join("path LIKE ?" for _ in prefixes), [x + '%' for x in prefixes])}
        rows = [r for r in rows if r[1] in keep]
    todo = [r[0] for r in rows]
    print(f'{len(todo)} distinct frames without hot pixels', file=sys.stderr, flush=True)
    n = 0
    with ProcessPoolExecutor(workers) as ex:
        for path, hot in ex.map(_hot_of, todo, chunksize=8):
            if hot is not None:
                db.execute("UPDATE files SET hot = ?, nhot = ? WHERE path = ?",
                           (zlib.compress(hot.tobytes()), len(hot), path))
            n += 1
            if n % 1000 == 0:
                db.commit()
                print(f'{time.strftime("%F %T")} hot: {n}/{len(todo)}', file=sys.stderr, flush=True)
    db.commit()


def _hot_of(path):
    from astropy.io import fits
    warnings.simplefilter('ignore')
    try:
        with fits.open(path, memmap=False) as h:
            hdu = next(x for x in h if x.header.get('NAXIS', 0) == 2)
            return path, hot_pixels(hdu.data, hdu.header['NAXIS1'])
    except Exception:
        return path, None


SCALE = (15.5, 18.5)        # Meopta 109 mm f/1.7 on the KAF-1600: 9 um / 109 mm = 17.0"/px
FULL = {(1530, 1020), (1536, 1024)}
EPOCHS = ('/storage/scrap/md3/bart/old_archive-epochs/',)
CAL_ROOTS = EPOCHS + ('/storage/scrap/md3/bart/darks/', '/storage/scrap/md3/bart/flats/')
CAL_DAYS = 15
PREFER = ('/storage/scrap/md3/bart/old_archive-epochs/',)   # originals before work copies


def _hdr(blob):
    """Header text (zlib) -> {keyword: value string}; HIERARCH keywords under their own name."""
    h = {}
    for line in zlib.decompress(blob).decode('ascii', 'replace').split('\n'):
        if line.startswith('HIERARCH ') and '=' in line:
            k, v = line[9:].split('=', 1)
            k = k.strip()
        elif len(line) > 9 and line[8] == '=':
            k, v = line[:8].strip(), line[10:]
        else:
            continue
        v = v.split("'")[1] if v.lstrip().startswith("'") and v.count("'") >= 2 else v.split('/')[0]
        h.setdefault(k, v.strip())
    return h


def _time(h, path):
    """UTC datetime of the exposure: JD, CTIME, else the file name (YYYYMMDDhhmmss or YYMMDDhhmmss)."""
    import datetime as dt
    import re
    try:
        jd = float(h['JD'])
        if 2440000 < jd < 2470000:
            return dt.datetime(2000, 1, 1, 12) + dt.timedelta(days=jd - 2451545.0)
    except (KeyError, ValueError):
        pass
    try:
        t = float(h['CTIME'])
        if t > 9e8:
            return dt.datetime.utcfromtimestamp(t)
    except (KeyError, ValueError):
        pass
    b = os.path.basename(path)
    for rx, y0 in ((r'(20\d\d)(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)', 0), (r'(?<!\d)(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)(\d\d)', 2000)):
        m = re.search(rx, b)
        if m:
            try:
                y, mo, d, H, M, S = map(int, m.groups())
                return dt.datetime(y + y0, mo, d, H, M, S)
            except ValueError:
                pass
    return None


def _slot_target(path, h):
    """The camera slot (C0, C1, C2, ST8, WF ...) and the target from the source path or header."""
    import re
    parts = path.split('/')
    slot = next((x for x in reversed(parts[:-1]) if re.fullmatch(r'C\d+|ST8|WF|NF|CWF\d|CNF\d', x)), None)
    slot = slot or (h.get('CCD_NAME') or h.get('CAMERA') or 'Cx').replace(' ', '_')
    target = next((x for x in reversed(parts[:-1]) if re.fullmatch(r'-?\d{3,5}', x)), None)
    target = target or h.get('TARGET') or 'unknown'
    return slot, str(target).replace('/', '_')


def _scale(h):
    try:
        if 'CD1_1' in h:
            a, b = float(h['CD1_1']), float(h.get('CD1_2', 0))
            return 3600 * (a * a + b * b) ** 0.5
        if 'CDELT1' in h:
            return 3600 * abs(float(h['CDELT1']))
    except ValueError:
        pass
    return None


def _namekey(path):
    import re
    stem = re.sub(r'(-RA)?(\.fitz?|\.fits?\.gz|\.fz|\.fits\.fz)$', '', os.path.basename(path))
    stem = re.sub(r'-000$', '', stem)
    slot = next((x for x in reversed(path.split('/')[:-1]) if re.fullmatch(r'C\d+|ST8|WF', x)), '')
    return stem, slot


def cmd_build(dbpath, listpath, dest, execute=False):
    import collections
    import datetime as dt
    import shutil
    db = sqlite3.connect(dbpath, timeout=3600)
    files = {}
    for path, md5, nx, ny, blob in db.execute("SELECT path, md5, nx, ny, header FROM files"):
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        files[path] = (md5, nx, ny, blob)
    byname = {}
    for p in sorted(files, key=lambda x: (not x.startswith(PREFER), x)):
        if files[p][1:3] in FULL:
            byname.setdefault(_namekey(p), p)
    # 1. the objects: LIST at the Meopta's scale, by their real files
    want = {}                      # md5 -> kind
    srcs = {}                      # md5 -> set of source paths
    missing = 0
    for line in open(os.path.expanduser(listpath)):
        t = line.split()
        if len(t) < 2:
            continue
        try:
            sc = float(t[-1])
        except ValueError:
            continue
        if not SCALE[0] <= sc <= SCALE[1]:
            continue
        p = t[0].split('[')[0]
        r = os.path.realpath(p)
        if r not in files and not os.path.exists(r):
            r = byname.get(_namekey(p), r)       # the same frame (name and camera slot) elsewhere
        if r not in files:
            r2 = look(r)[1] if os.path.exists(r) else None
            if not isinstance(r2, dict):
                missing += 1
                continue
            files[r] = (r2['md5'], r2['nx'], r2['ny'], r2['header'])
        md5, nx, ny, blob = files[r]
        if (nx, ny) not in FULL:
            continue
        h = _hdr(blob)                       # the list has darks too, at the nominal 16.9999"/px
        typ = (h.get('IMGTYPE') or h.get('IMAGETYP') or '').lower()
        rel = '/' + r.lower().split('/bart/', 1)[-1]
        want[md5] = 'dark' if ('dark' in typ or '/dark' in rel) else 'flat' if ('flat' in typ or '/flat' in rel) else 'object'
        srcs.setdefault(md5, set()).update({p, r})
    # 2. the darks and flats taken within CAL_DAYS of a night with objects, in the archive's
    #    calibration trees and epochs; never of the narrow field (CNF*, NF slots)
    nights = set()
    objdirs = {os.path.dirname(p) for p, v in files.items() if want.get(v[0]) == 'object' and p.startswith(CAL_ROOTS)}
    for p, (md5, nx, ny, blob) in files.items():
        if want.get(md5) == 'object':
            t = _time(_hdr(blob), p)
            if t:
                nights.add((t - dt.timedelta(hours=12)).toordinal())
    for p, (md5, nx, ny, blob) in files.items():
        if md5 in want or (nx, ny) not in FULL or not p.startswith(CAL_ROOTS):
            continue
        h = _hdr(blob)
        typ = (h.get('IMGTYPE') or h.get('IMAGETYP') or '').lower()
        rel = p.lower().split('/bart/', 1)[-1]
        if 'dark' in typ or '/dark' in '/' + rel:
            kind = 'dark'
        elif 'flat' in typ or '/flat' in '/' + rel:
            kind = 'flat'
        elif os.path.dirname(p) in objdirs and not typ.startswith(('dark', 'flat', 'bias', 'zero')):
            kind = 'failed'                       # beside solved frames of the list, not solved itself
        else:
            continue
        slot = _slot_target(p, h)[0]
        if slot.startswith(('CNF', 'NF')) or '/nf/' in '/' + rel or '/cnf' in '/' + rel:
            continue
        t = _time(h, p)
        if t is None:
            continue
        n = (t - dt.timedelta(hours=12)).toordinal()
        if not any(n + d in nights for d in range(-CAL_DAYS, CAL_DAYS + 1)):
            continue
        want[md5] = kind
        srcs.setdefault(md5, set()).add(p)
    for p, (md5, *_r) in files.items():       # every copy of a wanted frame, for the manifest
        if md5 in want:
            srcs[md5].add(p)
    # 3. one file per frame: the original archive first, uncompressed / losslessly compressed before .gz
    def rank(p):
        return (not p.startswith(PREFER), p.endswith('.gz'), '/trash/' in p, len(p), p)
    plan = []
    for md5, kind in want.items():
        cands = sorted((p for p in srcs[md5] if p in files and os.path.exists(p)), key=rank)
        if not cands:
            continue
        src = cands[0]
        h = _hdr(files[src][3])
        t = _time(h, src)
        slot, target = _slot_target(src, h)
        night = (t - dt.timedelta(hours=12)).strftime('%Y%m%d') if t else 'undated'
        sub = {'dark': 'darks', 'flat': 'flats'}.get(kind, target)    # failed frames stay with their target
        d = os.path.join(dest, night[:4] if t else 'undated', night, slot, sub)
        plan.append((md5, kind, src, os.path.join(d, os.path.basename(src)), night, slot, sorted(srcs[md5])))
    size = sum(os.path.getsize(x[2]) for x in plan)
    print(f'objects {sum(1 for x in plan if x[1] == "object")}, darks {sum(1 for x in plan if x[1] == "dark")}, '
          f'flats {sum(1 for x in plan if x[1] == "flat")}, failed {sum(1 for x in plan if x[1] == "failed")}, '
          f'{size / 1e9:.1f} GB; list frames not readable {missing}', flush=True)
    print('by year:', sorted(collections.Counter((x[4][:4], x[1]) for x in plan).items()), flush=True)
    if not execute:
        return
    os.makedirs(dest, exist_ok=True)
    mpath = os.path.join(dest, 'manifest.tsv')
    listed = {line.split('\t', 1)[0] for line in open(mpath)} if os.path.exists(mpath) else set()
    with open(mpath, 'a') as man:
        for n, (md5, kind, src, dst, night, slot, all_src) in enumerate(sorted(plan, key=lambda x: x[3])):
            if os.path.exists(dst):
                if files.get(dst, (None,))[0] == md5 or os.path.getsize(dst) == os.path.getsize(src):
                    if os.path.relpath(dst, dest) not in listed:     # copied by a run stopped before its manifest flush
                        man.write('\t'.join((os.path.relpath(dst, dest), md5, kind, night, slot, src, ' '.join(all_src))) + '\n')
                    continue
                b, e = dst.split('.', 1) if '.' in os.path.basename(dst) else (dst, '')
                dst = f'{b}-{md5[:6]}.{e}' if e else f'{b}-{md5[:6]}'
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            man.write('\t'.join((os.path.relpath(dst, dest), md5, kind, night, slot, src, ' '.join(all_src))) + '\n')
            if n % 1000 == 0:
                man.flush()
                print(f'{time.strftime("%F %T")} copied {n}/{len(plan)}', flush=True)
    print(f'{time.strftime("%F %T")} done', flush=True)


BART = '/storage/scrap/md3/bart'
UNDARK_OK = 0.1          # |hot pixels of the dark left in the frame| below this: the dark used


def engine_ref(ref):
    """The archive copy of a path the RTS1 engine wrote in DARK / FLAT ('!/darks/...', '/images/...')."""
    ref = ref.strip().lstrip('!')
    c = []
    if ref.startswith('/darks/'):
        c += [BART + ref, BART + '/old_archive-epochs/archive' + ref[6:]]
    if ref.startswith('/images/'):
        r = ref[8:]
        c += [BART + '/old_archive-epochs/' + r, BART + '/old_archive-epochs/archive/' + r,
              BART + '/old_archive-epochs/archive/000/' + r]
    if ref.startswith('/flats/'):
        c += [BART + ref]
    for x in c:
        for e in ('', '.gz'):
            if os.path.exists(x + e):
                return x + e
    return None


def _image(path):
    import numpy as np
    from astropy.io import fits
    warnings.simplefilter('ignore')
    with fits.open(path) as h:
        hdu = next(u for u in h if u.header.get('NAXIS') == 2)
        return hdu.data.astype(np.float64)


def _local_excess(a, idx, r=2):
    """a at the flat indices idx minus the median of its (2r+1)^2 neighbourhood."""
    import numpy as np
    ny, nx = a.shape
    y, x = np.divmod(idx, nx)
    out = np.empty(len(idx))
    for k, (yy, xx) in enumerate(zip(y, x)):
        w = a[max(0, yy - r):yy + r + 1, max(0, xx - r):xx + r + 1]
        out[k] = a[yy, xx] - np.median(w)
    return out


_dark_cache = {}


def _dark_hot(dpath):
    import numpy as np
    from scipy.ndimage import median_filter
    if dpath not in _dark_cache:
        d = _image(dpath)
        dx = d - median_filter(d, 5)
        s = 1.4826 * np.median(np.abs(dx - np.median(dx)))
        hot = np.argsort(dx.ravel())[-200:]
        hot = hot[dx.ravel()[hot] > 8 * s]
        _dark_cache.clear()
        _dark_cache[dpath] = (d, hot, dx.ravel()[hot])
    return _dark_cache[dpath]


def _undark_one(args):
    import numpy as np
    path, dest, dref = args
    dpath = engine_ref(dref)
    if not dpath:
        return path, dref, '-', 'notfound', '', '', ''
    try:
        f = _image(os.path.join(dest, path))
        d, hot, e_d = _dark_hot(dpath)
    except Exception as e:
        return path, dref, dpath, 'unreadable', '', '', f'{type(e).__name__}'[:40]
    if d.shape != f.shape:
        return path, dref, dpath, 'shape', '', '', ''
    if len(hot) < 20:
        return path, dref, dpath, 'nohot', '', '', ''
    left = float(np.median(_local_excess(f, hot) / e_d))
    back = float(np.median(_local_excess(f + d, hot) / e_d))
    clip = float(np.mean(f <= 0))
    status = 'ok' if abs(left) < UNDARK_OK and abs(back - 1) < UNDARK_OK else 'mismatch'
    return path, dref, dpath, status, f'{left:+.3f}', f'{back:.3f}', f'{clip:.5f}', undark_class(status, left)


UNDARK_CLASSES = {
    'A': 'the dark named was subtracted: raw = frame + dark',
    'B': 'subtracted with a warmer dark (its hot pixels left negative): raw = frame + dark, then a better dark',
    'C': 'DARK written but not subtracted (its hot pixels at full strength): the frame is raw',
    'D': 'ambiguous (left 0.1-0.8 or above 1.2): not used for now',
    'X': 'dark not found / unreadable / no hot pixels: not used'}


def undark_class(status, left):
    if status == 'ok':
        return 'A'
    if status != 'mismatch' or left is None:
        return 'X'
    if left <= -UNDARK_OK:
        return 'B'
    if 0.8 <= left <= 1.2:
        return 'C'
    return 'D'


FOREIGN_MIN, FOREIGN_MAX, FOREIGN_ROWS = 20, 60, 23   # first rows found foreign: masked, >= 23 (64 KiB + 1)


def load_tables(dest):
    """{'undark': {path: row}, 'foreign': {path: rows to mask from row 0}} of an archive."""
    und = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'undark.tsv'))
           if not l.startswith('#')} if os.path.exists(os.path.join(dest, 'undark.tsv')) else {}
    foreign = {}
    if os.path.exists(os.path.join(dest, 'damaged-rows.tsv')):
        for l in open(os.path.join(dest, 'damaged-rows.tsv')):
            if l.startswith('#'):
                continue
            t = l.split('\t')
            if t[1] != 'unreadable' and FOREIGN_MIN <= int(t[2]) <= FOREIGN_MAX:
                foreign[t[0]] = max(FOREIGN_ROWS, int(t[2]) + 1)
    return {'undark': und, 'foreign': foreign}


def raw_image(dest, path, undark=None, foreign=None):
    """The raw data of an archived frame (numpy float), undoing an RTS1 dark subtraction (class A, B);
    None for a frame that cannot be made raw (D, X).  undark: {path: row} of undark.tsv.
    foreign: {path: n} (load_tables): the first n rows, written over by the pipeline / imgproc race
    (the file moved before it was closed), are set to NaN.
    Flat-divided frames (engine-calibrated.tsv with FLAT) are the caller's to leave out."""
    import numpy as np
    if undark is None or path not in undark:
        a = _image(os.path.join(dest, path))
    else:
        r = undark[path]
        c = r[7] if len(r) > 7 else undark_class(r[3], float(r[4]) if r[4] else None)
        if c in ('A', 'B'):
            a = _image(os.path.join(dest, path)) + _image(r[2])
        elif c == 'C':
            a = _image(os.path.join(dest, path))
        else:
            return None
    if foreign and path in foreign:
        a[:foreign[path]] = np.nan
    return a


def cmd_undark(dest, workers=2):
    from concurrent.futures import ProcessPoolExecutor
    out = os.path.join(dest, 'undark.tsv')
    done = set()
    if os.path.exists(out):
        done = {line.split('\t', 1)[0] for line in open(out) if not line.startswith('#')}
    todo = []
    for line in open(os.path.join(dest, 'engine-calibrated.tsv')):
        if line.startswith('#'):
            continue
        path, kind, dref, fref = line.rstrip('\n').split('\t')
        if kind in ('object', 'failed') and dref != '-' and fref == '-' and path not in done:
            todo.append((path, dest, dref))
    todo.sort(key=lambda t: t[2])           # one dark after another: its hot pixels are computed once
    print(f'{time.strftime("%F %T")} undark: {len(todo)} frames to check, {len(done)} done before', flush=True)
    new = not os.path.exists(out)
    with open(out, 'a') as o, ProcessPoolExecutor(workers) as ex:
        if new:
            o.write('# path\tDARK\tdark file\tstatus\thot pixels of the dark left in the frame (0 = that dark was '
                    'subtracted)\tin frame + dark (1)\tfraction of pixels <= 0 (incl. 6 zero edge columns of the 1536 format)\tclass\n')
            o.write(''.join(f'# class {k}: {v}\n' for k, v in UNDARK_CLASSES.items()))
        order = todo                        # chunks of 50 in dark order: a worker mostly keeps its dark
        for n, r in enumerate(ex.map(_undark_one, order, chunksize=50)):
            o.write('\t'.join(map(str, r)) + '\n')
            if n % 1000 == 0:
                o.flush()
                print(f'{time.strftime("%F %T")} undark: {n}/{len(order)}', flush=True)
    print(f'{time.strftime("%F %T")} undark: done', flush=True)


def row_scores(a):
    """Robust spread of each row against the column profile of the frame's middle rows (1 = typical)."""
    import numpy as np
    ny = a.shape[0]
    good = np.median(a[ny // 4: 3 * ny // 4], axis=0)
    d = a - good[None, :]
    d = d - np.median(d, axis=1, keepdims=True)
    sc = np.median(np.abs(d), axis=1)
    return sc / max(float(np.median(sc[ny // 4: 3 * ny // 4])), 1e-9)


def damaged_rows(a, maxrows=300, minratio=1.8):
    """(rows from the start, rows from the end, step ratios) of a block of foreign rows: from the edge
    (row 0 / the last row skipped: they often stand out alone) a run of rows evenly far from the
    frame's column profile, ending in a sharp step down to normal rows.  The example (2002-04-05)
    has rows 1-21 (0-based) of another exposure of the field: 64 KiB of pixels."""
    import numpy as np
    sc = row_scores(a)
    out = []
    for seq in (sc[1:maxrows + 1], sc[::-1][1:maxrows + 1]):
        best = (0.0, 0)
        for n in range(3, maxrows - 31):
            inside, after = seq[:n], seq[n + 1:n + 31]
            b = float(np.median(after))
            r = float(np.median(inside)) / max(b, 1e-9)
            if r > minratio and np.percentile(inside, 10) > 1.3 * b and seq[n + 1] < 1.3 * b and r > best[0]:
                best = (r, n)
        out.append((best[1] + 1 if best[1] else 0, round(best[0], 2)))
    return out[0][0], out[1][0], (out[0][1], out[1][1])


def _rows_one(args):
    dest, path = args
    try:
        a = _image(os.path.join(dest, path))
    except Exception as e:
        return path, 'unreadable', '', '', type(e).__name__
    if a.shape[1] == 1536:
        a = a[:, :1526]                         # the zero edge columns (and an offset window) of the format
    n0, n1, (r0, r1) = damaged_rows(a)
    return path, f'{a.shape[0]}x{a.shape[1]}', str(n0), str(n1), f'{r0} {r1}'


def cmd_rows(dest, workers=2):
    from concurrent.futures import ProcessPoolExecutor
    out = os.path.join(dest, 'damaged-rows.tsv')
    done = {line.split('\t', 1)[0] for line in open(out) if not line.startswith('#')} if os.path.exists(out) else set()
    todo = [line.split('\t', 1)[0] for line in open(os.path.join(dest, 'manifest.tsv'))]
    todo = [p for p in todo if p not in done]
    print(f'{time.strftime("%F %T")} rows: {len(todo)} frames', flush=True)
    with open(out, 'a') as o, ProcessPoolExecutor(workers) as ex:
        if not done:
            o.write('# path\tshape\tforeign rows at the start (row 0 on)\tat the end\tstep ratios (start end)\n')
        for n, r in enumerate(ex.map(_rows_one, [(dest, p) for p in todo], chunksize=20)):
            o.write('\t'.join(r) + '\n')
            if n % 1000 == 0:
                o.flush()
                print(f'{time.strftime("%F %T")} rows: {n}/{len(todo)}', flush=True)
    print(f'{time.strftime("%F %T")} rows: done', flush=True)


def exposure(h):
    """EXPOSURE in seconds (the 2002 headers give 1/100 s: 12000 = 120 s)."""
    e = h.get('EXPOSURE', h.get('EXPTIME'))
    try:
        e = float(e)
    except (TypeError, ValueError):
        return None
    return round(e / 100 if e > 1000 else e, 2)


def window(a):
    """The readout-window key: the all-zero columns of the frame ('std' = 1530-1535, 'none', or the list)."""
    import numpy as np
    z = np.flatnonzero((np.nan_to_num(a, nan=1) <= 0).all(axis=0)).tolist()
    if z == list(range(1530, 1536)):
        return 'std'
    if not z:
        return 'none'
    return 'z' + '-'.join(map(str, z)) if len(z) <= 8 else f'z{len(z)}'


def _cams(dest):
    cam = {}
    for line in open(os.path.join(dest, 'cameras.tsv')):
        if not line.startswith('#'):
            n, sl, c = line.split('\t')[:3]
            cam[(n, sl)] = c
    return cam


def _frame_info(args):
    """(exposure, zero-column window, shape, ccd temp, hot pixels of a dark or None)."""
    dest, dst, kind, tabs = args
    import numpy as np
    from astropy.io import fits
    warnings.simplefilter('ignore')
    try:
        with fits.open(os.path.join(dest, dst)) as h:
            hd = next(u for u in h if u.header.get('NAXIS') == 2).header
        a = raw_image(dest, dst, tabs['undark'], tabs['foreign'])
    except Exception:
        return dst, None
    if a is None:
        return dst, None
    hot = hot_pixels(np.nan_to_num(a, nan=float(np.nanmedian(a))), a.shape[1]) if kind == 'dark' else None
    return dst, (exposure(hd), window(a), a.shape, hd.get('CAMD_CCD'), hot)


def _combine(stack):
    import numpy as np
    st = np.array(stack)
    if len(st) < 5:
        return np.nanmedian(st, axis=0)
    med = np.nanmedian(st, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(st - med), axis=0)
    ok = np.abs(st - med) <= 3 * np.maximum(mad, 1)
    with np.errstate(invalid='ignore'):
        return np.where(ok.sum(0) > 0, np.nansum(np.where(ok, st, 0), 0) / ok.sum(0), med)


def _hot_shift(hot, core, nx):
    """The shift (dy, dx) that puts most of the hot pixels (1536-stride indices) on the core set."""
    import numpy as np
    y, x = np.divmod(np.asarray(hot, np.int64), 1536)
    best = (0, (0, 0))
    for dy in range(-3, 4):
        for dx in range(-40, 41):
            n = len(set(((y + dy) * 1536 + x + dx).tolist()) & core)
            if n > best[0]:
                best = (n, (dy, dx))
    return best


def _combine_one(args):
    import numpy as np
    from astropy.io import fits
    dest, rel, key, ds, temps, tabs = args
    c, n, e, w, shape = key
    m = _combine([raw_image(dest, d, tabs['undark'], tabs['foreign']) for d in ds]).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
    h = fits.Header()
    h['CAMERA'] = c; h['NIGHT'] = n; h['EXPTIME'] = e; h['WINDOW'] = (w, 'frame shift dy,dx of the hot pixels')
    h['NCOMBINE'] = len(ds)
    if temps:
        h['CCD_TEMP'] = round(sum(temps) / len(temps), 1)
    h['COMBINE'] = 'median' if len(ds) < 5 else 'mean, 3 sigma (MAD) clipped'
    for i, d in enumerate(ds[:99]):
        h[f'IMCMB{i + 1:03d}'] = os.path.basename(d)
    fits.PrimaryHDU(m, h).writeto(os.path.join(dest, rel), overwrite=True)
    return rel, f'{float(np.nanmedian(m)):.0f}', h.get('CCD_TEMP', '-')


def cmd_masterdarks(dest, workers=2, minn=3):
    import collections
    import datetime as dt
    import numpy as np
    from astropy.io import fits
    from concurrent.futures import ProcessPoolExecutor
    tabs = load_tables(dest)
    cam = _cams(dest)
    eng = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'engine-calibrated.tsv'))
           if not l.startswith('#')}
    darks, objs = [], []
    for line in open(os.path.join(dest, 'manifest.tsv')):
        dst, md5, kind, night, slot = line.split('\t')[:5]
        c = cam.get((night, slot))
        if c not in ('ST8-A', 'ST8-B'):
            continue
        if kind == 'dark' and dst not in eng:          # not dark-subtracted by the engine itself
            darks.append((dst, c, night))
        elif kind in ('object', 'failed'):
            e = eng.get(dst)
            if e and e[3] != '-':                      # flat-divided: left out
                continue
            objs.append((dst, c, night))
    print(f'{time.strftime("%F %T")} masterdarks: {len(darks)} darks, {len(objs)} raw objects', flush=True)
    info = {}
    with ProcessPoolExecutor(workers) as ex:
        allf = [(dest, d, 'dark', tabs) for d, c, n in darks] + [(dest, d, 'object', tabs) for d, c, n in objs]
        for k, (dst, r) in enumerate(ex.map(_frame_info, allf, chunksize=20)):
            info[dst] = r
            if k % 5000 == 0:
                print(f'{time.strftime("%F %T")} masterdarks: read {k}/{len(allf)}', flush=True)
    # the readout window as the frame shift of the hot pixels: darks against their camera's core,
    # objects from shifts.tsv (the zero edge columns are no key: they come and go, clipping makes more)
    cnt = collections.defaultdict(collections.Counter); nd = collections.Counter()
    for d, c, n in darks:
        r = info.get(d)
        if r and r[4] is not None and r[2][1] == 1536:
            cnt[c].update(r[4].tolist()); nd[c] += 1
    core = {c: {x for x, k in cnt[c].items() if k >= 0.3 * nd[c]} for c in cnt}
    dshift = {}
    for d, c, n in darks:
        r = info.get(d)
        if r and r[4] is not None and c in core:
            hot = r[4] if r[2][1] == 1536 else [(i // 1536 + 1) * 1536 + i % 1536 + 1 for i in r[4].tolist()]
            k, sh = _hot_shift(hot, core[c], r[2][1])     # 1530 frames mapped by (+1, +1): 0,0 = normal, as shifts.tsv
            dshift[d] = f'{-sh[0]},{-sh[1]}' if k >= 10 else '?'      # shifts.tsv convention
    oshift = {}
    if os.path.exists(os.path.join(dest, 'shifts.tsv')):
        for line in open(os.path.join(dest, 'shifts.tsv')):
            if not line.startswith('#'):
                t = line.split('\t')
                oshift[t[0]] = t[2] if t[2] != '-' else '0,0'
    groups = collections.defaultdict(list)
    for d, c, n in darks:
        r = info.get(d)
        if r and r[0] and dshift.get(d, '?') != '?':
            groups[(c, n, r[0], dshift[d], r[2])].append(d)
    os.makedirs(os.path.join(dest, 'calib', 'darks'), exist_ok=True)
    jobs = []
    for key, ds in sorted(groups.items()):
        if len(ds) < minn:
            continue
        c, n, e, w, shape = key
        temps = [float(info[d][3]) for d in ds if info[d][3] is not None]
        rel = os.path.join('calib', 'darks', c, n, f'dark-{e:g}s-{w.replace(",", "_")}.fits')
        jobs.append((dest, rel, key, ds, temps, tabs))
    masters = []
    with open(os.path.join(dest, 'calib', 'darks.tsv'), 'w') as tab, ProcessPoolExecutor(workers) as ex:
        tab.write('# master dark\tcamera\tnight\texposure [s]\twindow (frame shift dy,dx)\tframes combined\tmedian [ADU]\tccd temp (mean, if known)\n')
        for j, (rel, med, temp) in zip(jobs, ex.map(_combine_one, jobs)):
            c, n, e, w, shape = j[2]
            masters.append((rel, c, n, e, w, shape))
            tab.write('\t'.join(map(str, (rel, c, n, e, w, len(j[3]), med, temp))) + '\n')
            tab.flush()
    print(f'{time.strftime("%F %T")} masterdarks: {len(masters)} master darks', flush=True)
    cmd_darkfor(dest, workers)


DARK_NEAR = 7     # [nights] a master of the same exposure this near is used as it is


def _obj_info(args):
    dest, dst = args
    from astropy.io import fits
    warnings.simplefilter('ignore')
    try:
        with fits.open(os.path.join(dest, dst)) as h:
            hd = next(u for u in h if u.header.get('NAXIS') == 2).header
        return dst, (exposure(hd), (int(hd['NAXIS2']), int(hd['NAXIS1'])))
    except Exception:
        return dst, None


def shifted(a, dy, dx):
    """The dark of a frame read with the window shifted by (dy, dx) (shifts.tsv: the camera's pixel
    (y, x) is the frame's pixel (y + dy, x + dx)); NaN where the master has no pixel."""
    import numpy as np
    out = np.full(a.shape, np.nan, np.float32)
    ny, nx = a.shape
    ys, xs = slice(max(0, -dy), min(ny, ny - dy)), slice(max(0, -dx), min(nx, nx - dx))
    out[max(0, dy):min(ny, ny + dy), max(0, dx):min(nx, nx + dx)] = a[ys, xs]
    return out


def fits_header(path):
    from astropy.io import fits
    return fits.getheader(path)


def dark_for(dest, row):
    """The dark (numpy float32) of a raw object from its darkfor.tsv row (as split by tabs)."""
    import numpy as np
    obj, cam, e, sh, rel, away, de, bias = row[:8]
    m = _image(os.path.join(dest, rel)).astype(np.float32)
    if float(de) != float(e):
        # the bias pattern, its level set to this master's level less the median current
        # (the level drifts from dark to dark: camera B's 120 s darks are not above its 20 s ones)
        b = _image(os.path.join(dest, bias)).astype(np.float32)
        q = float(fits_header(os.path.join(dest, bias)).get('MEDCURR', 0.0))
        b = b - np.nanmedian(b) + (np.nanmedian(m) - q * float(de))
        m = b + (m - b) * (float(e) / float(de))
    dy, dx = map(int, sh.split(','))
    return shifted(m, dy, dx) if (dy, dx) != (0, 0) else m


def cmd_darkfor(dest, workers=2):
    import collections
    import datetime as dt
    import numpy as np
    from astropy.io import fits
    from concurrent.futures import ProcessPoolExecutor
    cam = _cams(dest)
    eng = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'engine-calibrated.tsv'))
           if not l.startswith('#')}
    und = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'undark.tsv'))
           if not l.startswith('#')}
    objs = []
    for line in open(os.path.join(dest, 'manifest.tsv')):
        dst, md5, kind, night, slot = line.split('\t')[:5]
        c = cam.get((night, slot))
        if c in ('ST8-A', 'ST8-B') and kind in ('object', 'failed') and night[:8].isdigit():
            e = eng.get(dst)
            if e and e[3] != '-':
                continue                                   # flat-divided
            if dst in und and und[dst][7] not in ('A', 'B', 'C'):
                continue                                   # cannot be made raw
            objs.append((dst, c, night))
    oshift = {}
    for line in open(os.path.join(dest, 'shifts.tsv')):
        if not line.startswith('#'):
            t = line.split('\t')                         # a shift only where most bands agree (bright
            if t[2] not in ('-', '?', '') and int(t[3]) >= 5 and int(t[3]) >= 0.5 * int(t[4]):
                oshift[t[0]] = t[2]                       # frames give single-band false shifts)
    masters = []
    for line in open(os.path.join(dest, 'calib', 'darks.tsv')):
        if not line.startswith('#'):
            rel, c, n, e, w = line.split('\t')[:5]
            if w == '0,0':
                masters.append((rel, c, n, float(e)))
    day = lambda n: dt.date(int(n[:4]), int(n[4:6]), int(n[6:8])).toordinal()
    shape = {}
    for rel, c, n, e in masters:
        shape[rel] = fits.getdata(os.path.join(dest, rel)).shape
    # bias: camera A's 1 s masters; camera B (no 1 s darks): 2 D60 - D120 of a night with both
    os.makedirs(os.path.join(dest, 'calib', 'bias'), exist_ok=True)
    biases = []
    for rel, c, n, e in masters:
        if e <= 1.0:
            biases.append((rel, c, n, shape[rel], '1 s master'))
    pairs = collections.defaultdict(dict)
    for rel, c, n, e in masters:
        pairs[(c, n, shape[rel])][e] = rel
    for (c, n, shp), d in sorted(pairs.items()):
        ts = sorted(t for t in d if t > 1.0)
        if len(ts) < 2 or any(b[1] == c and b[2] == n and b[3] == shp for b in biases):
            continue
        t1, t2 = ts[0], ts[-1]                             # SBIG: no processing, dark = bias + current t
        b = (t2 * _image(os.path.join(dest, d[t1])) - t1 * _image(os.path.join(dest, d[t2]))) / (t2 - t1)
        rel = os.path.join('calib', 'bias', c, f'{n}-bias-{shp[1]}.fits')
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        h = fits.Header(); h['CAMERA'] = c; h['NIGHT'] = n
        h['BIASFROM'] = f'({t2:g} D{t1:g} - {t1:g} D{t2:g}) / {t2 - t1:g}'
        h['DARK1'] = os.path.basename(d[t1]); h['DARK2'] = os.path.basename(d[t2])
        q = (float(np.nanmedian(_image(os.path.join(dest, d[t2])))) - float(np.nanmedian(_image(os.path.join(dest, d[t1]))))) / (t2 - t1)
        h['MEDCURR'] = (round(max(q, 0.0), 4), 'ADU/s, median dark current (0 if the pair says < 0)')
        fits.PrimaryHDU(b.astype(np.float32), h).writeto(os.path.join(dest, rel), overwrite=True)
        biases.append((rel, c, n, shp, h['BIASFROM']))
    with open(os.path.join(dest, 'calib', 'bias.tsv'), 'w') as tab:
        tab.write('# bias (only the pattern is used: its level is set from the dark scaled)\tcamera\tnight\tshape\tfrom\tmedian [ADU]\tmedian current [ADU/s]\n')
        for rel, c, n, shp, how in biases:
            q = fits.getheader(os.path.join(dest, rel)).get('MEDCURR', 0.0)
            tab.write(f'{rel}\t{c}\t{n}\t{shp[1]}x{shp[0]}\t{how}\t{float(np.nanmedian(_image(os.path.join(dest, rel)))):.0f}\t{q}\n')
    print(f'{time.strftime("%F %T")} darkfor: {len(objs)} objects, {len(masters)} masters, {len(biases)} biases', flush=True)
    info = {}
    with ProcessPoolExecutor(workers) as ex:
        for k, (dst, r) in enumerate(ex.map(_obj_info, [(dest, d) for d, c, n in objs], chunksize=50)):
            info[dst] = r
            if k % 10000 == 0:
                print(f'{time.strftime("%F %T")} darkfor: read {k}/{len(objs)}', flush=True)
    by = collections.defaultdict(list)
    for rel, c, n, e in masters:
        by[(c, shape[rel])].append((day(n), rel, e))
    bby = collections.defaultdict(list)
    for rel, c, n, shp, how in biases:
        bby[(c, shp)].append((day(n), rel))
    stat = collections.Counter()
    with open(os.path.join(dest, 'calib', 'darkfor.tsv'), 'w') as tab:
        tab.write('# raw object\tcamera\texposure [s]\twindow shift dy,dx\tmaster dark\tnights away\t'
                  'master exposure [s]\tbias (when scaled)\thow\n')
        for d, c, n in objs:
            r = info.get(d)
            if not r or not r[0]:
                stat['no exposure'] += 1
                continue
            e, shp = r
            sh = oshift.get(d, '0,0')
            nd = day(n)
            cands = by.get((c, shp), [])
            same = [x for x in cands if x[2] == e]
            near_same = min(same, key=lambda x: abs(x[0] - nd)) if same else None
            other = [x for x in cands if x[2] != e and x[2] > 1.0]
            near_other = min(other, key=lambda x: (abs(x[0] - nd), abs(x[2] - e))) if other else None
            bs = bby.get((c, shp), [])
            pick = how = None
            if near_same and abs(near_same[0] - nd) <= DARK_NEAR:
                pick, how = near_same, 'same exposure'
            elif near_other and bs and abs(near_other[0] - nd) <= DARK_NEAR:
                pick, how = near_other, 'scaled'
            elif near_same and (not (near_other and bs) or abs(near_same[0] - nd) <= abs(near_other[0] - nd)):
                pick, how = near_same, 'same exposure, far'
            elif near_other and bs:
                pick, how = near_other, 'scaled, far'
            if not pick:
                stat['no master'] += 1
                continue
            bias = '-'
            if pick[2] != e:
                bias = min(bs, key=lambda x: abs(x[0] - pick[0]))[1]
            if sh != '0,0':
                how += ', shifted'
            tab.write('\t'.join(map(str, (d, c, e, sh, pick[1], pick[0] - nd, pick[2], bias, how))) + '\n')
            away = abs(pick[0] - nd)
            stat[how + (' (same night)' if away == 0 else ' (<= 7 nights)' if away <= 7 else ' (> 7 nights)')] += 1
    print(f'{time.strftime("%F %T")} darkfor: {dict(sorted(stat.items()))}', flush=True)


# The pixel-to-pixel structure of the flat goes with the camera's mounting, not with the filter
# (cloud flats of one epoch agree across R/V/I/none at the noise level; camera A's differ before
# and after it was put back with a new focusing thread on 2004-06-27, BART-historie).
FLAT_EPOCHS = [('ST8-A', '00000000', '20040627', 'A1'), ('ST8-A', '20040627', '99999999', 'A2'),
               ('ST8-B', '00000000', '99999999', 'B')]
CLOUD_LEVEL, CLOUD_STARS = (3000, 40000), 200     # cloud frames: level [ADU], at most this many 8 sigma peaks
FLAT_SMOOTH = 31                                  # [px] median removed: vignetting and tilt left to pyrt


def flat_epoch(camera, night):
    for c, a, b, name in FLAT_EPOCHS:
        if c == camera and a <= night < b:
            return name
    return None


def _cloud_one(args):
    dest, r, tabs = args
    import numpy as np
    from astropy.io import fits
    from scipy.ndimage import uniform_filter, median_filter
    warnings.simplefilter('ignore')
    try:
        with fits.open(os.path.join(dest, r[0])) as h:
            hd = next(u for u in h if u.header.get('NAXIS') == 2).header
        a = raw_image(dest, r[0], tabs['undark'], tabs['foreign'])
        if a is None:
            return None
        a = a[30:1000, 10:1520]
        med = float(np.nanmedian(a))
        sub = np.nan_to_num(a[::4, ::4], nan=med)
        sm = median_filter(sub, 9)
        resid = sub - sm
        mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        big = uniform_filter(sm, 60)
        return (r[0], r[1], str(hd.get('FILTER', '?')).strip(), r[2], round(med), round(mad, 1),
                int((resid > 8 * max(mad, 1)).sum()), round(float(np.percentile(big, 95) - np.percentile(big, 5))))
    except Exception:
        return None


def cmd_cloudscan(dest, workers=2):
    from concurrent.futures import ProcessPoolExecutor
    tabs = load_tables(dest)
    rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'darkfor.tsv')) if not l.startswith('#')]
    with open(os.path.join(dest, 'calib', 'clouds.tsv'), 'w') as out, ProcessPoolExecutor(workers) as ex:
        out.write('path\tcamera\tfilter\texposure\tlevel\tnoise\tstars\tlarge-scale range\n')
        for k, res in enumerate(ex.map(_cloud_one, [(dest, r, tabs) for r in rows], chunksize=20)):
            if res:
                out.write('\t'.join(map(str, res)) + '\n')
            if k % 5000 == 0:
                print(f'{time.strftime("%F %T")} cloudscan: {k}/{len(rows)}', flush=True)


def _to1536(a):
    """A 1530x1020 frame in the 1536x1024 frame of the same camera: at (+1, +1)."""
    import numpy as np
    if a.shape == (1024, 1536):
        return a
    out = np.full((1024, 1536), np.nan, np.float32)
    out[1:1021, 1:1531] = a
    return out


def _flat_one(args):
    """A frame divided by its FLAT_SMOOTH median, stars masked (NaN), in 1536x1024."""
    dest, path, drow, tabs, kind = args
    import numpy as np
    from scipy.ndimage import median_filter, binary_dilation
    warnings.simplefilter('ignore')
    try:
        a = (raw_image(dest, path, tabs['undark'], tabs['foreign']) if kind == 'cloud'
             else _image(os.path.join(dest, path)).astype(np.float32)) - dark_for(dest, drow)
    except Exception:
        return None
    if a.shape[1] == 1536:
        a[:, 1530:] = np.nan
    sm = median_filter(np.nan_to_num(a, nan=float(np.nanmedian(a))), FLAT_SMOOTH)
    q = a / sm
    res = a - sm
    mad = 1.4826 * np.nanmedian(np.abs(res - np.nanmedian(res)))
    q[binary_dilation(res > 5 * mad, iterations=3)] = np.nan
    return _to1536(q.astype(np.float32))


def _flat_dark_row(dest, path, cam, night, e, masters, biases):
    """A darkfor-like row for a flat frame (flats are not in darkfor.tsv)."""
    import datetime as dt
    day = lambda n: dt.date(int(n[:4]), int(n[4:6]), int(n[6:8])).toordinal()
    nd = day(night)
    same = [m for m in masters if m[3] == e]
    m = min(same or masters, key=lambda m: abs(day(m[2]) - nd))
    b = min(biases, key=lambda b: abs(day(b[2]) - day(m[2])))[0] if biases else '-'
    return (path, cam, e, '0,0', m[0], 0, m[3], b)


def cmd_flats(dest, workers=2, nmax=400, per_night=6):
    import collections
    import random
    import numpy as np
    from astropy.io import fits
    from concurrent.futures import ProcessPoolExecutor
    tabs = load_tables(dest)
    cam = _cams(dest)
    df = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'darkfor.tsv'))
          if not l.startswith('#')}
    eng = {l.split('\t', 1)[0] for l in open(os.path.join(dest, 'engine-calibrated.tsv')) if not l.startswith('#')}
    masters = [l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'darks.tsv')) if not l.startswith('#')]
    masters = [(m[0], m[1], m[2], float(m[3])) for m in masters if m[4] == '0,0']
    biases = [l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'bias.tsv')) if not l.startswith('#')]
    shape_of = lambda rel: fits.getheader(os.path.join(dest, rel))['NAXIS1']
    mshape = {m[0]: shape_of(m[0]) for m in masters}
    cand = collections.defaultdict(list)          # epoch -> [(kind, path, dark row)]
    for r in (l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'clouds.tsv'))):
        if r[0] == 'path' or r[0] not in df or df[r[0]][3] != '0,0':
            continue
        if not (CLOUD_LEVEL[0] <= float(r[4]) <= CLOUD_LEVEL[1] and int(r[6]) <= CLOUD_STARS):
            continue
        ep = flat_epoch(r[1], r[0].split('/')[1])
        if ep:
            cand[ep].append(('cloud', r[0], df[r[0]]))
    for line in open(os.path.join(dest, 'manifest.tsv')):
        dst, md5, kind, night, slot = line.split('\t')[:5]
        c = cam.get((night, slot))
        if kind != 'flat' or dst in eng or c not in ('ST8-A', 'ST8-B'):
            continue
        ep = flat_epoch(c, night)
        if not ep:
            continue
        with fits.open(os.path.join(dest, dst)) as h:
            u = next(x for x in h if x.header.get('NAXIS') == 2)
            e = exposure(u.header); lev = float(np.median(u.data[::8, ::8]))
        if e is None or not 5000 <= lev <= 40000:
            continue
        ms = [m for m in masters if m[1] == c and mshape[m[0]] == u.header['NAXIS1']]
        bs = [b for b in biases if b[1] == c and b[3].startswith(str(u.header['NAXIS1']))]
        if ms:
            cand[ep].append(('flat', dst, _flat_dark_row(dest, dst, c, night, e, ms, bs)))
    os.makedirs(os.path.join(dest, 'calib', 'flats'), exist_ok=True)
    with open(os.path.join(dest, 'calib', 'flats.tsv'), 'w') as tab:
        tab.write('# flat (1536x1024; 1530x1020 frames take [1:1021, 1:1531])\tcamera\tfrom night\tto night\t'
                  'frames (real flats + clouds)\tnights\tpixel rms\tnoise (half vs half / 2)\n')
        for c, a, b, ep in FLAT_EPOCHS:
            random.seed(11)
            real = [x for x in cand[ep] if x[0] == 'flat']; cl = [x for x in cand[ep] if x[0] == 'cloud']
            random.shuffle(real); random.shuffle(cl)
            pick, by = [], collections.Counter()
            for x in real + cl:                       # real flats first, at most per_night from a night
                n = x[1].split('/')[1]
                if by[n] < per_night and len(pick) < nmax:
                    pick.append(x); by[n] += 1
            with ProcessPoolExecutor(workers) as ex:
                st = [q for q in ex.map(_flat_one, [(dest, x[1], x[2], tabs, x[0]) for x in pick], chunksize=4)
                      if q is not None]
            st = np.array(st)
            flat = np.nanmedian(st, 0)
            core = (slice(40, 990), slice(40, 1490))
            noise = float(np.nanstd((np.nanmedian(st[::2], 0) - np.nanmedian(st[1::2], 0))[core])) / 2
            rel = os.path.join('calib', 'flats', f'flat-{ep}.fits')
            h = fits.Header(); h['CAMERA'] = c; h['EPOCH'] = ep; h['FROM'] = a; h['TO'] = b
            h['NCOMBINE'] = len(st); h['NREAL'] = sum(x[0] == 'flat' for x in pick)
            h['FLATTYPE'] = ('pixel-to-pixel', f'frames / their {FLAT_SMOOTH} px median, stars masked')
            fits.PrimaryHDU(flat.astype(np.float32), h).writeto(os.path.join(dest, rel), overwrite=True)
            nreal = sum(x[0] == 'flat' for x in pick)
            tab.write(f'{rel}\t{c}\t{a}\t{b}\t{nreal} + {len(pick) - nreal}\t{len(by)}\t'
                      f'{float(np.nanstd(flat[core])):.4f}\t{noise:.4f}\n')
            tab.flush()
            print(f'{time.strftime("%F %T")} flats: {ep}: {nreal} real + {len(pick) - nreal} clouds from {len(by)} nights, '
                  f'rms {float(np.nanstd(flat[core])):.4f}, noise {noise:.4f}', flush=True)


def flat_for(dest, camera, night, shape):
    """The pixel-to-pixel flat (numpy float32) of a frame of this camera, night and shape."""
    ep = flat_epoch(camera, night)
    if ep is None:
        return None
    f = _image(os.path.join(dest, 'calib', 'flats', f'flat-{ep}.fits'))
    return f[1:1021, 1:1531] if tuple(shape) == (1020, 1530) else f


ST8_GAIN = 2.3           # [e-/ADU] SBIG ST-8 (KAF-1600)
BART_SITE = (49.9091, 14.7820, 530.0)   # Ondrejov: lat, lon (E), height [m] (GPS 2004, BART-historie)
ST8_SATURATION = 60000   # [ADU] raw


def calframe(dest, path, tabs, darkrow, camera):
    """(data float32, header) of the calibrated frame; None when it cannot be made."""
    import numpy as np
    from astropy.io import fits
    from astropy.time import Time
    warnings.simplefilter('ignore')
    with fits.open(os.path.join(dest, path)) as h:
        src = next(u for u in h if u.header.get('NAXIS') == 2).header
    raw = raw_image(dest, path, tabs['undark'], tabs['foreign'])
    if raw is None:
        return None
    night = path.split('/')[1]
    flat = flat_for(dest, camera, night, raw.shape)
    if flat is None:
        return None
    sat = raw >= ST8_SATURATION
    a = (raw - dark_for(dest, darkrow)) / flat
    bad = ~np.isfinite(a)
    if raw.shape[1] == 1536:
        bad[:, 1530:] = True
    a = a.astype(np.float32)
    med = float(np.nanmedian(a[~bad]))
    a[bad] = med
    t = _time(src, path)
    e = exposure(src)
    hd = fits.Header()
    f = str(src.get('FILTER', 'N')).strip() or 'N'
    hd['DATE-OBS'] = t.strftime('%Y-%m-%dT%H:%M:%S')
    hd['CTIME'] = int(Time(t).unix); hd['USEC'] = 0
    hd['JD'] = float(Time(t).jd); hd['MJD-OBS'] = float(Time(t).mjd)
    hd['EXPTIME'] = (e, '[s]'); hd['EXPOSURE'] = (e, '[s]')
    hd['FILTER'] = 'N' if f in ('?', '-') else f
    for k_out, keys in (('ORIRA', ('ORIRA', 'RASC', 'RA', 'OBJRA', 'TEL_RA')), ('ORIDEC', ('ORIDEC', 'DECL', 'DEC', 'OBJDEC', 'TEL_DEC'))):
        for k in keys:
            try:
                hd[k_out] = float(src[k]); break
            except (KeyError, ValueError, TypeError):
                pass
    hd['LATITUDE'], hd['LONGITUD'], hd['ALTITUDE'] = BART_SITE
    if 'ORIRA' in hd and 'ORIDEC' in hd:
        from astropy.coordinates import SkyCoord, EarthLocation, AltAz
        import astropy.units as u
        site = EarthLocation(lat=BART_SITE[0] * u.deg, lon=BART_SITE[1] * u.deg, height=BART_SITE[2] * u.m)
        mid = Time(t) + (e or 0) / 2 * u.s
        alt = SkyCoord(hd['ORIRA'] * u.deg, hd['ORIDEC'] * u.deg).transform_to(AltAz(obstime=mid, location=site)).alt.deg
        if alt > 3:
            hd['AIRMASS'] = (round(float(1 / np.sin(np.radians(alt + 244 / (165 + 47 * alt ** 1.1)))), 4),
                             'of ORIRA/ORIDEC at mid exposure')
    hd['CCD_NAME'] = 'BART-' + camera.replace('-', ''); hd['CCD_TYPE'] = 'ST8'
    hd['CCD_SER'] = {'ST8-A': '819901486', 'ST8-B': '819503145'}.get(camera, '')
    hd['TELESCOP'] = 'BART-WF'; hd['GAIN'] = (ST8_GAIN, 'e-/ADU')
    hd['IMAGETYP'] = 'object'
    hd['SATFRAC'] = (round(float(sat.mean()), 4), 'fraction of the pixels saturated (raw)')
    hd['BARTWF'] = (path, 'bart-omc frame')
    hd['DARK'] = darkrow[4]; hd['FLAT'] = f'calib/flats/flat-{flat_epoch(camera, night)}.fits'
    hd['MASKED'] = (int(bad.sum()), 'pixels set to the median (foreign rows, edge, no dark)')
    for k in ('OBJECT', 'TARGET', 'CAM_TEMP', 'CAMD_CCD', 'TEL_LONG', 'TEL_LAT', 'TEL_ALT'):
        if k in src:
            hd[k] = src[k]
    return a, hd


def cmd_calframe(dest, outdir, paths):
    from astropy.io import fits
    tabs = load_tables(dest)
    df = {l.split('\t', 1)[0]: l.rstrip('\n').split('\t') for l in open(os.path.join(dest, 'calib', 'darkfor.tsv'))
          if not l.startswith('#')}
    os.makedirs(outdir, exist_ok=True)
    for p in paths:
        p = os.path.relpath(os.path.join(dest, p), dest) if not p.startswith('/') else os.path.relpath(p, dest)
        if p not in df:
            print(f'{p}: no dark (not a raw object of camera A or B)', flush=True)
            continue
        r = calframe(dest, p, tabs, df[p], df[p][1])
        if r is None:
            print(f'{p}: cannot be calibrated', flush=True)
            continue
        a, hd = r
        out = os.path.join(outdir, os.path.basename(p).split('.')[0] + '.fits')
        fits.PrimaryHDU(a, hd).writeto(out, overwrite=True)
        print(out, flush=True)


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'scan':
        cmd_scan(sys.argv[2], sys.argv[3:], int(os.environ.get('BARTWF_WORKERS', '2')))
    elif len(sys.argv) >= 5 and sys.argv[1] == 'calframe':
        cmd_calframe(os.path.expanduser(sys.argv[2]), os.path.expanduser(sys.argv[3]), sys.argv[4:])
    elif len(sys.argv) == 3 and sys.argv[1] == 'cloudscan':
        cmd_cloudscan(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'flats':
        cmd_flats(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'darkfor':
        cmd_darkfor(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'masterdarks':
        cmd_masterdarks(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'rows':
        cmd_rows(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'undark':
        cmd_undark(os.path.expanduser(sys.argv[2]))
    elif len(sys.argv) in (5, 6) and sys.argv[1] == 'build':
        cmd_build(sys.argv[2], sys.argv[3], os.path.expanduser(sys.argv[4]), sys.argv[5:] == ['--execute'])
    elif len(sys.argv) >= 3 and sys.argv[1] == 'hot':
        cmd_hot(sys.argv[2], int(os.environ.get('BARTWF_WORKERS', '2')), tuple(sys.argv[3:]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'report':
        cmd_report(sys.argv[2])
    else:
        sys.exit(__doc__)
