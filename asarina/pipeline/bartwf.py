#!/usr/bin/env python3
"""
The old BART wide field (SBIG ST-8, ~17"/px; the INTEGRAL OMC simulator, for a while two identical
cameras with V and I): gather every frame of it - objects, darks, flats, failed ones - from the
old scattered trees into one archive ordered by date (~/bart-omc, an RTS2-style tree).

  bartwf.py scan DB ROOT...      header (and data fingerprint) of every FITS of ST-8 shape under ROOTs
  bartwf.py hot DB               hot pixels of each distinct frame that has none yet
  bartwf.py report DB            what was found: by year, shape, type, filter, duplicates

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


def cmd_hot(dbpath, workers=2):
    """The hot-pixel signature of one file of each distinct frame (md5) that has none yet."""
    db = sqlite3.connect(dbpath, timeout=3600)   # a reader may hold it (NFS)
    todo = [r[0] for r in db.execute(
        "SELECT min(path) FROM files GROUP BY md5 HAVING max(hot IS NOT NULL) = 0")]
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


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'scan':
        cmd_scan(sys.argv[2], sys.argv[3:], int(os.environ.get('BARTWF_WORKERS', '2')))
    elif len(sys.argv) == 3 and sys.argv[1] == 'hot':
        cmd_hot(sys.argv[2], int(os.environ.get('BARTWF_WORKERS', '2')))
    elif len(sys.argv) == 3 and sys.argv[1] == 'report':
        cmd_report(sys.argv[2])
    else:
        sys.exit(__doc__)
