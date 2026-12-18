#!/usr/bin/env python3
"""NF4 (mi6205) science frames are a 2x2-binned 1024x1024 window whose position
is in no header keyword (no CCDSEC/LTV), and there are no windowed 2x2 sky flats.
This makes flat-<F>-2x2.fits for each 1x1 master flat: 2x2 mean-binned and cut to
the window, so it matches the frames (and the window-sized 2x2 darks) exactly.

Window found 2026-11-16 by matching the hot pixels of dark-020-120.0-2x2-1024x1024
against the binned 1x1 120 s dark (pixel correlation +1.000 there, -0.03 one
binned px off): 0-based unbinned origin x0=1056, y0=1045, i.e. binned pixel
(j, i) = 1x1 rows y0+2j..y0+2j+1, cols x0+2i..x0+2i+1.

Usage: make-2x2-window-flats.py [YEAR_DIR]   (default: next to this script/2026)
"""
import glob, os, sys
import numpy as np
from astropy.io import fits

X0, Y0, N = 1056, 1045, 1024
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "2026")
for src in sorted(glob.glob(os.path.join(d, "flat-*-1x1.fits"))):
    with fits.open(src) as h:
        f, hdr = h[0].data.astype(np.float64), h[0].header.copy()
    w = f[Y0:Y0 + 2 * N, X0:X0 + 2 * N]
    assert w.shape == (2 * N, 2 * N), (src, w.shape)
    b = w.reshape(N, 2, N, 2).mean(axis=(1, 3))
    b /= np.median(b)
    for k in ("BINNING", "BINX", "BINY", "DATASEC", "CCDSEC", "LTV1", "LTV2"):
        hdr.remove(k, ignore_missing=True)
    hdr["IMAGETYP"] = "mflat"
    hdr["BINNING"], hdr["BINX"], hdr["BINY"] = "2x2", 2, 2
    hdr["WINX0"] = (X0, "unbinned 0-based x origin of the window")
    hdr["WINY0"] = (Y0, "unbinned 0-based y origin of the window")
    hdr["HISTORY"] = f"2x2 mean-binned {N}x{N} window of {os.path.basename(src)}"
    out = src.replace("-1x1.fits", "-2x2.fits")
    if os.path.exists(out):
        # a master of real 2x2 sky flats (full chip, for the grb_losleones.py mosaics, whose
        # frames are full-chip 2x2): kept under its size, asarina-image picks a flat by size
        with fits.open(out) as h:
            oh = h[0].header
            if "WINX0" not in oh and oh.get("NAXIS1", N) != N:
                full = out.replace(".fits", f"-{oh['NAXIS1']}x{oh['NAXIS2']}.fits")
                os.replace(out, full)
                print(f"{os.path.basename(out)} (full chip, {oh['NAXIS1']}x{oh['NAXIS2']}) -> {os.path.basename(full)}")
    fits.PrimaryHDU(b.astype(np.float32), hdr).writeto(out, overwrite=True)
    print(f"{os.path.basename(out)}: median 1, p1/p99 {np.percentile(b, 1):.4f}/{np.percentile(b, 99):.4f}")
