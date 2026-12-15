#!/usr/bin/env python3
"""Bias level from the overscan: a frame's level brought to the chip's long-term reference.

The bias of the MI (G4-16000) cameras wanders, seasonally and at random: SBT C1 (mi6166)
reads ~575 ADU in December and ~510 in summer, std 20 ADU over a year, and the level of a
dark moves with it.  The overscan columns move along (2026 darks: C1 active minus overscan
38 +- 3.0 ADU, correlation 0.990; C2 1.5 ADU, 0.995), so

    corrected = raw - overscan + REF

holds every frame at one level.  REF is the overscan's long-term median, not 0: the values
stay where the readout put them, and a pixel at saturation (>= SATURATION) is left as read
so that saturated stays saturated.

Only full frames of the chips in OVERSCAN are touched (a window or another binning has no
overscan to measure); OVSCOR in the header marks a corrected frame, so a second call does
nothing.  Darks, flats and science frames have to go through it alike: the masters built
from corrected darks are at REF, and so is a corrected frame.

    python3 -m asarina.calib.overscan FILE...     corrects the files in place (staged copies)
"""
import sys

import numpy as np

SATURATION = 65000   # [ADU] raw value at and above which a pixel is left as read

# chip: (full-frame shape (ny, nx), overscan region, REF [ADU]); REF the overscan median
# of the darks 2022-2026 (C1 per year 517-528, 2026 495; C2 535-547)
# G4-16000 (KAF-16803) 4144x4127: columns 0-4 are the overscan (col 5 a spike, 9-28 the
# masked reference columns at ~650 ADU, the right edge still settling): rows 50.. -50
OVERSCAN = {
    'mi6166': ((4127, 4144), np.s_[50:-50, 0:5], 520.0),   # SBT C1
    'mi6167': ((4127, 4144), np.s_[50:-50, 0:5], 540.0),   # SBT C2
}


def _chip(header):
    from pyrt.utils.chip_id import get_camera_id
    try:
        return get_camera_id(header)
    except Exception:
        return None


def spec(header, shape, chip=None):
    """(chip, region, REF) when a frame of this header (or chip) and shape is to be corrected,
    else None."""
    if header is not None and header.get('OVSCOR'):
        return None
    c = chip or (_chip(header) if header is not None else None)
    s = OVERSCAN.get(c)
    if s is None or tuple(shape) != s[0]:
        return None
    return c, s[1], s[2]


def level(data, region):
    """The overscan level: median of the region."""
    return float(np.median(np.asarray(data[region], np.float32)))


def offset(data, header=None, chip=None):
    """REF - overscan of a frame to be corrected (to add to its values), else 0.0."""
    s = spec(header, data.shape, chip)
    return 0.0 if s is None else s[2] - level(data, s[1])


def correct(data, header=None, chip=None):
    """The frame brought to its chip's REF (float32; pixels >= SATURATION as read), and the
    offset added (None when the frame is not one to correct).  The header, if given, gets
    OVSLEV, OVSREF and OVSCOR.  A frame already at REF has its overscan at REF: correcting
    it again adds 0 (a master dark of corrected darks, a dark model built from them)."""
    s = spec(header, data.shape, chip)
    if s is None:
        return data, None
    _, region, ref = s
    lev = level(data, region)
    d = np.asarray(data, np.float32)
    out = np.where(d >= SATURATION, d, d + np.float32(ref - lev))
    if header is not None:
        header['OVSLEV'] = (round(lev, 2), '[ADU] overscan level as read')
        header['OVSREF'] = (ref, '[ADU] level the frame was brought to')
        header['OVSCOR'] = (True, 'bias level corrected from the overscan')
    return out, ref - lev


def correct_file(path):
    """Correct a FITS file in place (its image HDU); the offset, or None if left as is."""
    from astropy.io import fits
    from asarina.fitsimg import image_index
    with fits.open(path, mode='update') as h:
        i = image_index(h)
        if h[i].header.get('NAXIS', 0) == 0 or spec(h[i].header, h[i].data.shape) is None:
            return None         # no image, or not a frame of a chip with an overscan
        d, off = correct(h[i].data, h[i].header)
        if off is not None:
            for k in ('BZERO', 'BSCALE'):
                h[i].header.remove(k, ignore_missing=True)
            h[i].data = d
    return off


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 1
    n = 0
    for p in argv:
        off = correct_file(p)
        if off is not None:
            n += 1
    print(f"overscan: {n} of {len(argv)} frames brought to the reference level")
    return 0


if __name__ == '__main__':
    sys.exit(main())
