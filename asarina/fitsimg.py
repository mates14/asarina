#!/usr/bin/env python3
"""The image of a FITS file, wherever it is: the primary HDU, or the first extension of a
tile-compressed file (fpack: an empty primary and the image in a CompImageHDU) - by content,
not by name: FRAM-ORM's 2021 archive is Rice-compressed under plain .fits names.

    python3 -m asarina.fitsimg FILE...     prints the image HDU index of each (cfitsio FILE[i])
"""
import sys

from astropy.io import fits


def image_index(hdul):
    """Index of the first HDU with an image (NAXIS > 0); 0 when there is none."""
    for i, h in enumerate(hdul):
        if h.header.get('NAXIS', 0) and (i == 0 or h.is_image):
            return i
    return 0


def image_hdu(hdul):
    return hdul[image_index(hdul)]


def getheader(path):
    with fits.open(path) as h:
        return image_hdu(h).header.copy()


def is_compressed(path):
    """True when the image is not in the primary HDU (a tile-compressed file)."""
    with fits.open(path) as h:
        return image_index(h) != 0


def plain_copy(path, out):
    """Write the image of path as a plain single-HDU FITS (header and data as stored)."""
    # physical values (uint16 is written back as int16 + BZERO 32768): an HDU built from the
    # raw integers would lose its BZERO
    with fits.open(path) as h:
        src = image_hdu(h)
        hdu = fits.PrimaryHDU(data=src.data, header=src.header.copy())
        for k in ('ZIMAGE', 'ZCMPTYPE', 'ZBITPIX', 'ZNAXIS', 'ZNAXIS1', 'ZNAXIS2', 'ZTILE1',
                  'ZTILE2', 'ZQUANTIZ', 'ZDITHER0', 'ZNAME1', 'ZVAL1', 'ZNAME2', 'ZVAL2',
                  'XTENSION', 'PCOUNT', 'GCOUNT', 'EXTNAME'):
            hdu.header.remove(k, ignore_missing=True)
        for k in ('BZERO', 'BSCALE'):
            hdu.header.remove(k, ignore_missing=True)
        hdu.writeto(out, overwrite=True)
    return out


def main(argv=None):
    for p in (sys.argv[1:] if argv is None else argv):
        try:
            with fits.open(p) as h:
                print(image_index(h))
        except Exception:
            print(0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
