#!/usr/bin/env python3
"""
RTS2 image processor — real-time astrometric and photometric calibration.

Invoked by the RTS2 imgproc daemon with the raw image path as the sole argument.
Outputs a single corrwerr line to stdout for RTS2; everything else goes to stderr.

Sequence:
  0. (SBT) patch missing LTV1/2 windowing keywords
  1. dark/flat correct raw image
  2. generate web preview from calibrated image
  3. phcat + dophot solve pass on calibrated image
  4. copy WCS from calibrated back into raw image (then release raw)
  5. print corrwerr to stdout  ← RTS2 archives the raw image after this
  5.5. re-generate web preview with sky annotations (WCS now available)
  6. dophot photometry pass
  7. save ECSV/PNG results
  8. upload ECSV to database server
  8.9 kinetic series: queue for asarina-kinseries (real-time only, kinseries_dir)
  9. notify transient daemon (real-time only)
  10. locate archived raw by night/camera/filename, update its header
"""

import os
import glob
import logging
import math
from typing import Optional
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.filterwarnings('ignore', category=FITSFixedWarning)

from asarina.pipeline.ingest import PhotometryPipeline
from asarina.pipeline.pipeline_utils import TransientSearcher, DatabaseUploader, db_gate
from asarina.pipeline.image import CAMERA_CROPS
from asarina.pipeline.patch_window import compute_keywords, KNOWN_WINDOW_SIZES
from pyrt.utils.chip_id import get_camera_id

# Exit codes by PhotometryPipeline.failure, so that a batch driver
# (asarina-reprocess) can tell a frame that may be saved - a dark or flat
# supplied, a catalog back - from one that cannot.  1 is anything else: a
# crash, or a failure without a recorded reason.
EXIT_CODES = {
    'nodark':     20,
    'noflat':     21,
    'unreadable': 22,
    'notobject':  23,
    'saturated':  24,
    'nostars':    30,
    'nosolve':    31,
    'catalog':    32,
    'dophot':     33,
    'astqual':    34,
    'idnum':      35,
    'toolerror':  40,
}


def _fail(pipeline) -> None:
    """Exit with the code of the pipeline's recorded failure"""
    if pipeline.failure:
        logger.error(f"FAILED: {pipeline.failure}")
    pipeline.write_failure_summary()
    sys.exit(EXIT_CODES.get(pipeline.failure, 1))


# Logging is configured in main() after -v is parsed.
# stdout is reserved for RTS2 (corrwerr).
logger = logging.getLogger(__name__)

# WCS keywords to propagate from calibrated image to raw image.
# CRPIX1/2 are handled separately (crop offset reversal).
# CDELT*/CROTA2 (old-style) and RADESYS/EQUINOX are intentionally excluded:
# the CD matrix is sufficient, and the others are either already correct in
# the raw header or could conflict with the CD matrix.
_WCS_KEYWORDS = [
    'CTYPE1', 'CTYPE2',
    'CRVAL1', 'CRVAL2',
    'CD1_1',  'CD1_2',
    'CD2_1',  'CD2_2',
]
# SIP distortion keywords (A_*, B_*, AP_*, BP_*, A_ORDER, B_ORDER, …)
_SIP_PREFIXES = ('A_', 'B_', 'AP_', 'BP_')


def _angular_separation_deg(ra1: float, dec1: float,
                             ra2: float, dec2: float) -> float:
    """Angular separation in degrees (all inputs in degrees). Haversine formula."""
    r1, d1, r2, d2 = (math.radians(x) for x in (ra1, dec1, ra2, dec2))
    a = (math.sin((d2 - d1) / 2) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2)
    return math.degrees(2 * math.asin(math.sqrt(a)))


def _night_id(unix_time: float):
    """Return (year_str, night_str) for the RTS2 %Y/%N path components.

    Night is the date of the last solar meridian passage before the
    observation: date(UT - 12 h), formatted YYYYMMDD.
    """
    dt = datetime.fromtimestamp(unix_time - 43200, tz=timezone.utc)
    return dt.strftime('%Y'), dt.strftime('%Y%m%d')


def _copy_wcs_to_raw(calibrated_path: Path, raw_path: Path, chip_id: str,
                     ecsv_path: Optional[Path] = None) -> bool:
    """Copy WCS from calibrated image back into the raw image.

    The calibrated image may have been cropped; CRPIX values are adjusted
    back to raw-image coordinates using the known crop offset.

    ecsv_path, if given, is read for the ASTQUAL/IDNUM quality checks.
    These keywords live in the ECSV metadata, not the FITS header.
    """
    crop = CAMERA_CROPS.get(chip_id)
    col_offset = crop[1].start if crop is not None else 0
    row_offset = crop[0].start if crop is not None else 0

    try:
        with fits.open(str(calibrated_path)) as cal:
            cal_hdr = cal[0].header

        # Validate before touching anything: require a complete, sane solution.
        for required in ('CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2',
                         'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'CTYPE1', 'CTYPE2'):
            if required not in cal_hdr:
                logger.warning(f"WCS copy skipped: {required} missing from solution")
                return False
        ra = float(cal_hdr['CRVAL1'])
        dec = float(cal_hdr['CRVAL2'])
        if not (0 <= ra < 360 and -90 <= dec <= 90):
            logger.warning(f"WCS copy skipped: CRVAL out of range (ra={ra}, dec={dec})")
            return False

        # Quality check from ECSV metadata (authoritative source).
        # ASTQUAL and IDNUM (matched-star count) live there, not in the FITS header.
        if ecsv_path is not None and ecsv_path.exists():
            from astropy.table import Table
            meta = Table.read(str(ecsv_path), format='ascii.ecsv').meta
            astqual = meta.get('ASTQUAL')
            idnum   = meta.get('IDNUM')
            if astqual != 'OK':
                logger.warning(f"WCS copy skipped: ASTQUAL={astqual}")
                return False
            if idnum is None or int(idnum) <= 20:
                logger.warning(f"WCS copy skipped: IDNUM={idnum} <= 20")
                return False
            logger.debug(f"WCS quality ok: ASTQUAL={astqual} IDNUM={idnum}")

        with fits.open(str(raw_path), mode='update') as raw:
            hdr = raw[0].header

            for kw in _WCS_KEYWORDS:
                if kw in cal_hdr:
                    hdr[kw] = cal_hdr[kw]

            # CRPIX: reverse the crop offset back to raw-image coordinates
            hdr['CRPIX1'] = cal_hdr['CRPIX1'] + col_offset
            hdr['CRPIX2'] = cal_hdr['CRPIX2'] + row_offset

            # SIP distortion coefficients (order-independent copy)
            for key in cal_hdr:
                if any(key.startswith(p) for p in _SIP_PREFIXES):
                    hdr[key] = cal_hdr[key]

            raw.flush()

        logger.info(f"WCS written to raw image {raw_path.name}")
        return True

    except Exception as e:
        logger.error(f"Failed to copy WCS to raw image: {e}")
        return False


def _report_fwhm(cat_path: Path, ccd_name: str) -> None:
    """Read FWHM from the phcat catalog and report it via RTS2 scriptcomm.

    cat_path is the ECSV catalog produced by pyrt-phcat ({base}.cat).
    The FWHM value is stored in the table metadata under key 'FWHM'.
    """
    try:
        from astropy.table import Table
        import rts2
        meta = Table.read(str(cat_path), format='ascii.ecsv').meta
        fwhm = meta.get('FWHM')
        if fwhm is None:
            logger.warning("FWHM not found in phcat catalog metadata")
            return
        fwhm = float(fwhm)
        rts2.Rts2Comm().doubleValue(f'fwhm_{ccd_name}', 'calculated FWHM', fwhm)
        logger.info(f"FWHM reported: fwhm_{ccd_name}={fwhm:.2f} px")
    except Exception as e:
        logger.error(f"Failed to report FWHM: {e}")


def _is_newest(ccd_name: str, ctime: Optional[float]) -> bool:
    """True if this is the newest frame seen so far for this camera.

    RTS2's imgproc dispatches its queue LIFO across num_proc slots, so
    whenever the pipeline falls behind - a fast-cadence target, or the
    daytime `imageglob` catch-up over the backlog left in queue/ - frames
    keep arriving long after newer ones have already been processed.  Those
    must not overwrite state that stands for the telescope's current
    condition: the web preview and the live FWHM value.  Measurements are
    a different matter and keep being reported for every frame - see
    _corrwerr().

    The high-water mark lives in /dev/shm beside the preview's own lock and
    temp file.  It is therefore lost on reboot, and the first frame after
    one is treated as current - which is right during a night and costs at
    most a single overwritten preview if a reboot lands mid-backlog.

    Returns True (and advances the mark) when ctime is at or past it, so a
    frame with no CTIME at all is treated as current rather than silently
    demoted.
    """
    if ctime is None:
        return True
    mark = Path(f"/dev/shm/{ccd_name}.ctime")
    try:
        if ctime < float(mark.read_text().strip()):
            return False
    except (OSError, ValueError):
        pass
    try:
        mark.write_text(f"{ctime:.6f}\n")
    except OSError as e:
        logger.warning(f"cannot update {mark}: {e}")
    return True


def _corrwerr(calibrated_path: Path, raw_header: fits.Header,
              chip_id: str) -> None:
    """Compute and print the corrwerr line for RTS2.

    Format: corrwerr 1 ra dec ra_offset dec_offset angular_separation
    All values in degrees.  Printed to stdout and flushed immediately.

    This runs for every frame the caller asked to process in real time,
    stale ones included: the offsets are measurements that go on to the
    image database and the pointing statistics, so they must be reported
    as measured.  Whether an offset is still fresh enough to move the
    mount is RTS2's call, not ours - the correction is handed to the
    executor tagged with MOVE_NUM/CORR_IMG/CORR_OBS
    (connimgprocess.cpp:243) exactly so it can drop one that no longer
    matches the current pointing.
    """
    target_ra  = raw_header.get('OBJRA',  raw_header.get('RASC'))
    target_dec = raw_header.get('OBJDEC', raw_header.get('DECL'))
    if target_ra is None or target_dec is None:
        logger.warning("No target RA/Dec in header, skipping corrwerr")
        return

    naxis1 = raw_header.get('NAXIS1', 0)
    naxis2 = raw_header.get('NAXIS2', 0)
    slit_x = raw_header.get('slitposx', -1)
    slit_x = slit_x if slit_x >= 0 else naxis1 / 2
    slit_y = naxis2 / 2

    # Adjust slit position to calibrated (cropped) image coordinates
    crop = CAMERA_CROPS.get(chip_id)
    if crop is not None:
        slit_x -= crop[1].start
        slit_y -= crop[0].start

    try:
        with fits.open(str(calibrated_path)) as cal:
            wcs = WCS(cal[0].header)
        ra, dec = (float(v) for v in wcs.all_pix2world(slit_x, slit_y, 0))
    except Exception as e:
        logger.error(f"WCS evaluation failed: {e}")
        return

    sep = _angular_separation_deg(target_ra, target_dec, ra, dec)
    print(f"corrwerr 1 {ra:.10f} {dec:.10f} "
          f"{target_ra - ra:.10f} {target_dec - dec:.10f} {sep:.10f}",
          flush=True)
    logger.info(f"corrwerr: ra={ra:.6f} dec={dec:.6f} sep={sep*3600:.1f}\"")


def _make_web_image(calibrated_path: Path, ccd_name: str,
                    web_dir: str = "/var/www/info",
                    annotate: bool = False,
                    catalog_dir: Optional[str] = None) -> None:
    """Generate web preview images from the calibrated FITS file.

    Replaces c0toweb.sh.  Uses the calibrated (dark/flat corrected) image
    for better quality.  Skips silently if another process holds the lock
    or if the cadence limit (3 s) has not elapsed.

    ccd_name is the RTS2 camera name (e.g. 'C0'), taken from CCD_NAME header.

    annotate/catalog_dir enable pyrt-f2cj's sky annotation (NGC/IC, bright
    stars, GCVS variables) — only useful once the calibrated image has a WCS
    (i.e. after pipeline.solve()), so the first, pre-solve call should leave
    these at their defaults.
    """
    lock_path = Path(f"/dev/shm/{ccd_name}.lock")
    temp_fits  = Path(f"/dev/shm/{ccd_name}.fits")
    web        = Path(web_dir)

    now = time.time()

    if lock_path.exists() and (now - lock_path.stat().st_mtime) < 60:
        logger.debug("web image: skipping, lock held by another process")
        return

    # Rate limit on the work, not on the frame.  temp_fits' mtime is the time
    # of the last preview run - see the copyfile below, which deliberately
    # does not carry the calibrated file's own mtime across.  The annotated
    # re-run is exempt: it is the second, final render of a frame already
    # admitted, and rate-limiting it only leaves the un-annotated version on
    # disk.  How old the *frame* is, is a different question, and _is_newest()
    # already answers it from the header.
    if not annotate and temp_fits.exists() and (now - temp_fits.stat().st_mtime) < 3:
        logger.debug("web image: skipping, cadence limit")
        return

    lock_path.touch()
    try:
        # copyfile, not copy2: copy2 preserves the source mtime, which turned
        # the cadence check above into "how long ago was this frame
        # calibrated" - so a solve finishing inside 3 s silently skipped the
        # annotated re-render and left the plain preview on the web.
        shutil.copyfile(str(calibrated_path), str(temp_fits))

        # Read dimensions from the calibrated image
        with fits.open(str(temp_fits)) as hdul:
            hdr = hdul[0].header
            naxis1 = hdr.get('NAXIS1', 1000)
            naxis2 = hdr.get('NAXIS2', 1000)

        full_jpg   = web / f"{ccd_name}_full.jpg"
        small_jpg  = web / f"{ccd_name}_small.jpg"
        center_jpg = web / f"{ccd_name}_center.jpg"
        info_txt   = web / f"{ccd_name}_info.txt"

        # FITS → JPEG  (%H:%M in the label is expanded by f2cj from DATE-OBS)
        # Long option names on purpose: -i is pyrt-f2cj's --inverted, not an
        # input flag, and the input file is positional.  The inversion is
        # wanted here - dark stars on a light sky - but it was being asked
        # for by accident, and the next person to read this would have
        # "fixed" it.
        cmd = ["pyrt-f2cj", "--label", f"D50 {ccd_name} - %H:%M",
               "--output", str(full_jpg), "--inverted", str(temp_fits)]
        if annotate:
            if catalog_dir:
                cmd += ["--annotate", "--catalog-dir", catalog_dir]
            else:
                logger.debug("web image: annotate requested but no ancat_dir configured, skipping annotation")
        ret = subprocess.run(cmd, capture_output=True)
        if ret.returncode != 0:
            logger.warning("f2cj failed, web image not updated")
            return

        # Info text (read keywords fresh from the calibrated header)
        with fits.open(str(temp_fits)) as hdul:
            h = hdul[0].header
            info_txt.write_text(
                f"{ccd_name}: {h.get('DATE-OBS', '')}, "
                f"ID {h.get('TARGET', '')}, {h.get('OBJECT', '')}, "
                f"{h.get('EXPOSURE', h.get('EXPTIME', ''))}s, "
                f"{h.get('FILTER', '')}\n"
                f"{calibrated_path}\n"
            )

        # Thumbnail (height 300, preserve aspect)
        subprocess.run(
            ["convert", "-resize", "x300", str(full_jpg), str(small_jpg)],
            capture_output=True,
        )

        # 300×300 centre crop
        cx = max(naxis1 // 2 - 150, 0)
        cy = max(naxis2 // 2 - 150, 0)
        subprocess.run(
            ["convert", "-crop", f"300x300+{cx}+{cy}",
             str(full_jpg), str(center_jpg)],
            capture_output=True,
        )

        logger.info(f"web images updated in {web_dir}")

    except Exception as e:
        logger.error(f"web image generation failed: {e}")
    finally:
        lock_path.unlink(missing_ok=True)


def _update_archive(raw_path: Path, calibrated_path: Path,
                    ctime: float, chip_id: str, ccd_name: str,
                    ecsv_path: Optional[Path] = None,
                    archive_root: str = "/images") -> None:
    """Find the archived raw image and update its header with the final WCS.

    ccd_name is the RTS2 camera name used in the archive path (e.g. 'C0').
    chip_id is the physical camera identifier used for CAMERA_CROPS.
    """
    year, night = _night_id(ctime)
    basename = raw_path.name
    pattern = f"{archive_root}/{year}/{night}/{ccd_name}/*/{basename}"
    candidates = glob.glob(pattern)

    if not candidates:
        logger.warning(f"Archived image not found: {pattern}")
        return

    archive_path = Path(candidates[0])
    if len(candidates) > 1:
        logger.warning(f"Multiple archive candidates, using {archive_path}")

    if _copy_wcs_to_raw(calibrated_path, archive_path, chip_id, ecsv_path):
        logger.info(f"Archive header updated: {archive_path}")


def _drop_privileges(username: str) -> None:
    """Drop from root to username for user-space operations.

    One-way — call only after all root-requiring work is done.
    No-op if already running as that user or as non-root.
    """
    import pwd
    if os.getuid() != 0:
        return
    pw = pwd.getpwnam(username)
    os.setgid(pw.pw_gid)
    os.setuid(pw.pw_uid)
    os.environ['HOME'] = pw.pw_dir
    logger.debug(f"Dropped privileges to {username} (uid={pw.pw_uid})")


def main():
    import argparse
    from asarina.config import pre_parse, load_config, as_argparse_defaults, filter_terms, SYSTEM_CONFIG_FILE, USER_CONFIG_FILE

    config_file, camera, remaining = pre_parse()
    if config_file:
        # the kinseries runner and its steps (kinstep, framestep) start from here: the same
        # config for their filter terms, not the default cascade (FRAM-ORM C0 got D50's [C0])
        os.environ['ASARINA_CONFIG'] = os.path.abspath(os.path.expanduser(config_file))
    cfg = load_config(config_file, camera)
    defaults = as_argparse_defaults(cfg)

    parser = argparse.ArgumentParser(description="RTS2 imgproc pipeline")
    parser.add_argument('fits_file', help='Raw FITS image')
    parser.add_argument('-f', '--force', action='store_true',
                        help='Reprocess even if ECSV already exists')
    parser.add_argument('--ssh-key', default=None,
                        help='Path to SSH private key for database upload (if omitted, upload is skipped)')
    parser.add_argument('--sbt-window-patch', action='store_true',
                        help='Patch missing LTV1/2 windowing keywords before calibration (SBT windowed frames)')
    parser.add_argument('--sip', type=int, default=1, metavar='N',
                        help='SIP polynomial order for pyrt-dophot (default: 1, SBT uses 2)')
    parser.add_argument('--passes', type=int, default=2, metavar='N',
                        help='Number of pyrt-dophot passes (default: 2, SBT uses 3)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Show subprocess output and debug logging')
    parser.add_argument('-r', '--realtime', action='store_true',
                        help='RTS2 real-time mode: web preview, FWHM and corrwerr to stdout')

    output = parser.add_argument_group('output')
    output.add_argument('--phdb-root', default='/home/mates/phdb',
                        help='Root directory for ECSV output (default: /home/mates/phdb)')
    output.add_argument('--phdb-date-fmt', default='%y%m', metavar='FMT',
                        help='strftime format for ECSV subdirectory (default: %%y%%m)')
    output.add_argument('--phdb-by-night', action='store_true',
                        help='Date the ECSV subdirectory by the night (UT - 12 h) '
                             'instead of the local calendar date')
    output.add_argument('--no-raw-update', action='store_true',
                        help='Do not write the WCS into the raw image (read-only archive)')
    output.add_argument('--skymap-dir', metavar='DIR',
                        help='Add good g/r/i frames to the sky map tiles in DIR (asarina-skymap)')
    output.add_argument('--skymap-profile', default='sbt',
                        help='Sky map tiling, bands and frame gates: sbt or makak (default: %(default)s)')
    output.add_argument('--png-root', default='/home/mates/png')
    output.add_argument('--kinseries-dir', metavar='DIR',
                        help='real time: queue kinetic series here for asarina-kinseries')
    output.add_argument('--kinseries-queue', action='store_true',
                        help='queue for asarina-kinseries without --realtime (a user-mode watcher '
                             'beside RTS2, e.g. FRAM: no corrwerr, preview or transient daemon)')
    output.add_argument('--kinseries-frames', action='store_true',
                        help='also queue short frames of trigger targets (SBT C1+C2)')
    output.add_argument('--kinseries-max-exptime', type=float, default=15.0, metavar='S',
                        help='longest frame queued with --kinseries-frames (default: %(default)s)')
    output.add_argument('--daily-summary', metavar='DIR', dest='daily_summary_dir',
                        help='Directory for nightly summary .dat files')
    output.add_argument('--stat-dir', metavar='DIR', dest='stat_dir',
                        help='Directory for per-night photometric stat ECSVs '
                             '(default: RTS2_STAT_DIR env var, or disabled if unset)')
    output.add_argument('--ancat-dir', metavar='DIR', dest='ancat_dir',
                        help='Local sky-catalog directory (ngc2000.fits, brightstars.fits, '
                             'gcvs.fits — see pyrt-fetch-gcvs) for annotating the web preview '
                             'once WCS is available; unset disables annotation')

    calib = parser.add_argument_group('calibration')
    calib.add_argument('--precalibrated', action='store_true',
                       help='The frame is calibrated already (e.g. bartwf calframe): no dark or flat')
    calib.add_argument('--smart-dark', metavar='CALIB.npy',
                       help='Per-pixel dark model (.npy); bypasses master dark+flat')

    solve = parser.add_argument_group('astrometric solve')
    solve.add_argument('--phcat-fwhm', type=float, metavar='PX',
                       help='Detection FWHM for pyrt-phcat instead of its estimate from the frame')
    solve.add_argument('--phcat-back-size', type=int, metavar='PX',
                       help='pyrt-phcat background mesh (pyrt default 256)')
    solve.add_argument('--phcat-aperture', type=float, metavar='PX',
                       help='Fixed aperture radius for pyrt-phcat instead of one from the FWHM')
    solve.add_argument('--phcat-noiraf', action='store_true',
                       help='pyrt-phcat photometry by SExtractor instead of IRAF '
                            '(a fixed aperture with --phcat-aperture)')
    solve.add_argument('--pixel-scale', type=float, metavar='ARCSEC',
                       help='Pixel scale hint for pyrt-field-solve (arcsec/px)')
    solve.add_argument('--solve-hints-only', action='store_true',
                       help='pyrt-field-solve --hints-only: no blind solve when the header position '
                            'fails (an empty frame then fails in seconds, not minutes; config '
                            'solve_hints_only, the trigger real-time sites)')
    solve.add_argument('--solve-time', type=int, metavar='SEC',
                       help='pyrt-field-solve --time: solve-field CPU limit per attempt (pyrt default '
                            '15; FRAM-ORM real time 5: a good frame solves in 4 s, an empty one fails '
                            'in 20 s instead of 80)')
    solve.add_argument('--wcs-guess', metavar='DIR', dest='wcs_guess_dir',
                       help='Fixed camera: start from the last good solution kept in DIR, '
                            'turned by the sidereal angle, instead of pyrt-field-solve '
                            '(which remains the fallback)')
    solve.add_argument('--wcs-guess-keep', action='store_true',
                       help='When the refit from the WCS guess is not verified (clouds: stars '
                            'do not cover the chip), photometry on the guess as it is')

    phot = parser.add_argument_group('photometry')
    phot.add_argument('--dophot-model', metavar='FILE')
    phot.add_argument('--min-idnum', type=int, default=20, metavar='N',
                      help='Reject frames with at most N matched stars (default 20)')
    phot.add_argument('--phqual-rs-max', type=float, metavar='X',
                      help='Flag the photometry PHQUAL=BADFIT (still written) when the '
                           'fitted RS term exceeds X in absolute value')
    phot.add_argument('--dophot-catalog', metavar='NAME')
    phot.add_argument('--dophot-maglim', type=float, metavar='N')
    phot.add_argument('--dophot-enlarge', type=float, metavar='N')
    phot.add_argument('--dophot-terms', metavar='TERMS')
    phot.add_argument('--dophot-terms-realtime', metavar='TERMS',
                      help='Fit prescription to use in --realtime mode, normally '
                           'an "&" form (e.g. "&.p3,.l"). Falls back to '
                           '--dophot-terms when unset.')
    phot.add_argument('--dophot-idlimit', type=int, metavar='N')
    phot.add_argument('--dophot-max-stars', type=int, default=1000, metavar='N',
                      help='Max stars for dophot (0 = no limit; default 1000)')
    phot.add_argument('--dophot-workers', type=int, metavar='N',
                      help='Processes for the pyrt-dophot stepwise term search '
                           '(default: in-process, as pyrt does; N > 1 for a pool '
                           'of N processes).')
    phot.add_argument('--refit-zpn', action='store_true',
                      help='Refit ZPN radial terms (pyrt-dophot -z) from the '
                           'second pass on. Off by default, and never applied '
                           'to the first pass: on a subsampled star list the '
                           'refit is under-constrained and runs away.')
    phot.add_argument('--zpn-from-camera', action='store_true',
                      help='First pass uses the camera ZPN model hardcoded in '
                           'pyrt (pyrt-dophot --zpn-from-camera) instead of the '
                           'field-solve TAN; cameras without a model ignore it.')
    phot.add_argument('--makak', action='store_true',
                      help='Enable Makak-specific features: dark-frame detection, '
                           '55\"/px scale hint, -k in pyrt-dophot, mi0315 crop')

    cfg_grp = parser.add_argument_group('configuration')
    cfg_grp.add_argument('--config', metavar='FILE',
                         help=f'Config file (overrides cascade: {SYSTEM_CONFIG_FILE}, {USER_CONFIG_FILE})')
    cfg_grp.add_argument('--camera', metavar='NAME',
                         help='Camera section in config to apply '
                              '(default: auto-detected from CCD_NAME header)')

    parser.set_defaults(**defaults)
    args = parser.parse_args(remaining)

    # Tag every line with the frame (e.g. 20260210173514-861): parallel batch
    # runs append to one log file, and untagged lines cannot be told apart.
    frame_tag = Path(args.fits_file).name.split('-RA')[0].split('.fits')[0]
    logging.basicConfig(
        stream=sys.stderr,
        format=f'%(asctime)s [{frame_tag}] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))

    raw_path = Path(args.fits_file)
    if not raw_path.exists():
        logger.error(f"File not found: {raw_path}")
        sys.exit(1)

    t_start = time.time()
    logger.info(f"took 0.0s (start): {raw_path.name}")

    # Read what we need from the raw header before anyone touches it
    from asarina.fitsimg import image_hdu, image_index, plain_copy
    with fits.open(str(raw_path)) as hdul:
        raw_header = image_hdu(hdul).header.copy()     # a tile-compressed frame: extension 1
        compressed = image_index(hdul) != 0
        ctime    = raw_header.get('CTIME')
        chip_id  = get_camera_id(raw_header)           # physical: andor46, mi6166, …
        ccd_name = raw_header.get('CCD_NAME', chip_id) # RTS2 name: C0, C1, …

    # Real-time work wants an "&" prescription.  The cost in pyrt-dophot is
    # not the number of terms but the search for them: unmarked terms go
    # through a stepwise regression to select within the group, and that is
    # what made real-time slow.  "&" marks a group direct - take all of it,
    # no search - for a larger but fixed model and a slightly worse fit,
    # measured as a minimal difference.  The prefix binds per comma-separated
    # group (pyrt stepwise_regression.py:185-215), so "&.p3,.l" skips the
    # search over the polynomial while leaving the RO/RC/RS nonlinearity
    # group to select as it normally would.  Offline reprocessing can then
    # re-derive the frame with the fully stepwise form.
    terms = args.dophot_terms
    if args.realtime and args.dophot_terms_realtime:
        terms = args.dophot_terms_realtime
        logger.debug(f"realtime fit prescription: {terms!r} "
                     f"(offline would use {args.dophot_terms!r})")

    # The live-state outputs are gated on this rather than on args.realtime:
    # a frame that is not the newest one this camera has produced must not
    # repaint the web preview or publish its FWHM as the current seeing.
    # See _is_newest().
    realtime_now = args.realtime and _is_newest(ccd_name, ctime)
    if args.realtime and not realtime_now:
        logger.warning(f"{raw_path.name} is older than the newest frame already "
                       f"processed for {ccd_name} - skipping web preview and "
                       f"FWHM report, still reporting astrometry")

    pipeline = PhotometryPipeline(
        phdb_root=args.phdb_root,
        png_root=args.png_root,
        phdb_date_fmt=args.phdb_date_fmt,
        phdb_by_night=args.phdb_by_night,
        daily_summary_dir=args.daily_summary_dir,
        stat_dir=args.stat_dir,
        smart_dark_calib=args.smart_dark,
        precalibrated=args.precalibrated,
        pixel_scale=args.pixel_scale,
        solve_hints_only=args.solve_hints_only,
        solve_time=args.solve_time,
        phcat_fwhm=args.phcat_fwhm,
        phcat_back_size=args.phcat_back_size,
        phcat_aperture=args.phcat_aperture,
        phcat_noiraf=args.phcat_noiraf,
        dophot_model=args.dophot_model,
        dophot_catalog=args.dophot_catalog,
        dophot_maglim=args.dophot_maglim,
        dophot_enlarge=args.dophot_enlarge,
        dophot_terms=terms,
        dophot_idlimit=args.dophot_idlimit,
        dophot_max_stars=args.dophot_max_stars,
        dophot_workers=args.dophot_workers,
        dophot_refit_zpn=args.refit_zpn,
        dophot_zpn_from_camera=args.zpn_from_camera,
        dophot_filter_terms=filter_terms(cfg),
        wcs_guess_dir=args.wcs_guess_dir,
        wcs_guess_keep=args.wcs_guess_keep,
        min_idnum=args.min_idnum,
        phqual_rs_max=args.phqual_rs_max,
        makak_mode=args.makak,
    )

    # Makak takes its darks in the same stream, shutter closed (slitposx < 0.5).
    # They only feed the nightly dark statistics: sent on to the solve, each
    # one sits in pyrt-field-solve for minutes before failing.
    if args.makak and float(raw_header.get('SLITPOSX', 1.0)) < 0.5:
        pipeline._process_makak_dark(raw_path)
        sys.exit(0)

    if not args.force:
        existing = pipeline._check_existing_ecsv(str(raw_path))
        if existing:
            logger.info(f"Result already exists: {existing} (use -f to reprocess)")
            sys.exit(0)

    with tempfile.TemporaryDirectory(prefix='imgproc.') as _tmpdir:
        temp_dir = Path(_tmpdir)
        archive_raw = raw_path      # the frame as archived (kinseries jobs point to it)

        # A tile-compressed frame (FRAM-ORM 2021: Rice under a .fits name): everything
        # below reads the primary HDU, so it works on a plain copy; the archive keeps no WCS
        if compressed:
            raw_path = Path(plain_copy(str(raw_path), str(temp_dir / raw_path.name)))
            logger.info(f"{archive_raw.name}: tile-compressed, calibrating a plain copy")

        # 0. Patch windowing keywords if absent (SBT windowed frames only)
        if args.sbt_window_patch:
            with fits.open(str(raw_path)) as hdul:
                h = hdul[0].header
                already_patched = 'LTV1' in h and 'LTV2' in h
                naxis1 = h.get('NAXIS1')
                naxis2 = h.get('NAXIS2')
            if already_patched:
                logger.debug("sbt-window-patch: LTV1/2 already present, skipping")
            elif naxis1 == naxis2 and naxis1 in KNOWN_WINDOW_SIZES:
                kw = compute_keywords(naxis1, chip_w=4144, chip_h=4127, shift=0)
                if args.no_raw_update and not compressed:
                    # read-only archive: patch a copy, calibrate that (a compressed frame is one already)
                    shutil.copyfile(str(raw_path), str(temp_dir / raw_path.name))
                    raw_path = temp_dir / raw_path.name
                with fits.open(str(raw_path), mode='update') as hdul:
                    for key, (val, comment) in kw.items():
                        hdul[0].header[key] = (val, comment)
                logger.info(f"sbt-window-patch: wrote windowing keywords (window={naxis1})")
            else:
                logger.debug(f"sbt-window-patch: NAXIS1={naxis1} NAXIS2={naxis2} not a windowed frame, skipping")

        # 1. Dark/flat correction
        fits_file = pipeline.calibrate(raw_path, temp_dir)
        if fits_file is None:
            _fail(pipeline)
        calibrated = temp_dir / fits_file

        # 2. Web preview — runs in parallel with solve, does not delay corrwerr
        web_thread: Optional[threading.Thread] = None
        if realtime_now:
            web_thread = threading.Thread(
                target=_make_web_image, args=(calibrated, ccd_name), daemon=True,
            )
            web_thread.start()

        # 3. Source detection + solve + initial photometry
        if not pipeline.solve(fits_file, temp_dir):
            # Join before exit: ensures the preview completes and releases its
            # lock file while temp_dir is still alive (calibrated file exists).
            # Without this, a daemon thread killed by sys.exit leaves a stale
            # lock, causing the next image's preview to be skipped too.
            if web_thread is not None:
                web_thread.join(timeout=30)
            _fail(pipeline)

        # 3.5. Report FWHM from phcat catalog to RTS2 (real-time only)
        if realtime_now:
            cat_path = temp_dir / fits_file.replace('.fits', '.cat')
            _report_fwhm(cat_path, ccd_name)

        # 4. Copy WCS into raw image and release it to RTS2 for archiving.
        # Offline too: there raw_path is the archived frame itself (typically
        # one that landed in bad/ because real-time processing failed), and
        # this is the only chance to give it a WCS - the archive is root-owned
        # and privileges are dropped below, before the dophot refinement.
        if not args.no_raw_update:
            _copy_wcs_to_raw(calibrated, raw_path, chip_id)

        # 5. Report to RTS2 — corrwerr must be on stdout, nothing else may be
        if args.realtime:
            _corrwerr(calibrated, raw_header, chip_id)
            logger.info(f"corrwerr took {time.time() - t_start:.1f}s from start")

        # 5.5. Re-generate the web preview, now annotated — the WCS wasn't
        # available for step 2's pre-solve preview.  Join the step-2 thread
        # first: it shares the same /dev/shm lock/temp files, and without
        # joining, this call could see the lock still held and skip, or race
        # step 2's write; joining also guarantees the annotated version is
        # the one left on disk.
        if realtime_now:
            if web_thread is not None:
                web_thread.join(timeout=30)
            _make_web_image(calibrated, ccd_name, annotate=True,
                            catalog_dir=args.ancat_dir)

        # --- RTS2 reads corrwerr and begins archiving the raw image ---

        # Chown temp_dir to mates and make files world-readable before dropping
        # root.  shutil.move needs write access to the source directory; the
        # transient daemon runs as a different user and needs read access.
        import pwd, stat
        pw = pwd.getpwnam('mates')
        for p in [temp_dir, *temp_dir.rglob('*')]:
            try:
                os.chown(p, pw.pw_uid, pw.pw_gid)
                current = stat.S_IMODE(os.stat(p).st_mode)
                if p.is_dir():
                    os.chmod(p, current | 0o755)
                else:
                    os.chmod(p, current | 0o644)
            except OSError as e:
                logger.warning(f"chown/chmod {p}: {e}")

        # Drop from root to mates — all remaining work is in user space.
        _drop_privileges('mates')

        # 6. Refined photometry (as mates)
        ecsv = pipeline.photometry(fits_file, temp_dir, sip=args.sip, passes=args.passes)
        if ecsv is None and pipeline.used_wcs_guess:
            logger.warning(f"Rejected from the WCS guess ({pipeline.failure}), field-solving")
            pipeline.failure = None
            if pipeline.field_solve(fits_file, temp_dir):
                ecsv = pipeline.photometry(fits_file, temp_dir, sip=args.sip, passes=args.passes)
        if ecsv is None:
            _fail(pipeline)

        # 7. Save ECSV and PNG to phdb/png (as mates)
        ecsv_path = None
        if ctime is not None:
            ecsv_path, _ = pipeline.save_results(ecsv, temp_dir, ctime)

        # 8. Upload ECSV to database server
        if ecsv_path is not None and args.ssh_key is not None:
            from astropy.table import Table
            reason = db_gate(Table.read(str(ecsv_path), format='ascii.ecsv').meta, cfg)
            if reason:
                logger.warning(f"Not uploading {Path(ecsv_path).name} to the photometric database: {reason}")
            else:
                DatabaseUploader(ssh_key=args.ssh_key,
                                 local_phdb=args.phdb_root).upload_ecsv(ecsv_path)

        # 8.5. Sky map: the calibrated frame exists only here, in temp_dir.
        # A map failure is logged, the frame itself is done.
        if ecsv_path is not None and args.skymap_dir:
            try:
                from asarina.pipeline.skymap import add_frame, PROFILES
                t_map = time.time()
                res = add_frame(calibrated, ecsv_path, args.skymap_dir,
                                PROFILES[args.skymap_profile])
                logger.info(f"skymap: {res} ({time.time() - t_map:.1f}s)")
            except Exception as e:
                logger.exception(f"skymap: {e}")

        # 8.9. Kinetic series: queue it for the progressive light curve (kinseries.py),
        # which runs detached as this user.  Real-time only, as the transient search,
        # and before it: that call may block for up to two minutes.
        if ecsv_path is not None and (args.realtime or args.kinseries_queue) and args.kinseries_dir:
            try:
                from asarina.pipeline.kinseries import queue_job
                # the frame as pyrt-dophot left it (dft.fits: its refitted WCS, the one in the
                # ECSV); the solver's plain TAN of df.fits puts report cutouts off by pixels
                dft = temp_dir / fits_file.replace('df.fits', 'dft.fits')
                job = queue_job(args.kinseries_dir, raw_header, archive_raw, ecsv_path,
                                calibrated=dft if dft.exists() else calibrated, frames=args.kinseries_frames,
                                max_exptime=args.kinseries_max_exptime)
                if job:
                    logger.info(f"Kinetic series queued: {job}")
            except Exception as e:
                logger.warning(f"kinseries: {e}")

        # 9. Notify transient daemon (as mates, so fnovotny can read the files).
        # Real-time only: an offline batch would feed it the whole archive.
        if ecsv_path is not None and args.realtime:
            dft = temp_dir / fits_file.replace('df.fits', 'dft.fits')
            fits_for_transients = str(dft) if dft.exists() else str(calibrated)
            TransientSearcher().search_transients(ecsv_path, fits_for_transients)

        logger.info(f"imgproc took {time.time() - t_start:.1f}s total")


if __name__ == '__main__':
    main()
