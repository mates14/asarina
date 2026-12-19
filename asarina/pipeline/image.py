#!/usr/bin/env python3

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime

import numpy as np
from astropy.io import fits
import scipy.stats as stats

from pyrt.utils.chip_id import load_chip_id
from asarina.fitsimg import image_hdu

from asarina.pipeline.patch_window import compute_keywords, KNOWN_WINDOW_SIZES

# Camera-specific crop regions applied after dark/flat correction.
# FITS section [x1:x2, y1:y2] (1-indexed inclusive) → numpy [y1-1:y2, x1-1:x2]
#   mi6166, mi6167 (ex C1, C2): FITS [30:4127, 11:4108]
#   mi0008         (ex C3):     FITS [35:2218,  5:1476]
CAMERA_CROPS = {
    'mi6166': np.s_[10:4108, 29:4127],
    'mi6167': np.s_[10:4108, 29:4127],
    'mi0008': np.s_[4:1476,  34:2218],
    'mi0315': np.s_[19:1218, 215:1414],   # Makak zenith camera
    # FRAM-ORM C0 (G2-1000BI, CCD47-10) 1062x1026: DATASEC [1:1056,3:1026], the 6 columns
    # right and 2 rows at the bottom are overscan - left in, they made 'sources' where only
    # a few frames of a coadd covered (GRB 260619.091, EP 261003.010)
    'mi2596': np.s_[2:1026, 0:1056],
}

# A master dark's pixel this far (robust sigma of the dark less its 5x5 median) from its
# neighbours is a pixel whose dark is not to be trusted to the level a coadd needs: a hot pixel
# at another level than in the frame (FRAM-LL: a 20000 ADU dark pixel left -9000 ADU and made
# GRB 250129A's afterglow look like a chip defect), a cosmic ray the dark kept (GRB 240727.158:
# an 80 sigma dark pixel under a 15 mag 'NEW').  They go into the frame's BADPIX: single-frame
# photometry keeps them, the stacks (pyrt-combine) leave them out.
# The dark's own sigma alone is no scale: a master dark of many exposures has 0.2 ADU (D50,
# SBT), and 20 of it flagged every warm pixel (SBT mi6167: 217000, D50: 5000-94000) -- holes
# in coadds of frames that do not dither.  So also DARK_BAD_NOISE times the frame's own noise:
# a dark pixel matters when it is off by what the frame could show.
DARK_BAD_SIGMA = 20.0
DARK_BAD_NOISE = 5.0


def frame_noise(data):
    """Robust per-pixel noise of a raw frame: MAD of the differences of horizontal neighbours / sqrt 2
    (sky and read noise; stars and gradients hardly change it)."""
    d = np.asarray(data, np.float32)
    df = (d[:, 1::2][:, :d.shape[1] // 2] - d[:, 0::2][:, :d.shape[1] // 2]).ravel()
    df = df[np.isfinite(df)]
    if df.size == 0:
        return np.nan
    return float(1.4826 * np.median(np.abs(df - np.median(df))) / np.sqrt(2.0))


def dark_faults(dark, nsig=DARK_BAD_SIGMA, floor=0.0):
    """(y, x) of the dark's pixels more than max(nsig robust sigma, floor [ADU]) off the 5x5
    median of the dark, and that threshold."""
    from scipy.ndimage import median_filter
    d = np.asarray(dark, np.float32)
    r = d - median_filter(d, size=5, mode='nearest')
    med = np.median(r)
    s = 1.4826 * np.median(np.abs(r - med))
    if not np.isfinite(s) or s <= 0:
        return (np.zeros(0, int), np.zeros(0, int)), np.nan
    thr = max(nsig * s, floor if np.isfinite(floor) else 0.0)
    return np.nonzero(np.abs(r - med) > thr), thr

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Astronomical image processing pipeline for dark/flat calibration."""

    def __init__(self, temp_grouping: int = 5, exposure_tolerance: float = 3.0,
                 calib_dir_template: str = "/home/mates/flat{year}/",
                 calib_root: str = None,
                 max_year_search: int = 5,
                 sip: int = 1,
                 passes: int = 2,
                 dophot_model: str = None,
                 dophot_catalog: str = None,
                 dophot_maglim: float = None,
                 dophot_enlarge: float = None,
                 dophot_terms: str = None,
                 dophot_idlimit: int = None,
                 dophot_max_stars: int = 1000,
                 dophot_refit_zpn: bool = False,
                 dophot_zpn_from_camera: bool = False,
                 dophot_filter_terms: dict = None):
        self.temp_grouping = temp_grouping
        self.exposure_tolerance = exposure_tolerance
        self.calib_dir_template = calib_dir_template
        self.max_year_search = max_year_search
        # ASARINA_CALIB_ROOT: another master-frame tree for a whole run (archive replays
        # with per-epoch masters) without touching ~/calib
        self.calib_root = Path(calib_root or os.environ.get('ASARINA_CALIB_ROOT') or Path.home() / 'calib')
        self.sip = sip
        self.passes = passes
        self.dophot_model = dophot_model
        self.dophot_catalog = dophot_catalog
        self.dophot_maglim = dophot_maglim
        self.dophot_enlarge = dophot_enlarge
        self.dophot_terms = dophot_terms
        self.dophot_idlimit = dophot_idlimit
        self.dophot_max_stars = dophot_max_stars
        self.dophot_refit_zpn = dophot_refit_zpn
        self.dophot_zpn_from_camera = dophot_zpn_from_camera
        self.dophot_filter_terms = dophot_filter_terms
        self.master_darks = {}
        self.master_flats = {}
        self.flats_by_shape = {}     # (chip, filter, binx) -> {(ny, nx): path}
        self.dark_models = {}       # chip -> temp -> binx -> darkmodel file (asarina-darkmodel)
        self._dark_model_cache = {}
        self.rts_cats = {}          # chip -> temp -> binx -> RTS pixel catalogue (asarina-rtspix)
        self._rts_cache = {}
        self._rts_found = {}        # (chip, temp, binx) -> catalogue path or None
        self.objects = []
        self.loaded_files = set()
        self.loaded_calib_years = set()
        self.observation_year = None
        self.ccd_name = None
        self.chip_id = None
        # Why the last process_object() returned None, for the caller to act
        # on (asarina-imgproc turns it into its exit code): 'nodark',
        # 'noflat' or 'unreadable'.
        self.failure = None
        
    def _round_temperature(self, temp: float) -> int:
        """Round temperature to nearest group."""
        if temp >= 0:
            return self.temp_grouping * int(temp / self.temp_grouping + 0.5)
        else:
            return self.temp_grouping * int(temp / self.temp_grouping + 0.5 - 1)
    
    def _get_header_value(self, header: fits.Header, key: str, default=None):
        """Safely get header value with default."""
        try:
            return header[key]
        except KeyError:
            if default is not None:
                logger.warning(f"Header key '{key}' not found, using default: {default}")
                return default
            else:
                raise KeyError(f"Required header key '{key}' not found")
    
    def _extract_observation_year(self, filepath: str) -> Optional[int]:
        """Extract observation year from DATE-OBS keyword."""
        try:
            with fits.open(filepath) as hdul:
                date_obs = image_hdu(hdul).header.get('DATE-OBS')
                if date_obs:
                    # Handle various DATE-OBS formats (YYYY-MM-DD, YYYY-MM-DDTHH:MM:SS, etc.)
                    year_str = date_obs.split('-')[0]
                    return int(year_str)
        except Exception as e:
            logger.debug(f"Could not extract year from {filepath}: {e}")
        return None

    def _extract_ccd_name(self, filepath: str) -> Optional[str]:
        """Extract CCD_NAME from header."""
        try:
            with fits.open(filepath) as hdul:
                ccd_name = image_hdu(hdul).header.get('CCD_NAME')
                if ccd_name:
                    return ccd_name.strip()
        except Exception as e:
            logger.debug(f"Could not extract CCD_NAME from {filepath}: {e}")
        return None
    
    def _load_calibration_year(self, year: int) -> Tuple[int, int]:
        """Load calibration frames for a specific year from all known paths.

        Tries the following paths in order, accumulating from all that exist:
        1. New path: ~/calib/{chip_id}/{year}/
        2. Legacy SBT multi-camera: flat{year}/{ccd_name}/
        3. Legacy D50 single-camera: flat{year}/

        Already-loaded files are skipped, so the new path takes priority for
        any frames present in both locations.  Already-loaded years are no-ops.

        Returns:
            Tuple of (num_darks, num_flats) loaded from this year's directories
        """
        if year in self.loaded_calib_years:
            return 0, 0
        self.loaded_calib_years.add(year)

        total_darks = total_flats = 0

        # 1. New path: ~/calib/{chip_id}/{year}/
        if self.chip_id:
            new_path = self.calib_root / self.chip_id / str(year)
            if new_path.exists():
                logger.info(f"Loading calibration frames from {new_path}")
                d, f = self._load_fits_dir(new_path)
                total_darks += d
                total_flats += f
            else:
                logger.debug(f"New calib path not found: {new_path}")

        # 2. Legacy multi-camera path: flat{year}/{ccd_name}/
        legacy_base = Path(self.calib_dir_template.format(year=year))
        if self.ccd_name:
            multi_path = legacy_base / self.ccd_name
            if multi_path.exists():
                logger.info(f"Loading calibration frames from {multi_path}")
                d, f = self._load_fits_dir(multi_path)
                total_darks += d
                total_flats += f

        # 3. Legacy single-camera path: flat{year}/
        elif legacy_base.exists():
            logger.info(f"Loading calibration frames from {legacy_base}")
            d, f = self._load_fits_dir(legacy_base)
            total_darks += d
            total_flats += f

        return total_darks, total_flats

    def _year_search_order(self) -> List[int]:
        """Return years to search, closest to observation_year first (excluding it)."""
        if self.observation_year is None:
            return []
        offsets = []
        for i in range(1, self.max_year_search + 1):
            offsets.append(-i)
            offsets.append(i)
        return [self.observation_year + o for o in offsets]

    def _load_fits_dir(self, directory: Path) -> Tuple[int, int]:
        """Collect and load all FITS files from a directory, skipping duplicates."""
        fits_files = []
        for pattern in ['*.fits', '*.fit', '*.FITS', '*.FIT']:
            fits_files.extend(directory.glob(pattern))

        new_files = [str(f) for f in fits_files if str(f) not in self.loaded_files]
        if not new_files:
            logger.debug(f"No new calibration files in {directory}")
            return 0, 0

        logger.debug(f"Found {len(new_files)} new calibration files in {directory}")
        return self._load_calibration_files(new_files)

    def _load_calibration_files(self, file_paths: List[str]) -> Tuple[int, int]:
        """Internal method to load calibration frames from file list.
        
        Returns:
            Tuple of (num_darks, num_flats) loaded
        """
        num_darks = 0
        num_flats = 0
        
        for filepath in file_paths:
            # Skip if already loaded
            if filepath in self.loaded_files:
                continue
                
            try:
                with fits.open(filepath) as hdul:
                    # our calibration files keep IMAGETYP in the primary header, also those
                    # with the data in extensions (the dark model: A, B, RMS, NUSED); a raw
                    # frame tile-compressed under a .fits name has it in the image HDU
                    header = hdul[0].header if 'IMAGETYP' in hdul[0].header \
                        else image_hdu(hdul).header
                    chip = load_chip_id(header)
                    
                    try:
                        image_type = header['IMAGETYP']
                    except KeyError:
                        logger.debug(f"{filepath}: No IMAGETYP keyword, skipping")
                        continue
                    
                    binx = self._get_header_value(header, 'BINX', 1)
                    
                    if image_type == 'mdark':
                        temp = self._round_temperature(header['CCD_TEMP'])
                        expt = header['EXPTIME']
                        
                        # Initialize nested dictionaries
                        if chip not in self.master_darks:
                            self.master_darks[chip] = {}
                        if temp not in self.master_darks[chip]:
                            self.master_darks[chip][temp] = {}
                        if binx not in self.master_darks[chip][temp]:
                            self.master_darks[chip][temp][binx] = {}
                        
                        # Keyed by exposure, shape AND window origin: a windowed (e.g.
                        # 200x200) dark of the same exposure must not shadow the full-frame
                        # one, nor a window elsewhere on the chip stand in for this one.
                        # Only add if not already present (avoid overwriting)
                        win = self._parse_ccdsec(header)
                        origin = (win[0].start, win[1].start) if win is not None else None
                        key = (expt, (header.get('NAXIS2'), header.get('NAXIS1')), origin)
                        if key not in self.master_darks[chip][temp][binx]:
                            self.master_darks[chip][temp][binx][key] = filepath
                            num_darks += 1
                        
                    elif image_type == 'dmodel':
                        # asarina-darkmodel: the dark of one readout of any exposure; it beats
                        # the master darks wherever it is found (full frame, cropped for a window)
                        temp = self._round_temperature(header['CCD_TEMP'])
                        slot = self.dark_models.setdefault(chip, {}).setdefault(temp, {})
                        if binx not in slot:
                            slot[binx] = filepath
                            num_darks += 1

                    elif image_type == 'rtspix':
                        # asarina-rtspix: the two-faced hot pixels, their dark set per frame
                        temp = self._round_temperature(header['CCD_TEMP'])
                        slot = self.rts_cats.setdefault(chip, {}).setdefault(temp, {})
                        if binx not in slot:
                            slot[binx] = filepath

                    elif image_type == 'mflat':
                        fltr = header['FILTER']
                        
                        # Initialize nested dictionaries
                        if chip not in self.master_flats:
                            self.master_flats[chip] = {}
                        if fltr not in self.master_flats[chip]:
                            self.master_flats[chip][fltr] = {}
                        
                        # Only add if not already present
                        if binx not in self.master_flats[chip][fltr]:
                            self.master_flats[chip][fltr][binx] = filepath
                            num_flats += 1
                        # and by size: a chip with flats of two geometries in one binning (FRAM-LL
                        # 2x2: the 1024x1024 window, and the full chip of the mosaics)
                        shp = (header.get('NAXIS2'), header.get('NAXIS1'))
                        self.flats_by_shape.setdefault((chip, fltr, binx), {}).setdefault(shp, filepath)
                        
                    elif image_type == 'object':
                        self.objects.append(filepath)
                
                # Mark as loaded
                self.loaded_files.add(filepath)
                        
            except Exception as e:
                logger.error(f"Error df correcting 2 {filepath}: {e}")
                continue
        
        return num_darks, num_flats

    def load_calibration_frames(self, file_paths: List[str]) -> Tuple[int, int]:
        """Load master darks and flats from file list, plus calibration directory.

        Returns:
            Tuple of (num_darks, num_flats) loaded
        """
        # First pass: determine observation year, CCD name, and chip_id from first file
        if file_paths:
            if self.observation_year is None:
                self.observation_year = self._extract_observation_year(file_paths[0])
            if self.ccd_name is None:
                self.ccd_name = self._extract_ccd_name(file_paths[0])
                if self.ccd_name:
                    logger.debug(f"Determined CCD name: {self.ccd_name}")
            if self.chip_id is None:
                try:
                    with fits.open(file_paths[0]) as hdul:
                        self.chip_id = load_chip_id(image_hdu(hdul).header)
                        if self.chip_id == 'unknown':
                            self.chip_id = None
                        else:
                            logger.debug(f"Determined chip_id: {self.chip_id}")
                except Exception as e:
                    logger.debug(f"Could not determine chip_id from {file_paths[0]}: {e}")

        # Load files from command line
        num_darks, num_flats = self._load_calibration_files(file_paths)

        # Load additional calibration frames from directory
        if self.observation_year is None:
            logger.warning("No observation year determined, skipping calibration directory")
            dir_darks = dir_flats = 0
        else:
            dir_darks, dir_flats = self._load_calibration_year(self.observation_year)

        total_darks = num_darks + dir_darks
        total_flats = num_flats + dir_flats

        logger.info(f"Loaded {total_darks} darks, {total_flats} flats, {len(self.objects)} objects")
        if dir_darks > 0 or dir_flats > 0:
            logger.debug(f"From calibration directory: {dir_darks} darks, {dir_flats} flats")

        return total_darks, total_flats
    
    def _parse_ccdsec(self, header: fits.Header) -> Optional[np.s_]:
        """Return numpy slice for a windowed frame, or None for a full-frame image.

        Reads CCDSEC '[x1:x2,y1:y2]' (1-indexed, FITS column-first convention).
        Falls back to LTV1/LTV2 + NAXIS when CCDSEC is absent (either sign, see below).
        """
        import re
        ccdsec = header.get('CCDSEC')
        if ccdsec:
            m = re.match(r'\[(\d+):(\d+),(\d+):(\d+)\]', ccdsec.strip())
            if not m:
                logger.warning(f"Cannot parse CCDSEC: {ccdsec}")
                return None
            x1, x2, y1, y2 = (int(g) for g in m.groups())
            return np.s_[y1-1:y2, x1-1:x2]

        ltv1 = header.get('LTV1', 0.0)
        ltv2 = header.get('LTV2', 0.0)
        if ltv1 == 0.0 and ltv2 == 0.0:
            return None
        naxis1 = header.get('NAXIS1')
        naxis2 = header.get('NAXIS2')
        if not naxis1 or not naxis2:
            return None
        # IRAF/RTS2: physical = logical - LTV, i.e. LTV = -(window offset); RTS2 writes it so
        # since rts2ng b76ad27 (cameras started with --detsize).  patch_window.py has always
        # written the offset itself, positive - archived SBT frames carry that.  A window
        # offset is never negative, so the sign tells the two apart.
        x1 = int(round(abs(ltv1))) + 1
        y1 = int(round(abs(ltv2))) + 1
        return np.s_[y1-1:y1-1+naxis2, x1-1:x1-1+naxis1]

    def _find_best_dark_in_memory(self, chip: str, rounded_temp: int, binx: int,
                                   expt: float, shape=None, origin=None) -> Optional[str]:
        """Search already-loaded darks for the best match (no I/O).

        With shape (ny, nx) given, a dark of exactly that shape and window origin
        (y0, x0) is preferred; otherwise the largest one (a full frame, cropped by
        the caller for a windowed frame).  Darks of any other shape or position
        are never returned (a window elsewhere on the chip has other hot pixels).
        """
        if (chip not in self.master_darks or
                rounded_temp not in self.master_darks[chip] or
                binx not in self.master_darks[chip][rounded_temp]):
            return None

        available = self.master_darks[chip][rounded_temp][binx]
        # the usable exposures first, then the geometry: this window exactly, else the
        # largest (a full frame, cropped by the caller)
        usable = [k for k in available if abs(expt - k[0]) <= self.exposure_tolerance]
        if not usable:
            return None
        geoms = {(sh, org) for _, sh, org in usable}
        if shape is not None and (tuple(shape), origin) in geoms:
            want = (tuple(shape), origin)
        else:
            full = [g for g in geoms if g[1] is None]   # never a window from elsewhere
            if shape is not None:
                # it must hold the frame: a window-sized dark without window keywords (FRAM-LL
                # 2x2 1024x1024) is no dark for a full-chip frame of that binning (a mosaic)
                full = [g for g in full if g[0][0] is not None and g[0][1] is not None
                        and g[0][0] >= shape[0] and g[0][1] >= shape[1]]
            if not full:
                return None
            want = max(full, key=lambda g: (g[0][0] or 0) * (g[0][1] or 0))
        best = min((k for k in usable if (k[1], k[2]) == want), key=lambda k: abs(expt - k[0]))
        return available[best]

    def find_best_dark(self, chip: str, temp: float, binx: int, expt: float,
                       shape=None, origin=None) -> Optional[str]:
        """Find the best matching dark frame, falling back to adjacent years if needed."""
        rounded_temp = self._round_temperature(temp)

        result = self._find_best_dark_in_memory(chip, rounded_temp, binx, expt, shape, origin)
        if result is not None:
            return result

        # Try adjacent years, closest first
        for year in self._year_search_order():
            darks, _ = self._load_calibration_year(year)
            if darks > 0:
                result = self._find_best_dark_in_memory(chip, rounded_temp, binx, expt, shape, origin)
                if result is not None:
                    logger.info(f"Using dark from {year} as fallback "
                                f"(not available for {self.observation_year})")
                    return result

        return None

    def find_dark_model(self, chip: str, temp: float, binx: int) -> Optional[str]:
        """The dark model (asarina-darkmodel) of this chip, temperature and binning: this
        year's, else the nearest year's."""
        rt = self._round_temperature(temp)
        get = lambda: self.dark_models.get(chip, {}).get(rt, {}).get(binx)
        if get() is not None:
            return get()
        for year in self._year_search_order():
            self._load_calibration_year(year)
            if get() is not None:
                logger.info(f"Using the dark model from {year} (none for {self.observation_year})")
                return get()
        return None

    def find_rtspix(self, chip: str, temp: float, binx: int, shape=None, windowed=False):
        """The RTS pixel catalogue (asarina-rtspix) of this chip, temperature and binning of
        the observation year, else of the year before (January, before the new year has its
        own: the last one of the old year reaches into it); loaded, or None.  The pixels come
        and go, so a catalogue is only good near its dates: the caller checks the frame's date
        against its DATE0..DATE1 +- 30 d (rtspix.covers), which also keeps a later year's
        catalogue off older frames.  With shape (ny, nx): a catalogue of exactly that frame
        size, else - for a window whose place on the chip is known (windowed) - one at least
        as large, read at the window's origin; never a smaller one (FRAM-LL 2x2: the 1024x1024
        window catalogue is not for the full-chip mosaic frames), nor a larger one for a frame
        of unknown origin (FRAM-ORM to 2019-06: the 1056x1024 data section, whose 1062x1026
        catalogue would be 2 rows off).  Looks only for rtspix-*.fits in calib_root/chip/year:
        never loads darks or flats."""
        from asarina.calib.rtspix import geometry
        rt = self._round_temperature(temp)
        key = (chip, rt, binx, tuple(shape) if shape is not None else None, bool(windowed))
        if key not in self._rts_found:
            def fits_frame(g):
                if shape is None or g is None:
                    return True
                return g == tuple(shape) or (windowed and g[0] >= shape[0] and g[1] >= shape[1])
            def best(cands):            # [(path, geometry)]
                ok = [c for c in cands if fits_frame(c[1])]
                exact = [c for c in ok if shape is not None and c[1] == tuple(shape)]
                return (exact or ok or [(None, None)])[0][0]
            years = [self.observation_year, self.observation_year - 1] if self.observation_year else []
            path = None
            for year in years if chip else []:
                cands = []
                for f in sorted((self.calib_root / chip / str(year)).glob('rtspix-*.fits')):
                    try:
                        h = fits.getheader(f)
                    except Exception:
                        continue
                    if h.get('IMAGETYP') == 'rtspix' and 'CCD_TEMP' in h and \
                            self._round_temperature(h['CCD_TEMP']) == rt and int(h.get('BINX', 1)) == binx:
                        cands.append((str(f), geometry(h, f)))
                path = best(cands)
                if path is not None:
                    break
            if path is None and not years:
                p0 = self.rts_cats.get(chip, {}).get(rt, {}).get(binx)
                path = best([(p0, geometry(fits.getheader(p0), p0))]) if p0 else None
            self._rts_found[key] = path
        path = self._rts_found[key]
        if path is None:
            return None
        if path not in self._rts_cache:
            from asarina.calib.rtspix import load as load_rts
            self._rts_cache = {path: load_rts(path)}
            self._rts_cache[path]['path'] = path
        return self._rts_cache[path]

    @staticmethod
    def readouts(header) -> Optional[int]:
        """Readouts summed into a raw frame: COADDS (the D50 kinetic series: the sum of its
        KINNUM readouts), 1 for a plain frame; None for an on-chip accumulation without COADDS
        (what one readout's exposure is there is not known: the master darks take it)."""
        try:
            n = int(header.get('COADDS') or 0)
        except (TypeError, ValueError):
            n = 0
        if n >= 1:
            return n
        if str(header.get('ACQMODE', '')).strip().lower() == 'accumulate' and int(header.get('ACCNUM') or 1) > 1:
            return None
        return 1

    def model_dark(self, chip: str, temp: float, binx: int, expt: float, nread: int = 1):
        """The dark of nread readouts of expt/nread seconds each from the dark model:
        (full-frame array, description), or (None, None) without a model."""
        path = self.find_dark_model(chip, temp, binx)
        if path is None or nread is None:
            return None, None
        if path not in self._dark_model_cache:
            from asarina.calib.darkmodel import load_model
            self._dark_model_cache = {path: load_model(path)}    # one at a time: 2 x 8 MB
        m = self._dark_model_cache[path]
        t = float(expt) / nread
        d = nread * (m['M0'] + m['M1'] * t + m['A'] + m['B'] * t)
        return d, f"{os.path.basename(path)} {nread}x{t:g}s"

    def _find_flat_in_memory(self, chip: str, fltr: str, binx: int, shape=None) -> Optional[str]:
        """Search already-loaded flats for a match (no I/O): of exactly this shape if there is
        one, else the flat of the binning (a full frame, cropped for a window)."""
        exact = self.flats_by_shape.get((chip, fltr, binx), {}).get(tuple(shape) if shape is not None else None)
        if exact is not None:
            return exact
        if (chip not in self.master_flats or
                fltr not in self.master_flats[chip] or
                binx not in self.master_flats[chip][fltr]):
            return None
        return self.master_flats[chip][fltr][binx]

    def find_flat(self, chip: str, fltr: str, binx: int, shape=None) -> Optional[str]:
        """Find matching flat field, falling back to adjacent years if needed."""
        result = self._find_flat_in_memory(chip, fltr, binx, shape)
        if result is not None:
            return result

        # Try adjacent years, closest first
        for year in self._year_search_order():
            _, flats = self._load_calibration_year(year)
            if flats > 0:
                result = self._find_flat_in_memory(chip, fltr, binx, shape)
                if result is not None:
                    logger.info(f"Using flat from {year} as fallback "
                                f"(not available for {self.observation_year})")
                    return result

        return None
    
    def process_object(self, obj_path: str, output_dir: str = ".",
                      overwrite: bool = False,
                      photometry: bool = True) -> Optional[str]:
        """Process a single object frame.

        Performs dark/flat correction and, by default, a full solve+photometry
        pass (same iterative dophot as the automated pipeline).  The FITS and
        its paired ECSV are written to output_dir only when the astrometric
        quality check passes; on failure nothing is written.

        Pass photometry=False to get the raw dark/flat-corrected file only.

        Returns the output FITS path on success, None otherwise.
        """
        try:
            with fits.open(obj_path) as hdul:
                # the primary, or a tile-compressed frame's extension (FRAM-ORM 2021)
                header = image_hdu(hdul).header
                data = image_hdu(hdul).data

                # Extract metadata
                chip = load_chip_id(header)
                c_time = header['CTIME']
                fltr = header['FILTER']
                usec = header['USEC']
                temp = header['CCD_TEMP']
                expt = header['EXPTIME']
                binx = self._get_header_value(header, 'BINX', 1)

                # Generate output filename
                datum = datetime.utcfromtimestamp(c_time)
                datestr = datum.strftime("%Y%m%d%H%M%S")
                output_name = f"{datestr}-{usec//1000:03d}-{fltr}-{expt:03.0f}-df.fits"
                output_path = Path(output_dir) / output_name

                if output_path.exists() and not overwrite:
                    logger.warning(f"{output_name}: Would overwrite existing file")
                    return None

                # Find calibration frames: the dark model if there is one, else a master dark
                win0 = self._parse_ccdsec(header)
                flat_path = self.find_flat(chip, fltr, binx, shape=data.shape)
                model_data, model_desc = self.model_dark(chip, temp, binx, expt, self.readouts(header))
                if model_data is not None and flat_path is not None and \
                        model_data.shape != fits.getdata(flat_path).shape:
                    model_data = None     # not a full frame of this chip: the master darks
                dark_path = model_desc if model_data is not None else \
                    self.find_best_dark(chip, temp, binx, expt, shape=data.shape,
                                        origin=(win0[0].start, win0[1].start) if win0 is not None else None)

                if dark_path is None:
                    self.failure = 'nodark'
                    logger.error(f"{output_name}: No suitable dark frame "
                                 f"(chip={chip} temp={temp:.1f} bin={binx} exptime={expt})")
                    return None

                if flat_path is None:
                    self.failure = 'noflat'
                    logger.error(f"{output_name}: No suitable flat field "
                                 f"(chip={chip} filter={fltr} bin={binx})")
                    return None

                # Load calibration data
                if model_data is not None:
                    dark_data = model_data
                    header['DARK'] = (model_desc[:68], 'dark model, readouts x exposure')
                else:
                    with fits.open(dark_path) as dark_hdul:
                        dark_data = dark_hdul[0].data
                    header['DARK'] = (os.path.basename(dark_path)[:68], 'master dark')

                with fits.open(flat_path) as flat_hdul:
                    flat_data = flat_hdul[0].data

                # Bias level from the overscan (asarina.calib.overscan): a full frame of a chip
                # with one is brought to the chip's reference level, and its dark with it (a
                # dark of corrected darks is there already and stays; an older one follows its
                # own overscan).  A window has no overscan: both stay as read.
                from asarina.calib import overscan
                data, ovs = overscan.correct(data, header, chip=chip)
                if ovs is not None and np.ndim(dark_data) == 2:
                    dark_data, _ = overscan.correct(dark_data, chip=chip)

                # Crop calibration frames to match a windowed science frame
                window = self._parse_ccdsec(header)
                if window is None and data.shape != flat_data.shape:
                    # RTS2 (SBT) windowed frames carry no CCDSEC/LTV: assume the
                    # window is centred on the full readout, sized like the flat
                    # (always full frame; the dark may be a window-sized one).
                    naxis2, naxis1 = data.shape
                    if naxis1 == naxis2 and naxis1 in KNOWN_WINDOW_SIZES:
                        chip_h, chip_w = flat_data.shape
                        kw = compute_keywords(naxis1, chip_w=chip_w, chip_h=chip_h, shift=0)
                        for key, (val, comment) in kw.items():
                            header[key] = (val, comment)
                        window = self._parse_ccdsec(header)
                        logger.info(f"{output_name}: no window keywords, assuming centred "
                                    f"{naxis1}x{naxis1} window on {chip_w}x{chip_h} chip")
                if window is not None:
                    logger.info(f"{output_name}: windowed frame, cropping calibrations to {header.get('CCDSEC', 'LTV-derived')}")
                    if dark_data.shape != data.shape:   # a window-sized dark needs no crop
                        dark_data = dark_data[window]
                    flat_data = flat_data[window]
                # a calibration of another geometry is a missing one, not a crash ('unreadable')
                for kind, cal in (('nodark', dark_data), ('noflat', flat_data)):
                    if np.shape(cal) != data.shape:
                        self.failure = kind
                        logger.error(f"{output_name}: {'dark' if kind == 'nodark' else 'flat'} "
                                     f"{'x'.join(map(str, np.shape(cal)[::-1]))} does not fit the "
                                     f"{'x'.join(map(str, data.shape[::-1]))} frame "
                                     f"(chip={chip} bin={binx})")
                        return None

                # Two-faced (RTS) hot pixels: the dark of each at the level this frame shows
                rts = self.find_rtspix(chip, temp, binx, shape=data.shape, windowed=window is not None)
                mjd = (float(c_time) + 0.5 * float(expt)) / 86400.0 + 40587.0
                if rts is not None:
                    from asarina.calib.rtspix import covers
                    if not covers(rts, mjd):
                        logger.info(f"{output_name}: RTS catalogue {os.path.basename(rts['path'])} is of "
                                    f"{rts['header'].get('DATE0')}..{rts['header'].get('DATE1')}, not used")
                        rts = None
                if rts is not None:
                    from asarina.calib.rtspix import fix_dark
                    origin = (window[0].start or 0, window[1].start or 0) if window is not None else (0, 0)
                    dark_data, rs = fix_dark(data, dark_data, rts, float(expt), origin=origin, mjd=mjd)
                    header['RTSPIX'] = (os.path.basename(rts['path'])[:68], 'RTS hot pixel catalogue')
                    header['RTSFIX'] = (rs['fixed'], 'RTS pixels set to the level seen')
                    header['RTSUNK'] = (rs['unknown'], 'RTS pixels undecided, dark as was, BADPIX')
                    bad_yx = rs['bad']
                    logger.debug(f"  {output_name}: RTS pixels {rs['fixed']} fixed, {rs['unknown']} undecided")
                else:
                    bad_yx = None

                # The dark's own faults (DARK_BAD_SIGMA) join BADPIX
                if np.ndim(dark_data) == 2:
                    (fy, fx), dthr = dark_faults(dark_data, floor=DARK_BAD_NOISE * frame_noise(data))
                else:
                    fy, fx, dthr = (), (), np.nan
                if len(fy):
                    nx_ = dark_data.shape[1]
                    if bad_yx is not None and len(bad_yx[0]):
                        yx = np.unique(np.r_[np.asarray(bad_yx[0]) * nx_ + np.asarray(bad_yx[1]), fy * nx_ + fx])
                        bad_yx = (yx // nx_, yx % nx_)
                    else:
                        bad_yx = (fy, fx)
                    header['DARKBAD'] = (int(len(fy)), 'dark pixels off their neighbours by > DARKTHR: BADPIX')
                    header['DARKTHR'] = (round(float(dthr), 2), f'[ADU] max({DARK_BAD_SIGMA:g} sigma dark, '
                                                                f'{DARK_BAD_NOISE:g} sigma frame)')

                # Perform calibration
                calibrated = (data - dark_data) / flat_data

                # Crop to active area — only meaningful for full-frame readouts
                crop = None if window is not None else CAMERA_CROPS.get(chip)
                if crop is not None:
                    calibrated = calibrated[crop]
                    if 'CRPIX1' in header:
                        header['CRPIX1'] -= crop[1].start  # column offset
                    if 'CRPIX2' in header:
                        header['CRPIX2'] -= crop[0].start  # row offset

                # The pixels whose dark is not known, in the output's own pixels: BADPIX
                if bad_yx is not None and len(bad_yx[0]):
                    by, bx = bad_yx
                    if crop is not None:
                        by, bx = by - (crop[0].start or 0), bx - (crop[1].start or 0)
                    cy, cx = calibrated.shape
                    keep = (by >= 0) & (by < cy) & (bx >= 0) & (bx < cx)
                    from pyrt.utils import badpix
                    badpix.to_header(header, by[keep], bx[keep], nx=cx)

                output_hdu = fits.PrimaryHDU(data=calibrated, header=header)

                logger.debug(f"  {output_name}: mean={np.mean(calibrated):.1f}, "
                             f"std={np.std(calibrated):.1f}, median={np.median(calibrated):.1f}")

            # --- dark/flat only ---
            if not photometry:
                output_hdu.writeto(output_path, overwrite=overwrite)
                return str(output_path)

            # --- solve + photometry; write only on quality-checked success ---
            from asarina.pipeline.ingest import PhotometryPipeline  # local: avoids circular import
            pipeline = PhotometryPipeline(
                dophot_model=self.dophot_model,
                dophot_catalog=self.dophot_catalog,
                dophot_maglim=self.dophot_maglim,
                dophot_enlarge=self.dophot_enlarge,
                dophot_terms=self.dophot_terms,
                dophot_idlimit=self.dophot_idlimit,
                dophot_max_stars=self.dophot_max_stars,
                dophot_refit_zpn=self.dophot_refit_zpn,
                dophot_zpn_from_camera=self.dophot_zpn_from_camera,
                dophot_filter_terms=self.dophot_filter_terms,
            )

            with tempfile.TemporaryDirectory() as tmp_str:
                tmp = Path(tmp_str)
                output_hdu.writeto(str(tmp / output_name))

                if not pipeline.solve(output_name, tmp):
                    logger.warning(f"{output_name}: astrometric solve failed — skipped")
                    return None

                ecsv_name = pipeline.photometry(output_name, tmp,
                                                sip=self.sip, passes=self.passes)
                if ecsv_name is None:
                    logger.warning(f"{output_name}: photometry/quality check failed — skipped")
                    return None

                # pyrt-dophot writes the astrometrised image as {base}t.fits, not in-place.
                dft_name = output_name.replace('.fits', 't.fits')
                if not (tmp / dft_name).exists():
                    logger.warning(f"{dft_name}: astrometrised FITS not found — skipped")
                    return None

                ecsv_output = output_path.with_suffix('.ecsv')
                if ecsv_output.exists() and not overwrite:
                    logger.warning(f"{ecsv_output.name}: Would overwrite existing file")
                    return None

                # Rename dft.fits → df.fits so FITS and ECSV share the same stem.
                shutil.move(str(tmp / dft_name), str(output_path))
                shutil.move(str(tmp / ecsv_name), str(ecsv_output))

            logger.info(f"Wrote {output_path.name} + {ecsv_output.name}")
            return str(output_path)

        except Exception as e:
            self.failure = 'unreadable'
            logger.error(f"Error processing {obj_path}: {e}")
            return None
    
    def process_all_objects(self, output_dir: str = ".",
                           overwrite: bool = False,
                           photometry: bool = True) -> List[str]:
        """Process all loaded object frames.

        Returns:
            List of successfully processed output files
        """
        successful = []

        for obj_path in self.objects:
            result = self.process_object(obj_path, output_dir, overwrite, photometry)
            if result:
                successful.append(result)

        logger.debug(f"Successfully processed {len(successful)}/{len(self.objects)} frames")
        return successful


def _process_via_pipeline(pipeline, image_path: Path, output_dir: Path,
                          no_photometry: bool, overwrite: bool,
                          sip: int = 1, passes: int = 2) -> None:
    """Process one image through PhotometryPipeline, writing results to output_dir.

    Used when --smart-dark or --makak are given (the ImageProcessor master-dark
    path is bypassed entirely).
    """
    from asarina.pipeline.ingest import PhotometryPipeline  # already imported by caller
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        fits_file = pipeline.calibrate(image_path, tmp)
        if fits_file is None:
            return

        output_fits = output_dir / fits_file

        if no_photometry:
            shutil.copy(str(tmp / fits_file), str(output_fits))
            logger.info(f"Wrote {output_fits}")
            return

        if not pipeline.solve(fits_file, tmp):
            logger.warning(f"{fits_file}: astrometric solve failed — skipped")
            return

        ecsv_name = pipeline.photometry(fits_file, tmp, sip=sip, passes=passes)
        if ecsv_name is None:
            logger.warning(f"{fits_file}: photometry/quality check failed — skipped")
            return

        dft_name = fits_file.replace('.fits', 't.fits')
        if not (tmp / dft_name).exists():
            logger.warning(f"{dft_name}: astrometrised FITS not found — skipped")
            return

        if output_fits.exists() and not overwrite:
            logger.warning(f"{output_fits.name}: already exists, use --overwrite")
            return

        ecsv_output = output_fits.with_suffix('.ecsv')
        shutil.move(str(tmp / dft_name), str(output_fits))
        shutil.move(str(tmp / ecsv_name), str(ecsv_output))
        logger.info(f"Wrote {output_fits.name} + {ecsv_output.name}")


def main():
    """Command line interface."""
    from asarina.config import pre_parse, load_config, as_argparse_defaults, filter_terms, SYSTEM_CONFIG_FILE, USER_CONFIG_FILE

    config_file, camera, remaining = pre_parse()
    cfg = load_config(config_file, camera)
    defaults = as_argparse_defaults(cfg)

    parser = argparse.ArgumentParser(
        description="Produce calibrated FITS files (dark/flat correction + optional solve/dophot)"
    )
    parser.add_argument('files', nargs='+', help='Input FITS files')
    parser.add_argument('-o', '--output-dir', default='.',
                       help='Output directory (default: current directory)')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing output files')
    parser.add_argument('--no-photometry', action='store_true',
                       help='Skip solve+photometry; write dark/flat-corrected FITS only')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='Verbose output')

    std = parser.add_argument_group('standard calibration (master dark/flat)')
    std.add_argument('--temp-grouping', type=int, default=5,
                     help='Temperature grouping for darks (default: 5)')
    std.add_argument('--exposure-tolerance', type=float, default=3.0,
                     help='Max exposure time difference for dark matching (default: 3.0)')
    std.add_argument('--calib-dir', default='/home/mates/flat{year}/',
                     help='Calibration directory template (default: /home/mates/flat{year}/)')

    alt = parser.add_argument_group('alternative calibration / camera')
    alt.add_argument('--smart-dark', metavar='CALIB.npy',
                     help='Per-pixel dark model; bypasses master dark+flat entirely')
    alt.add_argument('--makak', action='store_true',
                     help='Makak camera: dark-frame detection, 55"/px hint, mi0315 crop')
    alt.add_argument('--pixel-scale', type=float, metavar='ARCSEC',
                     help='Pixel scale hint for pyrt-field-solve (arcsec/px)')

    phot = parser.add_argument_group('photometry (pyrt-dophot)')
    phot.add_argument('--sip', type=int, default=1, metavar='N',
                      help='SIP polynomial order for pyrt-dophot (default: 1)')
    phot.add_argument('--passes', type=int, default=2, metavar='N',
                      help='Number of pyrt-dophot passes (default: 2)')
    phot.add_argument('--dophot-model', metavar='FILE')
    phot.add_argument('--dophot-catalog', metavar='NAME')
    phot.add_argument('--dophot-maglim', type=float, metavar='N')
    phot.add_argument('--dophot-enlarge', type=float, metavar='N')
    phot.add_argument('--dophot-terms', metavar='TERMS')
    phot.add_argument('--dophot-idlimit', type=int, metavar='N')
    phot.add_argument('--dophot-max-stars', type=int, default=1000, metavar='N')
    phot.add_argument('--refit-zpn', action='store_true',
                      help='Refit ZPN radial terms (pyrt-dophot -z) from the '
                           'second pass on. Off by default, and never applied '
                           'to the first pass: on a subsampled star list the '
                           'refit is under-constrained and runs away.')
    phot.add_argument('--zpn-from-camera', action='store_true',
                      help='First pass uses the camera ZPN model hardcoded in '
                           'pyrt (pyrt-dophot --zpn-from-camera) instead of the '
                           'field-solve TAN; cameras without a model ignore it.')

    cfg_grp = parser.add_argument_group('configuration')
    cfg_grp.add_argument('--config', metavar='FILE',
                         help=f'Config file (overrides cascade: {SYSTEM_CONFIG_FILE}, {USER_CONFIG_FILE})')
    cfg_grp.add_argument('--camera', metavar='NAME',
                         help='Camera section in config to apply '
                              '(default: auto-detected from CCD_NAME header)')

    parser.set_defaults(**defaults)
    args = parser.parse_args(remaining)

    logging.basicConfig(
        stream=sys.stderr,
        format='%(asctime)s %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.getLogger().setLevel(logging.DEBUG if args.verbose else logging.INFO)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.smart_dark or args.makak:
        # Smart-dark / Makak: ImageProcessor master-dark path is wrong here;
        # route everything through PhotometryPipeline which owns the smart-dark branch.
        from asarina.pipeline.ingest import PhotometryPipeline
        pipeline = PhotometryPipeline(
            smart_dark_calib=args.smart_dark,
            makak_mode=args.makak,
            pixel_scale=args.pixel_scale,
            dophot_model=args.dophot_model,
            dophot_catalog=args.dophot_catalog,
            dophot_maglim=args.dophot_maglim,
            dophot_enlarge=args.dophot_enlarge,
            dophot_terms=args.dophot_terms,
            dophot_idlimit=args.dophot_idlimit,
            dophot_max_stars=args.dophot_max_stars,
            dophot_refit_zpn=args.refit_zpn,
            dophot_zpn_from_camera=args.zpn_from_camera,
            dophot_filter_terms=filter_terms(cfg),
        )
        for f in args.files:
            _process_via_pipeline(pipeline, Path(f), output_dir,
                                  args.no_photometry, args.overwrite,
                                  sip=args.sip, passes=args.passes)
    else:
        # Standard path: ImageProcessor finds and applies master darks/flats,
        # then optionally hands off to PhotometryPipeline for solve+dophot.
        processor = ImageProcessor(
            temp_grouping=args.temp_grouping,
            exposure_tolerance=args.exposure_tolerance,
            calib_dir_template=args.calib_dir,
            sip=args.sip,
            passes=args.passes,
            dophot_model=args.dophot_model,
            dophot_catalog=args.dophot_catalog,
            dophot_maglim=args.dophot_maglim,
            dophot_enlarge=args.dophot_enlarge,
            dophot_terms=args.dophot_terms,
            dophot_idlimit=args.dophot_idlimit,
            dophot_max_stars=args.dophot_max_stars,
            dophot_refit_zpn=args.refit_zpn,
            dophot_zpn_from_camera=args.zpn_from_camera,
            dophot_filter_terms=filter_terms(cfg),
        )
        processor.load_calibration_frames(args.files)
        processor.process_all_objects(args.output_dir, args.overwrite,
                                      photometry=not args.no_photometry)


if __name__ == "__main__":
    main()
