"""Per-camera configuration file support for asarina tools.

Config files are read in cascade order; later files override earlier ones:
  1. /etc/asarina/config   — system-wide (shared by all users, including root)
  2. ~/.config/asarina/config — per-user override
  --config FILE replaces the cascade and reads only the named file.

  include = FILE[,FILE...] in a file's [DEFAULT] reads those files first (relative to the
  including file's directory, ~ expanded), so the file overrides them key by key: a site's
  camera settings once (the repo's sites/<site>/asarina.conf), and per mode (real time,
  archive, rerun) a small file with include = that one plus its own output paths.

  [DEFAULT]        — baseline defaults applied to every camera
  [<camera_name>]  — overrides for a specific camera (matched against CCD_NAME
                     from the FITS header, case-insensitive)

Recognised keys (underscores or dashes interchangeable):
  sbt_window_patch  bool   false
  sip               int    1
  passes            int    2
  pixel_scale       float
  phcat_fwhm        float         fixed detection FWHM in px instead of the estimate
                                  from the frame (lit clouds pass for 50 px stars)
  phcat_back_size   int           SExtractor background mesh in px (pyrt: 64)
  phcat_aperture    float         fixed aperture radius in px (pyrt: sqrt(FWHM^2+1.5^2))
  phcat_noiraf      bool   false  photometry by SExtractor (MAG_APER with phcat_aperture)
                                  instead of IRAF phot
  makak             bool   false
  dophot_model      str
  dophot_catalog    str
  dophot_maglim     float
  dophot_enlarge    float
  dophot_terms      str
  dophot_idlimit    int
  dophot_max_stars  int    1000
  dophot_workers    int           pyrt-dophot --workers (default: in-process; N > 1 for N processes)
  phdb_root         str    /home/mates/phdb  ECSV output root
  phdb_date_fmt     str    %y%m   strftime of the ECSV subdirectory
  phdb_by_night     bool   false  date it by the night (UT - 12 h), not local time
  no_raw_update     bool   false  never write the WCS into the raw image (archive
                                  not writable by the pipeline user)
  png_root          str    /home/mates/png
  daily_summary_dir str           nightly mr{YYYYMMDD}.dat summaries (Makak)
  smart_dark        str
  wcs_guess_dir     str           fixed camera: last good WCS kept here is the next
                                  frame's solution, turned by the sidereal angle
  wcs_guess_keep    bool   false  an unverified refit from the guess (clouds) falls
                                  back to photometry on the guess as it is
  min_idnum         int    20     reject frames with at most this many matched stars
  phqual_rs_max     float         PHQUAL=BADFIT (photometry kept) when the fitted
                                  RS term exceeds this in absolute value
  kinseries_dir     str           real time: queue kinetic series (KINNUM >= 12) here for
                                  the progressive light curve (asarina-kinseries)
  kinseries_frames  bool   false  also queue short frames of trigger targets (SBT C1+C2,
                                  framestep: 12 bins of k frames after 12k frames)
  kinseries_max_exptime float 15  the longest such frame
  skymap_dir        str           add good frames to the sky map tiles here (asarina-skymap)
  skymap_profile    str    sbt    its tiling, bands and frame gates: sbt or makak
  stat_dir          str
  model_file        str
  ssh_key           str
  ancat_dir         str    (local sky-catalog dir for web-preview annotation)
  filter_terms_<f>  str    appended verbatim to the dophot terms (-U) when the
                           FITS FILTER is <f> (case-insensitive), e.g.
                           filter_terms_clear = #PC=-0.352,#P2C=0.077
  db_astqual        str    OK,PARTIAL  ASTQUAL values uploaded to the photometric DB
  db_phqual         str    OK          PHQUAL values uploaded (ECSVs without PHQUAL pass)
  db_max_fwhm       float              no upload above this FWHM in px (trailing, defocus)
  db_min_idnum      int    50          no upload with fewer matched stars
  gain              float              [e-/ADU] (asarina-expcalc, observe); over the GAIN
                                       of the frame, which rts2-camd does not record right
  readnoise         float              [e-] read noise of one readout
  readnoise_adu     float              [ADU] the same, as measured from darks (used
                                       when readnoise is not given: e- = gain x ADU)
  ape               float              aperture growth parameter of the magnitude error
                                       model (asarina-observe-apecalfit)

Example /etc/asarina/config:
  [C2]
  sbt_window_patch = true
  sip = 2
  passes = 3
  dophot_terms = .p5,.r5,.l
"""

import argparse
import configparser
import os
import sys
from typing import Optional

DEFAULT_CONFIG = """\
[DEFAULT]
sip = 1
passes = 2
dophot_max_stars = 1000
"""

# Cascade: system-wide first, then per-user (later entries override earlier).
SYSTEM_CONFIG_FILE = '/etc/asarina/config'
USER_CONFIG_FILE   = '~/.config/asarina/config'

# Every non-string option has to be listed here, or _coerce() leaves it as the
# string configparser read.  For a float that is a TypeError at the first
# comparison; for a bool it is worse and silent, since "false" is a non-empty
# string and therefore true.  Add new typed options here as they appear.
_BOOL_KEYS  = frozenset({'sbt_window_patch', 'makak', 'refit_zpn', 'zpn_from_camera',
                         'phdb_by_night', 'no_raw_update', 'wcs_guess_keep',
                         'phcat_noiraf', 'kinseries_frames', 'solve_hints_only'})
_INT_KEYS   = frozenset({'sip', 'passes', 'dophot_idlimit', 'dophot_max_stars', 'dophot_workers',
                         'db_min_idnum', 'phcat_back_size', 'min_idnum', 'solve_time'})
_FLOAT_KEYS = frozenset({'pixel_scale', 'phcat_fwhm', 'phcat_aperture', 'dophot_maglim', 'dophot_enlarge',
                          'gain', 'readnoise', 'readnoise_adu', 'ape', 'default_fwhm', 'zp_r', 'db_max_fwhm',
                          'phqual_rs_max', 'kinseries_max_exptime'})


def _norm(key: str) -> str:
    return key.lower().replace('-', '_')


def _read_with_includes(cp, path: str, depth: int = 0) -> None:
    """Read path into cp, its [DEFAULT] include = files first.  A missing included file is an
    error: a mode file without its camera settings would process with the built-in defaults."""
    if depth > 8:
        raise ValueError(f'asarina config: include nested too deep at {path}')
    head = configparser.ConfigParser(default_section=None, interpolation=None)
    head.read(path)
    inc = head['DEFAULT'].get('include') if 'DEFAULT' in head else None
    for p in (inc or '').split(','):
        p = p.strip()
        if not p:
            continue
        p = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.expanduser(p))
        if not os.path.exists(p):
            raise FileNotFoundError(f'asarina config {path}: include {p} does not exist')
        _read_with_includes(cp, p, depth + 1)
    cp.read(path)


def load_config(config_file: Optional[str] = None,
                camera: Optional[str] = None) -> dict:
    """Return merged config dict: built-in defaults → config file(s) → camera section.

    If config_file is given, only that file is read.
    Otherwise reads the default cascade (system → user), each overriding the previous.
    """
    # No interpolation: values are taken verbatim, e.g. phdb_date_fmt = %y/%m%d
    cp = configparser.ConfigParser(default_section=None, interpolation=None)
    cp.read_string(DEFAULT_CONFIG)

    if config_file is not None:
        path = os.path.expanduser(config_file)
        if os.path.exists(path):
            _read_with_includes(cp, path)
    else:
        for p in (SYSTEM_CONFIG_FILE, os.path.expanduser(USER_CONFIG_FILE)):
            if os.path.exists(p):
                _read_with_includes(cp, p)
    if 'DEFAULT' in cp:
        cp.remove_option('DEFAULT', 'include')

    result = {}
    if 'DEFAULT' in cp:
        result.update({_norm(k): v for k, v in cp['DEFAULT'].items()})

    if camera is not None:
        for candidate in (camera, camera.upper(), camera.lower()):
            if candidate in cp:
                result.update({_norm(k): v for k, v in cp[candidate].items()})
                break

    return _coerce(result)


def _coerce(cfg: dict) -> dict:
    out = {}
    for k, v in cfg.items():
        if k in _BOOL_KEYS:
            out[k] = str(v).lower() in ('true', '1', 'yes')
        elif k in _INT_KEYS:
            try:
                out[k] = int(v)
            except (ValueError, TypeError):
                out[k] = None
        elif k in _FLOAT_KEYS:
            try:
                out[k] = float(v)
            except (ValueError, TypeError):
                out[k] = None
        else:
            out[k] = v if v else None
    return out


def detect_camera(fits_file: str) -> Optional[str]:
    """Return CCD_NAME from the FITS header, or None on any failure."""
    try:
        from astropy.io import fits
        with fits.open(fits_file) as hdul:
            val = hdul[0].header.get('CCD_NAME')
            if val:
                return val.strip()
    except Exception:
        pass
    return None


def pre_parse(argv=None):
    """First-pass parse to extract --config/--camera and auto-detect camera from FITS.

    Returns (config_file, camera, remaining_args).
    remaining_args has --config and --camera stripped out; pass it to the
    main argparse parser.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', default=None)
    pre.add_argument('--camera', default=None)
    conf_args, remaining = pre.parse_known_args(
        argv if argv is not None else sys.argv[1:]
    )

    camera = conf_args.camera
    if camera is None:
        for arg in remaining:
            if not arg.startswith('-') and arg.lower().endswith(('.fits', '.fit')):
                camera = detect_camera(arg)
                if camera:
                    break

    return conf_args.config, camera, remaining


def filter_terms(config: dict) -> dict:
    """{filter (lower case): extra dophot terms} from the filter_terms_<f> keys."""
    return {k[len('filter_terms_'):]: v for k, v in config.items()
            if k.startswith('filter_terms_') and v}


def as_argparse_defaults(config: dict) -> dict:
    """Filter None values; return dict suitable for parser.set_defaults()."""
    return {k: v for k, v in config.items() if v is not None}
