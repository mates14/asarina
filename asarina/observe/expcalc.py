#!/usr/bin/env python3
"""
Exposure time calculator based on empirical calibration data.

Two modes:
1. Reference image: --refimg <ecsv-file> (extracts conditions from real observation)
2. 1s normalized: --magzero <val> --sky <val> (uses pre-calculated 1s values)

Usage examples:
asarina-expcalc 18.5 --refimg reference.ecsv --snr 10        # camera from its CCD_NAME
asarina-expcalc 18.5 --refimg reference.ecsv 2.0 --snr 10    # override FWHM
asarina-expcalc 18.5 --refimg reference.ecsv --gain 1.9 --rnoise-adu 4.5 --snr 10
asarina-expcalc 18.5 2.1 --camera C0 --magzero 30.2 --sky 5.5 --snr 10

Gain and read noise are per camera: --gain/--rnoise/--rnoise-adu, else the
camera's section of the asarina config (gain, readnoise or readnoise_adu, ape),
else GAIN/RDNOISE of the reference header.  The background noise of the
reference is split into read noise and the rest, which scales with exposure
time (sky + dark current shot noise); master dark and flat noise are neglected
(fine for masters of many frames).

Fitted parameter: ape = 6.146 ± 0.002
RMS residual: 0.047 in log(magerror) (~5% accuracy)
"""

import numpy as np
from scipy.optimize import fsolve
import argparse
from astropy.table import Table

# Fitted parameters
# Defaults: the D50 Andor iXon (camera C0); other cameras need their own, see camera_noise()
APE = 6.146      # Fitted transition parameter
GAIN = 0.81      # CCD gain  
ZERO = 10        # Zero offset
RN = 8.0         # Effective readout noise (electrons)
# The empirical constants of log_magerror (ZERO, the -2) were fitted on D50 frames
# at this gain: the star enters in electrons relative to it, mag - 2.5 log10(gain/GAIN_FIT).
# Without this the model is right only at 0.81 (at gain 2 it doubled the background-limited
# error, which in ADU does not depend on the gain, and raised the photon-limited one).
GAIN_FIT = 0.81

def sbl(A, B, N, x):
    """Smooth transition function between photon and background noise regimes."""
    return A*x + (B-A)*(abs(N)*np.sqrt(1.0 + x*x/(N*N)) + x)/2.0

def break_magnitude(bgsigma, fwhm):
    """Calculate transition magnitude where photon noise equals background noise."""
    return -2.5*np.log10(APE * np.pi/4 * fwhm*fwhm * (bgsigma*GAIN)**2) + ZERO

def log_magerror(magnitude, bgsigma, fwhm):
    """Predict log10(magnitude error) for given magnitude, background, and seeing (at GAIN)."""
    magnitude = magnitude - 2.5*np.log10(GAIN/GAIN_FIT)
    break_mag = break_magnitude(bgsigma, fwhm)
    return sbl(0.2, 0.4, 2.5, magnitude - break_mag) + 0.2*break_mag - 2

def sky_brightness_from_bgsigma(bgsigma_ref, exptime_ref):
    """bgsigma [ADU] + exptime [s] → sky brightness [e-/s/pixel]."""
    return max((GAIN**2 * bgsigma_ref**2 - RN**2) / exptime_ref, 0.0)

def bgsigma_from_sky_brightness(sky_brightness, exptime):
    """sky brightness [e-/s/pixel] + exptime [s] → bgsigma [ADU]."""
    return np.sqrt((sky_brightness * exptime + RN**2) / GAIN**2)

def read_reference_image(refimg_path):
    """Header of a reference ECSV catalogue: the conditions and the camera.

    Returns a dict with EXPTIME, BGSIGMA, MAGZERO, FWHM (all required) and
    CCD_NAME, GAIN, RDNOISE (None when absent).
    """
    try:
        header = Table.read(refimg_path, format='ascii.ecsv').meta
    except UnicodeDecodeError:
        raise ValueError(f"{refimg_path} appears to be a binary FITS image; --refimg expects an ECSV catalogue file (e.g. *-dft.ecsv)")
    except Exception as e:
        raise ValueError(f"Error reading reference catalogue {refimg_path}: {e}")

    ref = {k: header.get(k) for k in ('EXPTIME', 'BGSIGMA', 'MAGZERO', 'FWHM', 'CCD_NAME', 'GAIN', 'RDNOISE')}
    missing = [k for k in ('EXPTIME', 'BGSIGMA', 'MAGZERO', 'FWHM') if ref[k] is None]
    if missing:
        raise ValueError(f"{refimg_path}: missing required header keywords: {', '.join(missing)}")
    if ref['CCD_NAME'] is not None:
        ref['CCD_NAME'] = str(ref['CCD_NAME']).strip()
    return ref


def camera_noise(config, header=None):
    """(gain [e-/ADU], read noise [e-], {key: source}) from a camera's config and a frame header.

    The config wins over the header: rts2-camd does not record the real values yet
    (SBT frames carry GAIN = 1.6 whatever it is).  The read noise may be configured
    in electrons (readnoise) or in ADU (readnoise_adu, as asarina measures it from
    darks; electrons = gain x ADU).  None where nothing gives the value.
    """
    header = header or {}
    src = {}
    gain = config.get('gain')
    src['gain'] = 'config'
    if gain is None and header.get('GAIN') is not None:
        gain, src['gain'] = float(header['GAIN']), 'header GAIN'
    if gain is None:
        src['gain'] = None
    rn = config.get('readnoise')
    src['readnoise'] = 'config readnoise'
    if rn is None and config.get('readnoise_adu') is not None and gain is not None:
        rn, src['readnoise'] = gain * config['readnoise_adu'], 'config readnoise_adu x gain'
    if rn is None and header.get('RDNOISE') is not None:
        rn, src['readnoise'] = float(header['RDNOISE']), 'header RDNOISE'
    if rn is None:
        src['readnoise'] = None
    return gain, rn, src

def calculate_exptime(target_magnitude, target_magerror, fwhm, magzero_1s, sky_1s):
    """
    Calculate required exposure time.
    
    Parameters:
    -----------
    target_magnitude : float
        Target object magnitude (catalog/measured)
    target_magerror : float
        Required magnitude error (not log10!)
    fwhm : float
        Seeing FWHM (pixels)
    magzero_1s : float
        Magnitude zeropoint normalized to 1 second exposure
    sky_1s : float
        Sky brightness in photons/s/pixel
        
    Returns:
    --------
    exptime : float
        Required exposure time (seconds)
    """
    target_log_magerror = np.log10(target_magerror)
    
    def equation(log_exptime):
        exptime_new = 10**log_exptime
        
        # Calculate background noise for this exposure time
        bgsigma_new = bgsigma_from_sky_brightness(sky_1s, exptime_new)
        
        # Zeropoint for new exposure time
        magzero_new = magzero_1s + 2.5*log_exptime
        
        # Convert target magnitude to magnitude without zeropoint
        mag_relative_to_zero = target_magnitude - magzero_new
        
        predicted_log_magerror = log_magerror(mag_relative_to_zero, bgsigma_new, fwhm)
        return predicted_log_magerror - target_log_magerror
    
    try:
        log_exptime_solution = fsolve(equation, np.log10(300))[0]  # Start at 300s
        return 10**log_exptime_solution
    except:
        return np.nan

def predict_performance(target_magnitude, exptime, fwhm, magzero_1s, sky_1s):
    """Predict magnitude error for given exposure time and conditions."""
    bgsigma_new = bgsigma_from_sky_brightness(sky_1s, exptime)
    magzero_new = magzero_1s + 2.5*np.log10(exptime)
    
    mag_relative_to_zero = target_magnitude - magzero_new
    predicted_log_magerror = log_magerror(mag_relative_to_zero, bgsigma_new, fwhm)
    predicted_magerror = 10**predicted_log_magerror
    predicted_snr = magerror_to_snr(predicted_magerror)
    
    return predicted_magerror, predicted_snr

def snr_to_magerror(snr):
    """Convert SNR to magnitude error: magerr = 1/(SNR * ln(10)/2.5)"""
    return 1.0 / (snr * np.log(10) / 2.5)

def magerror_to_snr(magerror):
    """Convert magnitude error to SNR."""
    return 1.0 / (magerror * np.log(10) / 2.5)

def main():
    from asarina.config import load_config

    parser = argparse.ArgumentParser(
        description='Calculate exposure time for target photometry',
        epilog='Gain, read noise and APE: the command line, else the [CAMERA] section of '
               '/etc/asarina/config (~/.config/asarina/config), else the reference header. '
               'CAMERA: --camera, else CCD_NAME of --refimg.')
    parser.add_argument('magnitude', type=float, help='Target object magnitude (catalog/measured)')
    parser.add_argument('fwhm', type=float, nargs='?', help='Seeing FWHM (pixels), optional with --refimg')

    # Input mode selection
    parser.add_argument('--refimg', type=str, help='Reference ECSV catalogue file (e.g. *-dft.ecsv), NOT a FITS image')
    parser.add_argument('--magzero', type=float, help='Magnitude zeropoint for 1s exposure')
    parser.add_argument('--sky', type=float, help='Sky brightness (photons/s/pixel)')

    # Camera
    parser.add_argument('--camera', help='config section to take gain/readnoise/ape from (default: CCD_NAME of --refimg)')
    parser.add_argument('--config', help='read only this config file')
    parser.add_argument('--gain', type=float, help='gain [e-/ADU]')
    rn_group = parser.add_mutually_exclusive_group()
    rn_group.add_argument('--rnoise', type=float, help='read noise [e-]')
    rn_group.add_argument('--rnoise-adu', type=float, help='read noise [ADU]')
    parser.add_argument('--ape', type=float, help=f'aperture growth parameter (default {APE}, fitted on D50)')

    # Target specification
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument('--magerror', type=float, help='Target magnitude error')
    target_group.add_argument('--snr', type=float, help='Target SNR')

    args = parser.parse_args()

    # Validate input combinations
    if args.refimg and (args.magzero is not None or args.sky is not None):
        parser.error("Cannot use --refimg with --magzero or --sky")
    if not args.refimg and (args.magzero is None or args.sky is None):
        parser.error("Must provide either --refimg OR both --magzero and --sky")
    if not args.refimg and args.fwhm is None:
        parser.error("FWHM is required when using --magzero and --sky")

    ref = read_reference_image(args.refimg) if args.refimg else {}
    camera = args.camera or ref.get('CCD_NAME')
    config = load_config(config_file=args.config, camera=camera) if camera else {}
    # the command line over the config
    for key, val in (('gain', args.gain), ('readnoise', args.rnoise),
                     ('readnoise_adu', args.rnoise_adu), ('ape', args.ape)):
        if val is not None:
            config[key] = val
    if args.rnoise_adu is not None:
        config['readnoise'] = None
    gain, rn, src = camera_noise(config, ref)
    if gain is None:
        parser.error(f"no gain for camera {camera}: give --gain, or gain in its config section")
    if rn is None:
        parser.error(f"no read noise for camera {camera}: give --rnoise/--rnoise-adu, "
                     f"or readnoise/readnoise_adu in its config section")
    if args.gain is not None:
        src['gain'] = 'command line'
    if args.rnoise is not None:
        src['readnoise'] = 'command line'
    elif args.rnoise_adu is not None:
        src['readnoise'] = 'command line ADU x gain'
    ape = config.get('ape')
    ape_src = 'command line' if args.ape is not None else 'config'
    if ape is None:
        ape, ape_src = APE, 'built-in (D50)'
    calc = ExposureCalculator(gain=gain, readnoise=rn, ape=ape)

    print(f"Camera {camera or '(none)'}: gain={gain:.3f} e-/ADU ({src['gain']}), "
          f"read noise={rn:.2f} e- ({src['readnoise']}), APE={ape:.3f} ({ape_src})")
    if (ref.get('GAIN') is not None and src['gain'] != 'header GAIN'
            and abs(float(ref['GAIN']) - gain) > 0.01 * gain):
        print(f"  note: the reference header says GAIN={float(ref['GAIN']):.3f}")

    # Extract reference conditions
    if args.refimg:
        exptime_ref, bgsigma_ref = ref['EXPTIME'], ref['BGSIGMA']
        magzero_ref, fwhm_ref = ref['MAGZERO'], ref['FWHM']
        sky_1s = calc.sky_brightness_from_bgsigma(bgsigma_ref, exptime_ref)
        magzero_1s = magzero_ref - 2.5*np.log10(exptime_ref)
        print(f"Reference image: {args.refimg}")
        print(f"  Original: {exptime_ref}s, σ_bg={bgsigma_ref:.1f}, magzero={magzero_ref:.2f}, FWHM={fwhm_ref:.1f}px")
        print(f"  1s normalized: magzero={magzero_1s:.2f}, sky={sky_1s:.1f} e-/s/px (sky + dark current)")
        if gain**2 * bgsigma_ref**2 < rn**2:
            print(f"  warning: σ_bg={bgsigma_ref:.1f} ADU = {gain*bgsigma_ref:.1f} e- is below the read noise; "
                  f"gain or read noise is wrong")

        # Use FWHM from command line if provided, otherwise use reference FWHM
        if args.fwhm is not None:
            fwhm = args.fwhm
            if abs(fwhm - fwhm_ref) > 0.1:  # Only note if significantly different
                print(f"  Using command line FWHM={fwhm:.1f}px (differs from reference {fwhm_ref:.1f}px)")
        else:
            fwhm = fwhm_ref
            print(f"  Using reference FWHM={fwhm:.1f}px")
    else:
        magzero_1s = args.magzero
        sky_1s = args.sky
        fwhm = args.fwhm
        print(f"1s normalized conditions: magzero={magzero_1s:.2f}, sky={sky_1s:.1f} e-/s/px, FWHM={fwhm:.1f}px")

    # Determine target
    if args.snr:
        target_magerror = snr_to_magerror(args.snr)
        print(f"Target SNR {args.snr} corresponds to magnitude error {target_magerror:.4f}")
    else:
        target_magerror = args.magerror
        print(f"Target magnitude error: {target_magerror:.4f}")

    # Calculate required exposure time
    # the original calculation needs the old zeropoint definition z-10
    exptime = calc.calculate_exptime(args.magnitude, target_magerror, fwhm, magzero_1s - 10.0, sky_1s)

    print(f"\nTarget magnitude: {args.magnitude:.2f}")
    print(f"Required exposure time: {exptime:.1f} seconds")

    # Verification (again old definition of magzero)
    pred_magerror, pred_snr = calc.predict_performance(args.magnitude, exptime, fwhm, magzero_1s - 10, sky_1s)

    print(f"\nVerification:")
    print(f"Predicted mag error: {pred_magerror:.4f}")
    print(f"Predicted SNR: {pred_snr:.1f}")

    # Show final observing conditions
    final_magzero = magzero_1s + 2.5*np.log10(exptime)
    final_bgsigma = calc.bgsigma_from_sky_brightness(sky_1s, exptime)
    print(f"Final conditions: magzero={final_magzero:.2f}, bgsigma={final_bgsigma:.1f}")

class ExposureCalculator:
    """
    Exposure time calculator with per-instance telescope parameters.

    Use this when working with multiple cameras that have different GAIN, RN,
    or APE values.  The module-level functions use the hardcoded constants
    above (D50/C0 defaults); this class lets you override them per telescope.

    Parameters
    ----------
    gain      : CCD gain [e-/ADU]
    readnoise : effective readout noise [electrons RMS]
    ape       : aperture growth curve parameter (fitted from photon noise data)
    """

    def __init__(self, gain: float = GAIN, readnoise: float = RN, ape: float = APE):
        self.gain      = gain
        self.readnoise = readnoise
        self.ape       = ape

    def bgsigma_from_sky_brightness(self, sky_brightness: float, exptime: float) -> float:
        """sky_brightness [e-/s/px] → bgsigma [ADU]."""
        return np.sqrt((sky_brightness * exptime + self.readnoise**2) / self.gain**2)

    def sky_brightness_from_bgsigma(self, bgsigma_ref: float, exptime_ref: float) -> float:
        """bgsigma [ADU] → sky_brightness [e-/s/px]."""
        return max((self.gain**2 * bgsigma_ref**2 - self.readnoise**2) / exptime_ref, 0.0)

    def sky_1s_from_bgnoise(self, bgnoise_1s: float) -> float:
        """bgnoise_1s [ADU/sqrt(s)] → sky_1s [e-/s/px], sky-limited approximation."""
        return self.gain**2 * bgnoise_1s**2

    def _break_magnitude(self, bgsigma: float, fwhm: float) -> float:
        return -2.5 * np.log10(self.ape * np.pi / 4 * fwhm**2 * (bgsigma * self.gain)**2) + ZERO

    def _log_magerror(self, magnitude: float, bgsigma: float, fwhm: float) -> float:
        magnitude = magnitude - 2.5 * np.log10(self.gain / GAIN_FIT)
        bm = self._break_magnitude(bgsigma, fwhm)
        return sbl(0.2, 0.4, 2.5, magnitude - bm) + 0.2 * bm - 2

    def calculate_exptime(self, target_magnitude: float, target_magerror: float,
                          fwhm: float, magzero_1s: float, sky_1s: float) -> float:
        """Required exposure time (seconds); magzero_1s is already zp_1s − 10."""
        target_log_magerror = np.log10(target_magerror)

        def equation(log_exptime):
            t = 10 ** log_exptime
            bgsigma = self.bgsigma_from_sky_brightness(sky_1s, t)
            magzero = magzero_1s + 2.5 * log_exptime
            mag_rel = target_magnitude - magzero
            return self._log_magerror(mag_rel, bgsigma, fwhm) - target_log_magerror

        try:
            return float(10 ** fsolve(equation, np.log10(300))[0])
        except Exception:
            return np.nan

    def predict_performance(self, target_magnitude: float, exptime: float,
                            fwhm: float, magzero_1s: float, sky_1s: float):
        """Return (magerror, snr) for the given exposure."""
        bgsigma  = self.bgsigma_from_sky_brightness(sky_1s, exptime)
        magzero  = magzero_1s + 2.5 * np.log10(exptime)
        mag_rel  = target_magnitude - magzero
        log_magerr = self._log_magerror(mag_rel, bgsigma, fwhm)
        magerr   = 10 ** log_magerr
        snr      = magerror_to_snr(magerr)
        return magerr, snr


if __name__ == '__main__':
    main()

# Example usage:
# python exposure_calculator.py 18.5 --refimg reference.ecsv --snr 10
# python exposure_calculator.py 18.5 2.1 --magzero 30.2 --sky 5.5 --snr 10
