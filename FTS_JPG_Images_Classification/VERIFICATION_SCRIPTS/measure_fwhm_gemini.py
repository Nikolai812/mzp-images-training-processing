#!/usr/bin/env python3
"""Measure star/source FWHM from a FITS (.fts/.fits) image."""

import argparse
import numpy as np
from scipy.ndimage import maximum_filter, median_filter
from scipy.optimize import curve_fit


def read_fits_image(filepath: str):
    with open(filepath, "rb") as f:
        raw = f.read()

    idx = 0
    cards = []
    while idx + 80 <= len(raw):
        card = raw[idx : idx + 80].decode("ascii", errors="ignore")
        cards.append(card)
        idx += 80
        if card[:8].strip() == "END":
            break

    data_offset = ((idx + 2879) // 2880) * 2880

    meta = {
        "BITPIX": None,
        "NAXIS1": None,
        "NAXIS2": None,
        "BZERO": 0.0,
        "BSCALE": 1.0,
        "XPIXSZ": None,  # microns
    }

    for card in cards:
        if "=" not in card:
            continue
        key = card[:8].strip()
        val_str = card[10:].split("/")[0].strip().strip("'")
        if key in ("BITPIX", "NAXIS1", "NAXIS2"):
            meta[key] = int(val_str)
        elif key in ("BZERO", "BSCALE", "XPIXSZ"):
            try:
                meta[key] = float(val_str)
            except ValueError:
                pass

    dtype_map = {
        8: np.dtype(">u1"),
        16: np.dtype(">i2"),
        32: np.dtype(">i4"),
        -32: np.dtype(">f4"),
        -64: np.dtype(">f8"),
    }
    bitpix = meta["BITPIX"]
    if bitpix not in dtype_map:
        raise ValueError(f"Unsupported BITPIX: {bitpix}")

    n1, n2 = meta["NAXIS1"], meta["NAXIS2"]
    npix = n1 * n2
    arr = np.frombuffer(raw, dtype=dtype_map[bitpix], count=npix, offset=data_offset)
    data = arr.reshape((n2, n1)).astype(np.float64)
    data = data * meta["BSCALE"] + meta["BZERO"]
    return data, meta


def gaussian_2d(xy, amp, x0, y0, sx, sy, theta, offset):
    x, y = xy
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    a = (cos_t**2) / (2.0 * sx**2) + (sin_t**2) / (2.0 * sy**2)
    b = -(np.sin(2.0 * theta)) / (4.0 * sx**2) + (np.sin(2.0 * theta)) / (4.0 * sy**2)
    c = (sin_t**2) / (2.0 * sx**2) + (cos_t**2) / (2.0 * sy**2)
    g = offset + amp * np.exp(-(a * (x - x0) ** 2 + 2.0 * b * (x - x0) * (y - y0) + c * (y - y0) ** 2))
    return g.ravel()


def reconstruct_intensity(data: np.ndarray, polar_2x2: bool = True, hot_spike_thresh: float = 500.0):
    if not polar_2x2:
        med3 = median_filter(data, size=3)
        clean = np.where((data - med3) > hot_spike_thresh, med3, data)
        return clean, 1.0

    # Sum 2x2 polarization channels and scale by 0.5 to keep ADU levels comparable
    chans = []
    for dy in range(2):
        for dx in range(2):
            sub = data[dy::2, dx::2]
            med3 = median_filter(sub, size=3)
            clean = np.where((sub - med3) > hot_spike_thresh, med3, sub)
            chans.append(clean)
    intensity = 0.5 * (chans[0] + chans[1] + chans[2] + chans[3])
    return intensity, 2.0  # 1 superpixel = 2 raw pixels


def measure_fwhm(
    filepath: str,
    polar_2x2: bool = True,
    sigma_thresh: float = 15.0,
    sat_limit: float = 120000.0,
    box_radius: int = 7,
    focal_length_mm: float | None = None,
):
    data, meta = read_fits_image(filepath)
    img, scale_to_raw = reconstruct_intensity(data, polar_2x2=polar_2x2)

    med = np.median(img)
    mad = np.median(np.abs(img - med))
    sky_std = 1.4826 * mad if mad > 0 else np.std(img)

    peak_filter_size = 11 if polar_2x2 else 15
    margin = box_radius + 8
    local_max = (img == maximum_filter(img, size=peak_filter_size)) & (img > med + sigma_thresh * sky_std)
    ys, xs = np.where(local_max)

    valid_pos = (
        (xs > margin) & (xs < img.shape[1] - margin) & (ys > margin) & (ys < img.shape[0] - margin)
    )
    xs, ys = xs[valid_pos], ys[valid_pos]
    peaks = img[ys, xs]
    order = np.argsort(peaks)[::-1]

    yg, xg = np.mgrid[-box_radius : box_radius + 1, -box_radius : box_radius + 1]
    fwhm_raw_list = []
    ellip_list = []

    for idx in order[:150]:
        x0, y0, pk = int(xs[idx]), int(ys[idx]), float(peaks[idx])
        if pk >= sat_limit:
            continue

        cutout = img[y0 - box_radius : y0 + box_radius + 1, x0 - box_radius : x0 + box_radius + 1]
        p0 = [max(pk - med, 10.0), 0.0, 0.0, 1.5, 1.5, 0.0, med]
        bounds = (
            [0.0, -3.0, -3.0, 0.3, 0.3, -np.pi, med - 10.0 * sky_std],
            [sat_limit * 1.5, 3.0, 3.0, 10.0, 10.0, np.pi, med + 10.0 * sky_std],
        )

        try:
            popt, _ = curve_fit(gaussian_2d, (xg, yg), cutout.ravel(), p0=p0, bounds=bounds, maxfev=3000)
            amp, _, _, sx, sy, _, _ = popt
            fx = scale_to_raw * 2.354820045 * sx
            fy = scale_to_raw * 2.354820045 * sy
            fmean = np.sqrt(fx * fy)
            ellip = 1.0 - min(fx, fy) / max(fx, fy)

            if 1.5 < min(fx, fy) and max(fx, fy) < 25.0 and amp > 10.0 * sky_std:
                fwhm_raw_list.append(fmean)
                ellip_list.append(ellip)
        except Exception:
            continue

    print(f"File: {filepath}")
    print(f"Sky median: {med:.1f} | Sky 1-sigma: {sky_std:.1f} | Fitted sources: {len(fwhm_raw_list)}")

    if not fwhm_raw_list:
        print("FWHM: Could not measure (no valid unsaturated sources above threshold).")
        return

    med_fwhm_px = float(np.median(fwhm_raw_list))
    iqr_25, iqr_75 = np.percentile(fwhm_raw_list, [25, 75])
    med_ellip = float(np.median(ellip_list))

    print(f"Median FWHM: {med_fwhm_px:.2f} raw px (IQR: {iqr_25:.2f} - {iqr_75:.2f} px)")
    print(f"Median Ellipticity: {med_ellip:.3f}")

    pix_um = meta.get("XPIXSZ")
    if focal_length_mm and pix_um:
        # Plate scale in arcsec/pixel = 206.265 * pixel_size_um / focal_length_mm
        arcsec_per_px = 206.264806 * pix_um / focal_length_mm
        print(f"Plate scale: {arcsec_per_px:.3f}\"/px -> Median FWHM: {med_fwhm_px * arcsec_per_px:.2f}\"")


def main():
    parser = argparse.ArgumentParser(description="Measure FWHM of a FITS image.")
    parser.add_argument("fits_file", help="Path to .fts or .fits file")
    parser.add_argument("--no-polar-2x2", action="store_true", help="Disable 2x2 polarization superpixel summing")
    parser.add_argument("--sigma", type=float, default=15.0, help="Peak detection threshold in sky sigma (default: 15)")
    parser.add_argument("--sat-limit", type=float, default=120000.0, help="Saturation cutoff in working ADU")
    parser.add_argument("--focal-length", type=float, default=None, help="Telescope focal length in mm (for arcseconds)")
    args = parser.parse_args()

    measure_fwhm(
        filepath=args.fits_file,
        polar_2x2=not args.no_polar_2x2,
        sigma_thresh=args.sigma,
        sat_limit=args.sat_limit,
        focal_length_mm=args.focal_length,
    )


if __name__ == "__main__":
    main()