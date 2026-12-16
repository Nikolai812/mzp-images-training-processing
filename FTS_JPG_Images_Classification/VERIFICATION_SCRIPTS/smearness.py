
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy import ndimage


def measure_edge_smear(
    filename,
    threshold_sigma=2.5,
    min_pixels=30,
    num_angles=360,
):
    """
    Measure the edge transition width of the brightest
    detected astronomical object.

    Returns:
        Dictionary containing edge width statistics.
        Widths are expressed in pixels.
    """

    # --------------------------------------------------
    # 1. Load image
    # --------------------------------------------------

    data = np.asarray(fits.getdata(filename), dtype=np.float64)

    # Replace invalid pixels
    valid = np.isfinite(data)

    if not np.any(valid):
        raise ValueError("Image contains no valid pixels")

    background, median, noise = sigma_clipped_stats(
        data[valid],
        sigma=3.0,
        maxiters=5,
    )

    print(f"\nImage: {os.path.basename(filename)}")
    print(f"Background: {background:.2f}")
    print(f"Background noise: {noise:.2f}")

    if noise <= 0:
        raise ValueError("Invalid background noise estimate")

    # --------------------------------------------------
    # 2. Detect objects
    # --------------------------------------------------

    threshold = background + threshold_sigma * noise

    binary = valid & (data > threshold)

    # Label connected components
    labels, num_labels = ndimage.label(binary)

    if num_labels == 0:
        raise ValueError("No astronomical objects detected")

    # Integrated flux of each object
    areas = np.bincount(labels.ravel())
    fluxes = np.bincount(
        labels.ravel(),
        weights=np.maximum(data - background, 0).ravel(),
    )

    candidates = np.where(areas >= min_pixels)[0]
    candidates = candidates[candidates != 0]

    if len(candidates) == 0:
        raise ValueError("No sufficiently large objects detected")

    # Select the object with the greatest integrated flux
    object_id = candidates[np.argmax(fluxes[candidates])]

    mask = labels == object_id

    print(f"Detected objects: {num_labels}")
    print(f"Selected object area: {areas[object_id]} pixels")
    print(f"Selected object integrated flux: {fluxes[object_id]:.2f}")

    # --------------------------------------------------
    # 3. Calculate brightness-weighted centroid
    # --------------------------------------------------

    yy, xx = np.indices(data.shape)

    weights = np.where(
        mask,
        np.maximum(data - background, 0),
        0,
    )

    total_weight = weights.sum()

    cx = np.sum(xx * weights) / total_weight
    cy = np.sum(yy * weights) / total_weight

    print(f"Object center: x={cx:.2f}, y={cy:.2f}")

    # --------------------------------------------------
    # 4. Measure edge transition along radial directions
    # --------------------------------------------------

    angles = np.linspace(
        0,
        2 * np.pi,
        num_angles,
        endpoint=False,
    )

    step = 0.25

    max_radius = min(
        cx,
        cy,
        data.shape[1] - 1 - cx,
        data.shape[0] - 1 - cy,
    )

    radii = np.arange(0, max_radius, step)

    edge_widths = []
    edge_points = []

    for angle in angles:

        x = cx + radii * np.cos(angle)
        y = cy + radii * np.sin(angle)

        # Sample the segmentation mask along the ray
        inside = ndimage.map_coordinates(
            mask.astype(float),
            [y, x],
            order=0,
            mode="constant",
            cval=0,
        ) > 0.5

        indices = np.where(inside)[0]

        if len(indices) == 0:
            continue

        # Last point belonging to the detected object
        edge_index = indices[-1]
        edge_radius = radii[edge_index]

        if edge_radius < 15:
            continue

        # Sample image brightness along the ray
        profile = ndimage.map_coordinates(
            data,
            [y, x],
            order=1,
            mode="nearest",
        )

        # Estimate local object brightness and background
        inner = (
            (radii >= edge_radius - 10)
            & (radii <= edge_radius - 4)
        )

        outer = (
            (radii >= edge_radius + 5)
            & (radii <= edge_radius + 12)
        )

        if inner.sum() < 5 or outer.sum() < 5:
            continue

        inner_level = np.median(profile[inner])
        outer_level = np.median(profile[outer])

        contrast = inner_level - outer_level

        if contrast <= 2 * noise:
            continue

        # Normalize brightness:
        # 1 = interior, 0 = background
        normalized = (profile - outer_level) / contrast

        # Find the 90% and 10% crossings
        crossings = {}

        for level in (0.9, 0.1):

            # Only consider crossings close to the boundary
            search = np.where(
                (radii[:-1] >= edge_radius - 10)
                & (radii[:-1] <= edge_radius + 15)
                & (normalized[:-1] >= level)
                & (normalized[1:] < level)
            )[0]

            if len(search) == 0:
                break

            # Select crossing closest to the detected boundary
            i = search[np.argmin(
                np.abs(radii[search] - edge_radius)
            )]

            # Linear interpolation
            y0 = normalized[i]
            y1 = normalized[i + 1]

            if y0 == y1:
                break

            crossing = radii[i] + (
                (level - y0)
                * (radii[i + 1] - radii[i])
                / (y1 - y0)
            )

            crossings[level] = crossing

        if len(crossings) != 2:
            continue

        width = crossings[0.1] - crossings[0.9]

        if width <= 0:
            continue

        edge_widths.append(width)

        edge_points.append((
            cx + edge_radius * np.cos(angle),
            cy + edge_radius * np.sin(angle),
        ))

    edge_widths = np.asarray(edge_widths)
    edge_points = np.asarray(edge_points)

    if len(edge_widths) < 10:
        raise ValueError(
            "Not enough valid edge measurements. "
            "Try adjusting threshold_sigma."
        )

    # --------------------------------------------------
    # 5. Calculate statistics
    # --------------------------------------------------

    results = {
        "filename": filename,
        "num_measurements": len(edge_widths),
        "median_width": np.median(edge_widths),
        "mean_width": np.mean(edge_widths),
        "std_width": np.std(edge_widths),
        "p90_width": np.percentile(edge_widths, 90),
        "min_width": np.min(edge_widths),
        "max_width": np.max(edge_widths),
    }

    print("\nEdge transition measurements:")
    print(f"Number of directions: {results['num_measurements']}")
    print(f"Median width: {results['median_width']:.2f} pixels")
    print(f"Mean width:   {results['mean_width']:.2f} pixels")
    print(f"Std width:    {results['std_width']:.2f} pixels")
    print(f"90th percentile: {results['p90_width']:.2f} pixels")

    # --------------------------------------------------
    # 6. Diagnostic plots
    # --------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Display image and selected object boundary
    vmin = np.nanpercentile(data[valid], 1)
    vmax = np.nanpercentile(data[valid], 99.8)

    axes[0].imshow(
        data,
        origin="lower",
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )

    if len(edge_points):
        axes[0].scatter(
            edge_points[:, 0],
            edge_points[:, 1],
            s=3,
            c="red",
            label="Measured edge",
        )

    axes[0].plot(cx, cy, "b+", markersize=12)

    axes[0].set_title("Selected object and measured edge")
    axes[0].legend()

    # Edge width distribution
    axes[1].hist(
        edge_widths,
        bins=30,
        edgecolor="black",
    )

    axes[1].axvline(
        results["median_width"],
        color="red",
        linestyle="--",
        label="Median",
    )

    axes[1].set_xlabel("90%-10% transition width (pixels)")
    axes[1].set_ylabel("Number of directions")
    axes[1].set_title("Edge transition width distribution")
    axes[1].legend()

    plt.tight_layout()

    output_plot = os.path.splitext(filename)[0] + "_edge_smear.png"

    plt.savefig(output_plot, dpi=150)
    plt.close()

    print(f"\nDiagnostic plot saved: {output_plot}")

    return results


# ------------------------------------------------------
# Main
# ------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Measure astronomical object edge smearing"
    )

    parser.add_argument(
        "files",
        nargs="+",
        help="Input FTS/FITS image files",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=2.5,
        help="Detection threshold in background sigma",
    )

    args = parser.parse_args()

    all_results = []

    for filename in args.files:

        result = measure_edge_smear(
            filename,
            threshold_sigma=args.threshold,
        )

        all_results.append(result)

    # Compare images
    if len(all_results) > 1:

        print("\n" + "=" * 60)
        print("COMPARISON")
        print("=" * 60)

        for result in all_results:
            print(
                f"{os.path.basename(result['filename'])}: "
                f"median edge width = "
                f"{result['median_width']:.2f} pixels"
            )
