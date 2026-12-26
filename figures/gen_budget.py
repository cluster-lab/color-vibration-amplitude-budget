"""Figure 10, observer-marginal color-vibration amplitude budgets."""
import numpy as np
from scipy.optimize import brentq
from figstyle import FS, FS_S, W, panel, finish
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from _paths import MN, load_json
from macadam_newton import ELLIPSE_XY, ellipse_radius, transform_ellipse, uv_to_xy
from accepted_model import nominal_pair, components, visibility, probability, THETA, RGB_TO_XYZ, XYZ_TO_RGB

SRGB = np.array([[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]])
BASES = [(12, "#6E6E6E", "s"), (8, "#009E73", "o"), (14, "#E69F00", "D")]
BAND = [pe.Stroke(linewidth=4.6, foreground="black"), pe.Normal()]
TITLES = {"RG": "ideal-sRGB RG direction", "S": "ideal-sRGB $S$ direction"}


def chromaticities(rgb):
    xyz = np.asarray(rgb) @ RGB_TO_XYZ.T
    return xyz[..., :2] / xyz.sum(axis=-1, keepdims=True)


def ellipse(number):
    u, v, major, minor, angle = transform_ellipse(*ELLIPSE_XY[number])
    angles = np.linspace(0, 360, 361)
    distance = 10 * np.array([ellipse_radius(t, major, minor, angle) for t in angles])
    radians = np.deg2rad(angles)
    return np.array([uv_to_xy(u + d * np.cos(t), v + d * np.sin(t))
                     for d, t in zip(distance, radians)])


def gamut_image(xlim, ylim):
    x, y = np.meshgrid(np.linspace(*xlim, 600), np.linspace(*ylim, 600))
    xyz = np.stack((x / y, np.ones_like(y), (1 - x - y) / y), axis=-1)
    rgb = xyz @ XYZ_TO_RGB.T
    inside = np.all(rgb >= -1e-6, axis=-1)
    rgb = np.maximum(rgb, 0)
    pastel = 0.22 + 0.78 * rgb / rgb.max(axis=-1, keepdims=True)
    srgb = np.where(pastel <= 0.0031308, 12.92 * pastel, 1.055 * pastel ** (1 / 2.4) - 0.055)
    return np.clip(np.dstack((srgb, inside)), 0, 1)


def budgets(components, theta):
    half = -theta[2] / np.exp(theta[5])
    segments = {}
    for number, _, _ in BASES:
        x, y = ELLIPSE_XY[number][:2]
        base_xy = np.array([x, y])
        base = XYZ_TO_RGB @ (0.4 * np.array([x / y, 1, (1 - x - y) / y]))
        assert np.all((0 <= base) & (base <= 1))
        for axis in ("RG", "S"):
            delta = nominal_pair(base, axis, 1)[0] - base
            nonzero = np.abs(delta) > 1e-14
            command_limit = np.min(np.minimum(base, 1 - base)[nonzero] / np.abs(delta[nonzero]))
            grid = np.linspace(0, command_limit, 1001)

            def margin(amplitude):
                contrast = np.asarray(amplitude)[..., None] * delta
                hpe = components(base + contrast, base - contrast)
                return visibility(hpe, theta) - half

            crossings = np.flatnonzero(margin(grid) >= 0)
            limit = command_limit
            if len(crossings):
                idx = crossings[0]
                limit = brentq(margin, grid[idx - 1], grid[idx], xtol=1e-13)
            pair = nominal_pair(base, axis, limit)
            quarter_marks = [nominal_pair(base, axis, limit * fraction) for fraction in (0.25, 0.50, 0.75)]
            endpoints = chromaticities(pair)
            rate = float(probability(components(*pair), theta))
            segments[number, axis] = {
                "center": base_xy,
                "endpoints": endpoints,
                "quarter_marks": chromaticities(quarter_marks).reshape(6, 2),
                "amplitude": float(limit),
                "probability": rate,
                "gamut_limited": not len(crossings),
            }
    return segments


def xy_limits(segments):
    points = np.concatenate([seg["endpoints"] for seg in segments.values()])
    return tuple(zip(points.min(axis=0) - 0.03, points.max(axis=0) + 0.03))


def draw_pair(axes, segments, xlim, ylim, background):
    for ax, axis, tag in zip(axes, ("RG", "S"), ("(a)", "(b)")):
        ax.imshow(background, origin="lower", extent=[*xlim, *ylim], zorder=0, interpolation="bilinear")
        for tick in np.arange(0, 1.01, 0.1):
            if xlim[0] < tick < xlim[1]:
                ax.axvline(tick, color="0.35", lw=0.4, ls=":", alpha=0.5, zorder=1)
            if ylim[0] < tick < ylim[1]:
                ax.axhline(tick, color="0.35", lw=0.4, ls=":", alpha=0.5, zorder=1)
        ax.add_patch(Polygon(SRGB, closed=True, fill=False, ec="0.35", lw=0.8, zorder=2))
        for number, color, marker in BASES:
            segment = segments[number, axis]
            ends = segment["endpoints"]
            first, second = ends
            ax.axline(first, second, color="0.62", lw=0.8, zorder=3)
            ax.plot(*ends.T, color=color, lw=3.2, solid_capstyle="butt", zorder=5, path_effects=BAND)
            ax.plot(*segment["quarter_marks"].T, ls="none", marker="o", ms=3.4, mfc="none", mec="white", mew=1, zorder=6)
            ax.plot(*ellipse(number).T, color="black", lw=0.7, zorder=6)
            ax.plot(*segment["center"], marker=marker, ms=4.2, color=color, mec="black", mew=0.5, zorder=7)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="CIE 1931 $x$", ylabel="CIE 1931 $y$")
        ax.set_title(TITLES[axis], fontsize=FS, loc="right", pad=8)
        panel(ax, tag)


def legend(fig, anchor):
    handles = [Line2D([], [], color=color, lw=2, marker=marker, ms=4.2, mec="black",
                      mew=0.5, label=f"E{number}") for number, color, marker in BASES]
    handles += [Line2D([], [], color="0.62", lw=0.8, label="the same axis, extended"),
                Line2D([], [], color="0.45", marker="o", ms=3, mfc="none", mec="0.45",
                       mew=0.9, lw=0, label="quarters of the amplitude"),
                Line2D([], [], color="black", lw=0.7, label="MacAdam ellipse, $r=10$")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=anchor, ncol=3, fontsize=FS_S,
               frameon=False, handlelength=2.2, columnspacing=1.6, handletextpad=0.6)


def main():
    segments = budgets(components, THETA)
    expected = load_json("accepted_budgets.json")["geometry_claims"]["Fig10"]
    for (number, axis), seg in segments.items():
        row = expected[f"E{number}_{axis}"]
        np.testing.assert_allclose(seg["amplitude"], row["amplitude"], atol=1e-9, rtol=0)
        assert seg["gamut_limited"] == row["gamut_limited"]
    xlim, ylim = xy_limits(segments)
    fig, axes = plt.subplots(1, 2, figsize=(W, W * .482), gridspec_kw={"wspace": .26})
    draw_pair(axes, segments, xlim, ylim, gamut_image(xlim, ylim))
    legend(fig, (.5, -.17))
    finish(fig, "fig_budget")


if __name__ == "__main__":
    main()
