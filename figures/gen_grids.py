"""Figures 6 and 8. Clough–Tocher interpolation of pooled sampled conditions."""
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import ConvexHull, Delaunay
from figstyle import W, FS_S, CMAP, cells, bar, one_zero, finish
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.ticker import FuncFormatter
from accepted_model import rows

def draw(ax, rows, components, design_components, label_at=None, n=500):
    amplitudes = np.array([row["a_hat"] for row in rows])
    points = amplitudes[:, components]
    ps = np.array([row["observed"] for row in rows])
    assert len(np.unique(points, axis=0)) == len(points)
    # Range normalization gives both sampled axes the same interpolation scale.
    # It changes the interpolation metric, not any plotted amplitude or rate.
    origin = points.min(axis=0)
    scale = np.ptp(points, axis=0)
    assert np.all(scale > 0.)
    triangulation = Delaunay((points - origin) / scale)
    interpolator = CloughTocher2DInterpolator(points, ps, fill_value=np.nan,
                                             rescale=True)
    at_points = np.asarray(interpolator(points))
    interpolation_error = float(np.max(np.abs(at_points - ps)))
    assert interpolation_error < 1e-12
    gx = np.linspace(points[:, 0].min(), points[:, 0].max(), n)
    gy = np.linspace(points[:, 1].min(), points[:, 1].max(), n)
    X, Y = np.meshgrid(gx, gy)
    grid = np.column_stack((X.ravel(), Y.ravel()))
    Z_raw = np.asarray(interpolator(grid)).reshape(X.shape)
    outside = triangulation.find_simplex((grid - origin) / scale) < 0
    Z_raw.ravel()[outside] = np.nan
    finite = np.isfinite(Z_raw)
    bounded = finite & ((Z_raw < 0.) | (Z_raw > 1.))
    # Cubic overshoot is restricted to the probability range for display.
    # There is no nearest-neighbour filling or rectangular extrapolation.
    Z = np.clip(Z_raw, 0., 1.)
    assert np.isnan(Z.ravel()[outside]).all(), "Outside-hull values must remain absent"
    assert np.nanmin(Z) >= 0. and np.nanmax(Z) <= 1.
    hull = ConvexHull(points)
    hull_polygon = Polygon(points[hull.vertices], closed=True, transform=ax.transData)
    im = ax.imshow(np.ma.masked_invalid(Z), origin="lower",
                   extent=[gx[0], gx[-1], gy[0], gy[-1]],
                   cmap=CMAP, vmin=0, vmax=1, aspect="auto",
                   interpolation="bilinear", zorder=2)
    im.set_clip_path(hull_polygon)
    minor = [level for level in np.arange(.1, 1., .1) if abs(level-.5) > 1e-9]
    ax.contour(X, Y, Z, levels=minor, colors="white", linewidths=.6,
               alpha=.45, zorder=3)
    c5 = ax.contour(X, Y, Z, levels=[.5], colors="white", linewidths=2., zorder=4)
    # Keep contour labels clear of the measured discs; clabel projects the
    # requested position onto the curve and opens an inline gap in the line.
    ax.clabel(c5, fmt=lambda value: "$P(A)=0.5$", fontsize=FS_S, colors="white",
              manual=None if label_at is None else [label_at])
    # Link the actual point locations belonging to a common design level.
    # These bent lines are sampled trajectories, not a rectangular HPE grid.
    design = np.array([row["a_design"] for row in rows])
    for fixed, along in (design_components, design_components[::-1]):
        for level in np.unique(design[:, fixed]):
            chosen = np.flatnonzero(design[:, fixed] == level)
            chosen = chosen[np.argsort(design[chosen, along])]
            ax.plot(points[chosen, 0], points[chosen, 1], color="white",
                    lw=.75, alpha=.32, zorder=5)
    cells(ax, points[:, 0], points[:, 1], ps)
    return im, {"point_count": len(rows), "projected_components": components,
                "amplitude_min_Lum_RG_S": amplitudes.min(axis=0).tolist(),
                "amplitude_max_Lum_RG_S": amplitudes.max(axis=0).tolist(),
                "hull_vertices": points[hull.vertices].tolist(),
                "triangle_count": len(triangulation.simplices),
                "interpolator": "CloughTocher2DInterpolator(rescale=True)",
                "normalization_origin": origin.tolist(),
                "normalization_range": scale.tolist(),
                "interpolation_max_error_at_observed_points": interpolation_error,
                "outside_hull_grid_cells": int(outside.sum()),
                "finite_outside_hull_grid_cells": 0,
                "unbounded_interpolated_rate_min": float(np.nanmin(Z_raw)),
                "unbounded_interpolated_rate_max": float(np.nanmax(Z_raw)),
                "bounded_grid_cells": int(bounded.sum()),
                "bounded_fraction_of_finite_cells": float(bounded.sum() / finite.sum()),
                "interpolated_rate_min": float(np.nanmin(Z)),
                "interpolated_rate_max": float(np.nanmax(Z))}


def panel(fig, ax, rows, notation, label_at):
    ax.set_axisbelow(True)
    ax.grid(alpha=.30, lw=.5, color="#DDDDDD", zorder=0)
    im, diagnostics = draw(ax, rows, [0, 1], [0, 1], label_at=label_at)
    ax.set_xlabel(f"${notation[0]}$")
    ax.set_ylabel(f"${notation[1]}$")
    ax.set_xlim(-.016, .345)
    ax.set_ylim(-.012, .218)
    ax.set_xticks([0, .1, .2, .3])
    ax.set_yticks([0, .05, .10, .15, .20])
    one_zero(ax, keep="x")
    ax.set_aspect("equal")
    bar(fig, ax, im)
    return diagnostics


def observed_grid(system):
    result = [{"a_design": [r["nom_Lum"], r["nom_RG"], r["nom_S"]],
               "observed": r["p"], "a_hat": r["a_hat"]} for r in rows(system)]
    return result


def figure_6():
    rows = observed_grid('C')
    fig, ax = plt.subplots(figsize=(W, 3.28))
    checks = panel(fig, ax, rows, (r"\hat a_{\mathrm{Lum}}", r"\hat a_{\mathrm{RG}}"), (.106, .160))
    assert checks["interpolation_max_error_at_observed_points"] < 1e-12
    assert checks["finite_outside_hull_grid_cells"] == 0
    points = np.array([row["a_hat"][:2] for row in rows])
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ax.set_xlim(xlim[0], max(xlim[1], points[:, 0].max() + .008))
    ax.set_ylim(ylim[0], max(ylim[1], points[:, 1].max() + .008))
    # Keep the margin below zero so the data markers remain fully visible.
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "0.0" if value == 0 else f"{value:.2f}"))
    fig.tight_layout()
    with plt.rc_context({"savefig.bbox": None}):
        finish(fig, "fig_rq2")


def figure_8():
    rows = observed_grid('B')
    fig, ax = plt.subplots(figsize=(W, 2.41))
    ax.set_axisbelow(True)
    ax.grid(alpha=.30, lw=.5, color="#DDDDDD", zorder=0)
    image, checks = draw(ax, rows, [2, 1], [2, 1], label_at=(.46, .106))
    assert checks["interpolation_max_error_at_observed_points"] < 1e-12
    assert checks["finite_outside_hull_grid_cells"] == 0
    rg, s = np.array([row["a_hat"][1:] for row in rows]).T
    assert (rg >= .03).all() and (rg <= .15).all()
    ax.set(xlabel=r"$\hat a_{\mathrm{S}}$", ylabel=r"$\hat a_{\mathrm{RG}}$",
           xlim=(-.014, max(.820, s.max() + .015)),
           ylim=(.03, .15),
           xticks=[0, .20, .40, .60, .80], yticks=[.03, .06, .09, .12, .15])
    bar(fig, ax, image)
    fig.tight_layout()
    with plt.rc_context({"savefig.bbox": None}):
        finish(fig, "fig_rq4")


if __name__ == "__main__":
    figure_6()
    figure_8()
