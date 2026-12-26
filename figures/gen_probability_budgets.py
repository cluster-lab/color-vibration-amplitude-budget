"""Supplementary Figure S2, low-detection probability contours."""
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from accepted_model import nominal_pair, visibility, components, THETA, XYZ_TO_RGB, rate_from_v, v_threshold
from figstyle import W, finish
from gen_budget import SRGB, ellipse, ELLIPSE_XY, chromaticities
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator

EXPERIMENT_BASES = (8, 12, 13, 14, 19)
BASE_NAMES = {8: "Green", 12: "Gray", 13: "Pale yellow", 14: "Orange", 19: "Pink"}
X_OFFSETS = (-0.14, 0.20)
Y_OFFSETS = (-0.12, 0.29)
GAUSSIAN_AVERAGE = "observer_marginal"
SYSTEM_C = 2
LEVELS = {
    0.05: ("#64409A", "-"),
    0.10: ("#2465AE", "--"),
    0.20: ("#007D68", "-"),
    0.50: ("#B85521", "--"),
}
GAMUT_COLOR = "#747C86"
SRGB_COLOR = "#949AA3"
ELLIPSE_COLOR = "#333333"


def rgb_from_xy(xy, center, normal):
    """Intersect each CIE xy ray with the plane spanned by RG and tritan."""
    xy = np.asarray(xy)
    xyz_ray = np.concatenate((xy, 1 - xy.sum(axis=-1, keepdims=True)), axis=-1)
    rgb_ray = xyz_ray @ XYZ_TO_RGB.T
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (center @ normal) / (rgb_ray @ normal)
        return rgb_ray * scale[..., None], scale


def feasible_polygon(center, directions):
    """Both symmetric endpoints must lie in the RGB unit cube."""
    bounds = np.minimum(center, 1 - center)
    halfspaces = np.column_stack((np.vstack((directions, -directions)), -np.tile(bounds, 2)))
    vertices = HalfspaceIntersection(halfspaces, np.zeros(2)).intersections
    vertices = vertices[ConvexHull(vertices).vertices]
    return chromaticities(center + vertices @ directions.T)


def color_field(number, theta, components):
    base = np.array(ELLIPSE_XY[number][:2])
    x, y = base
    center = XYZ_TO_RGB @ (0.4 * np.array([x / y, 1, (1 - x - y) / y]))
    directions = np.column_stack([nominal_pair(center, axis, 1)[0] - center for axis in ("RG", "S")])
    normal = np.cross(directions[:, 0], directions[:, 1])
    polygon = feasible_polygon(center, directions)
    x_grid = x + np.linspace(*X_OFFSETS, 601)
    y_grid = y + np.linspace(*Y_OFFSETS, 701)
    xx, yy = np.meshgrid(x_grid, y_grid)
    plus, scales = rgb_from_xy(np.stack((xx, yy), axis=-1), center, normal)
    minus = 2 * center - plus
    valid = (scales > 0) & np.all((plus >= 0) & (plus <= 1) & (minus >= 0) & (minus <= 1), axis=-1)
    v = np.ma.masked_all(xx.shape)
    v[valid] = visibility(components(plus[valid], minus[valid]), theta)

    # Include edge samples when testing whether a whole polygon is below a level.
    t = np.linspace(0, 1, 1501)[:, None, None]
    edge_xy = (polygon + t * (np.roll(polygon, -1, axis=0) - polygon)).reshape(-1, 2)
    edge_rgb, _ = rgb_from_xy(edge_xy, center, normal)
    edge_v = visibility(components(edge_rgb, 2 * center - edge_rgb), theta)
    peak = max(v.max(), edge_v.max())
    return base, polygon, x_grid, y_grid, v, peak


def plot_panel(ax, field, targets, limits, number, paper):
    base, polygon, x_grid, y_grid, v, peak = field
    stroke = 0.75 if paper else 1.0
    ax.add_patch(Polygon(polygon, facecolor="#F6F7F8", edgecolor="none", zorder=1))
    whole_levels = []
    for p in reversed(targets):
        color, style = LEVELS[p]
        limit = limits[p]
        if peak <= limit:
            ax.add_patch(Polygon(polygon, facecolor=color, edgecolor="none", alpha=0.12, zorder=2))
            whole_levels.append(p)
        else:
            ax.contourf(x_grid, y_grid, v, levels=[0, limit], colors=[color], alpha=0.12, zorder=2)
            ax.contour(x_grid, y_grid, v, levels=[limit], colors=[color], linestyles=[style],
                       linewidths=1.35 * stroke, zorder=4)
    ax.add_patch(Polygon(SRGB, facecolor="none", edgecolor=SRGB_COLOR,
                         linewidth=0.9 * stroke, zorder=3))
    ax.add_patch(Polygon(polygon, facecolor="none", edgecolor=GAMUT_COLOR,
                         linestyle=(0, (3, 2)), linewidth=0.9 * stroke, zorder=5))
    ax.plot(*ellipse(number).T, color=ELLIPSE_COLOR, ls=":", lw=1.15 * stroke, zorder=6)
    ax.plot(*base, "o", color="#1E2228", ms=2.9 * stroke, zorder=7)
    if whole_levels:
        text = "All" if paper else "All feasible pairs"
        ax.text(0.04, 0.95, f"{text} ≤{min(whole_levels):.0%}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.7, color="#323843", zorder=8)
    ax.set(xlim=(x_grid[0], x_grid[-1]), ylim=(y_grid[0], y_grid[-1]), aspect="equal")
    for xy_axis, step in ((ax.xaxis, 0.10), (ax.yaxis, 0.20)):
        locator = MultipleLocator(step) if paper else MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], prune="both")
        xy_axis.set_major_locator(locator)
        xy_axis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(labelsize=6.7 if paper else 7.5, length=2.5 * stroke, color=GAMUT_COLOR)
    ax.set_axisbelow(True)
    ax.grid(True, color="#E9EAED", alpha=1, linewidth=0.45)


def add_column_title(ax, number, linear_rgb, paper):
    linear_rgb = np.asarray(linear_rgb)
    srgb = np.where(linear_rgb <= 0.0031308, 12.92 * linear_rgb, 1.055 * linear_rgb ** (1 / 2.4) - 0.055)
    size = 6.5 if paper else 8.5
    swatch = DrawingArea(size, size)
    swatch.add_artist(Rectangle((0, 0), size, size, facecolor=srgb, edgecolor="#555555", linewidth=0.45))
    label = f"E{number}" if paper else f"E{number}  |  {BASE_NAMES[number]}"
    text = TextArea(label, textprops={"fontsize": 7.5 if paper else 10})
    title = HPacker(children=[swatch, text], align="center", pad=0, sep=3 if paper else 5)
    ax.add_artist(AnnotationBbox(title, (0.5, 1), xycoords="axes fraction", xybox=(0, 4 if paper else 7),
                                 boxcoords="offset points", box_alignment=(0.5, 0),
                                 frameon=False, pad=0, annotation_clip=False))


def draw_probability_budgets(theta, paper, components):
    limits = {p: v_threshold(p, theta, SYSTEM_C, GAUSSIAN_AVERAGE) for p in LEVELS}
    if paper:
        fig, axes = plt.subplots(2, 5, figsize=(W, 3.2))
        fig.subplots_adjust(left=0.092, right=0.986, bottom=0.212, top=0.905, wspace=0.39, hspace=0.33)
    else:
        fig, axes = plt.subplots(2, 5, figsize=(10.6, 5.35))
        fig.subplots_adjust(left=0.071, right=0.992, bottom=0.158, top=0.883, wspace=0.24, hspace=0.33)
    for column, number in enumerate(EXPERIMENT_BASES):
        field = color_field(number, theta, components)
        for row, targets in enumerate(((0.20, 0.50), (0.05, 0.10))):
            plot_panel(axes[row, column], field, targets, limits, number, paper)
        x, y = field[0]
        center = XYZ_TO_RGB @ (0.4 * np.array([x / y, 1, (1 - x - y) / y]))
        add_column_title(axes[0, column], number, center, paper)
        peak = rate_from_v(field[-1], theta, SYSTEM_C, GAUSSIAN_AVERAGE)
        print(f"E{number}: peak predicted detection over feasible pairs {peak:.3%}", flush=True)
    row_labels = ("20%, 50%", "5%, 10%") if paper else ("20% and 50%", "5% and 10%")
    for row, label in enumerate(row_labels):
        box = axes[row, 0].get_position()
        fig.text(0.023, (box.y0 + box.y1) / 2, label, rotation=90, ha="center", va="center",
                 fontsize=7.1 if paper else 9.3, color="#323843")
    fig.text(0.052, 0.966 if paper else 0.955, r"CIE 1931 $y$",
             fontsize=7.1 if paper else 8.7, ha="left", va="center")
    fig.supxlabel(r"CIE 1931 $x$", y=0.113 if paper else 0.085, fontsize=7.1 if paper else 9.3)
    handles = [
        Line2D([0], [0], lw=1.4, color=color, ls=style, label=f"{p:.0%}")
        for p, (color, style) in LEVELS.items()
    ]
    handles += [
        Line2D([0], [0], lw=0.9, color=SRGB_COLOR, label="sRGB boundary"),
        Line2D([0], [0], lw=0.9, color=GAMUT_COLOR, ls=(0, (3, 2)), label="Feasible pair boundary"),
        Line2D([0], [0], lw=1.15, color=ELLIPSE_COLOR, ls=":", label="MacAdam ellipse ($r=10$)"),
        Line2D([0], [0], ls="none", marker="o", ms=3.1, color="#1E2228", label="Base color"),
    ]
    if paper:
        # Matplotlib fills legend columns first. Keep the four levels on the first row.
        handles = [handle for pair in zip(handles[:4], handles[4:]) for handle in pair]
        fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.53, 0.016),
                   frameon=False, fontsize=6.7, columnspacing=1.0, handlelength=1.7)
    else:
        fig.legend(handles=handles, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.53, 0.019),
                   frameon=False, fontsize=8.7, columnspacing=1.6, handlelength=2.2)
    return fig


if __name__ == "__main__":
    fig = draw_probability_budgets(THETA, True, components)
    with plt.rc_context({"savefig.bbox": None, "pdf.fonttype": 42}):
        finish(fig, "fig_probability_budgets", facecolor="white")
