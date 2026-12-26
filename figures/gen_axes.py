"""Figure 7, fitted response along design trajectories and pure-axis profile intervals."""
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter
from figstyle import C_LUM, C_RG, C_S, FS_S, W, finish
from accepted_model import MODEL, THETA, components, probability, nominal_pair, rows
from _paths import load_json

X_MIN = .01
S_SERIES_RG = .05
DASH = (0, (2, 1.5))

def design_limits(axis):
    """Return the unquantized stimulus at zero and at the design gamut limit."""
    center = np.full(3, 0.4)
    at_zero = nominal_pair(center, "RG", S_SERIES_RG if axis == "S" else 0)
    slope = nominal_pair(center, axis, 1) - center
    positive, negative = slope > 1e-14, slope < -1e-14
    limit = np.min(np.r_[(1 - at_zero[positive]) / slope[positive],
                         -at_zero[negative] / slope[negative]])
    at_gamut = at_zero + limit * slope
    assert np.isclose(at_gamut.min(), 0, atol=1e-12) or np.isclose(at_gamut.max(), 1, atol=1e-12)
    return at_zero, at_gamut


def rgb_extension(row, amplitudes, outside, output_components=components):
    """Connect a measured stimulus command to an untested design limit."""
    measured_rgb = np.array([row["c1"], row["c2"]])
    t = np.linspace(0, 1, 301)[:, None, None]
    rgb = measured_rgb + t * (outside - measured_rgb)
    assert rgb.min() >= -1e-12 and rgb.max() <= 1 + 1e-12
    extension = output_components(rgb[:, 0], rgb[:, 1])
    np.testing.assert_allclose(extension[0], amplitudes, rtol=0, atol=1e-12)
    return extension


def draw_axes(raw, amplitudes, observed, intervals, theta, predictions, profiles, *,
              output_components=components):
    master = rows()
    assert [row["id"] for row in master] == raw["keys"]
    fig, ax = plt.subplots(figsize=(W, 2.90))
    ax.set_axisbelow(True)
    handles = []
    largest_amplitude = 0
    series = (
        (lambda key: key.startswith("G|L") and key.endswith("_R0"), 4, C_LUM, "o", "Lum design series"),
        (lambda key: key.startswith("G|L0_R"), 4, C_RG, "s", "RG design series"),
        (lambda key: key.startswith("M|R0.05_S"), 6, C_S, "^",
         r"$S$ design series, $a_{\mathrm{RG}}^{\mathrm{des}}=0.05$"),
    )
    for component, (select, expected, color, marker, label) in enumerate(series):
        indices = np.array([i for i, key in enumerate(raw["keys"])
                            if select(key) and amplitudes[i, component] > 0])
        indices = indices[np.argsort(amplitudes[indices, component])]
        coordinates = amplitudes[indices]
        x = coordinates[:, component]
        assert len(indices) == expected and np.all(np.diff(x) > 0)
        trajectory = PchipInterpolator(x, coordinates, axis=0, extrapolate=False)
        xx = np.unique(np.r_[np.geomspace(x[0], x[-1], 300), x])
        system = raw["blocks"][indices[0]]
        fitted = probability(np.maximum(trajectory(xx), 0), theta, system)
        assert np.allclose(fitted[np.searchsorted(xx, x)], np.asarray(predictions)[indices], rtol=0, atol=1e-10)
        ax.plot(xx, fitted, color=color, lw=1.5, zorder=3)
        axis = ("Lum", "RG", "S")[component]
        at_zero, at_gamut = design_limits(axis)
        upper = rgb_extension(master[indices[-1]], coordinates[-1], at_gamut, output_components)
        largest_amplitude = max(largest_amplitude, upper[:, component].max())
        if component < 2:
            control = amplitudes[raw["keys"].index("G|L0_R0")]
            np.testing.assert_array_equal(control, np.zeros(3))
            fraction = np.geomspace(1, X_MIN / x[0], 301)[:, None]
            lower = control + fraction * (coordinates[0] - control)
        else:
            lower = rgb_extension(master[indices[0]], coordinates[0], at_zero, output_components)
        for side, extension in (("low", lower), ("high", upper)):
            rates = probability(extension, theta, system)
            ax.plot(extension[:, component], rates, color=color, lw=1.4, ls=DASH, zorder=3)
            print(f"{axis} {side} extension endpoint amplitude {extension[-1, component]:.6f}, "
                  f"detection {rates[-1]:.6f}; range {rates.min():.6f} to {rates.max():.6f}", flush=True)
        rate = observed[indices]
        errors = np.maximum(0, np.vstack([rate - intervals[indices, 0], intervals[indices, 1] - rate]))
        ax.errorbar(x, rate, yerr=errors, fmt=marker, ms=5, color=color, mfc="white",
                    mew=1.3, lw=0, elinewidth=.9, capsize=2, zorder=4)
        handles.append(Line2D([], [], color=color, lw=1.5, marker=marker, ms=5,
                              mfc="white", mew=1.3, label=label))

    trials, detections = raw["catch"]
    for rate in (.25, .75, 1):
        ax.axhline(rate, color=".90", lw=.55, zorder=1)
    ax.axhline(.5, color=".55", lw=.8, ls="-.", zorder=2)
    ax.axhline(detections / trials, color=".55", lw=.8, ls=":", zorder=2)
    handles.append(Line2D([], [], color=".30", lw=1.4, ls=DASH, label="Extended prediction"))
    for axis, color, position in (("Lum", C_LUM, (.039, .60)), ("RG", C_RG, (.218, .38))):
        estimate, (lower, upper) = profiles[axis]
        ax.plot([lower, upper], [.5, .5], color=color, lw=3, alpha=.45,
                solid_capstyle="butt", zorder=5)
        ax.plot([estimate], [.5], marker="|", ms=12, color=color, mew=1.8, zorder=6)
        ax.annotate(rf"Model $T_{{\mathrm{{{axis}}}}}={estimate:.3f}$",
                    xy=(estimate, .5), xytext=position, color=color, fontsize=FS_S,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .6}, zorder=6)
    ax.set_xscale("log")
    ax.set(xlabel=r"Estimated HPE amplitude $\hat{a}_i$", ylabel="detection rate $P(A)$",
           xlim=(X_MIN, max(2.05, 1.08 * largest_amplitude)), ylim=(0, 1.04),
           xticks=[.01, .02, .05, .1, .2, .5, 1, 2], yticks=[0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(handles=handles, frameon=False, loc="upper left", handlelength=2.4,
              labelspacing=.3, fontsize=FS_S, borderpad=.1)
    fig.tight_layout()
    return fig


def main():
    records = rows()
    catch = load_json("conditions.json")["catch"]
    raw = {"keys":[r["id"] for r in records], "blocks":np.array(["ABC".index(r["block"]) for r in records]),
           "catch": (catch["n_trials"], catch["n_detected"])}
    a = np.array([r["a_hat"] for r in records])
    observed = np.array([r["p"] for r in records])
    ci = np.array([r["ci95"] for r in records])
    predictions = np.array([r["prediction"] for r in records])
    fig = draw_axes(raw, a, observed, ci, THETA, predictions, MODEL["threshold_profiles"])
    with plt.rc_context({"savefig.bbox": None}):
        finish(fig, "fig_axes")


if __name__ == "__main__":
    main()
