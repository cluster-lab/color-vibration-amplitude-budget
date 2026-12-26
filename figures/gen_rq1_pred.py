"""Figure 5 (observations) and Figure 9 (accepted transfer model)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from matplotlib.lines import Line2D
from figstyle import W, FS, FS_S, ELL, ENAME, finish, one_zero
import matplotlib.pyplot as plt
import accepted_model as H
from _paths import load_json

rows = sorted(H.rows("A"), key=lambda row:(row["ellipse"],row["radius"]))
keys = [(r["ellipse"],r["radius"]) for r in rows]
p = np.array([r["p"] for r in rows])
FLOOR = load_json("conditions.json")["catch"]["false_alarm_rate"]

# ---------------------------------------------------------------- fig_rq1
fig, ax = plt.subplots(figsize=(W, 2.27))
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=0.30, lw=0.5, color="#DDDDDD")
ax.axhline(FLOOR, color="0.55", lw=0.8, ls=":", zorder=2)
for e in ELL:
    idx = [i for i, k in enumerate(keys) if k[0] == e]
    rr = [keys[i][1] for i in idx]
    ci = np.array([next(r["ci95_fig5"] for r in rows if (r["ellipse"], r["radius"]) == keys[i]) for i in idx])
    ax.errorbar(rr, p[idx], yerr=[p[idx] - ci[:, 0], ci[:, 1] - p[idx]],
                color=ELL[e]["c"], ls=ELL[e]["ls"], marker=ELL[e]["m"],
                ms=5, mfc="white", mew=1.3, lw=1.5, elinewidth=0.8, capsize=2,
                zorder=3, clip_on=False)
    ax.text(rr[-1] + 1.5, p[idx][-1], ENAME[e], color=ELL[e]["c"], fontsize=FS_S,
            va="center", zorder=4)
# the floor is named where it runs, in the clear space at the right
ax.text(57, FLOOR + 0.012, "catch false alarms", fontsize=FS_S, color="0.45",
        ha="right", va="bottom")
ax.set_xlabel("MacAdam radius $r$ [JND]")
ax.set_ylabel("detection rate $P(A)$")
ax.set_xlim(0, 58); ax.set_ylim(0, 1.0)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticks(np.arange(0, 56, 5), minor=True)
one_zero(ax, keep="x")
fig.tight_layout()
finish(fig, "fig_rq1")

def plain(ax, grid=True):
    if grid:
        ax.grid(axis="y", color="#DDDDDD", lw=.5, alpha=.6)
        ax.set_axisbelow(True)


def panel(ax, text):
    ax.set_title(text, loc="left", fontsize=FS, pad=7)


def errors(ax, x, observed, ci, color, marker, **kwargs):
    ax.errorbar(x, observed, yerr=[np.maximum(0, observed-ci[:, 0]), np.maximum(0, ci[:, 1]-observed)],
                fmt=marker, ms=4, mfc="white", mew=1.1, color=color,
                elinewidth=.75, capsize=1.6, lw=0, **kwargs)


def figure(radius, ellipses, amplitudes, intervals, observed, predictions, theta):
    fig, (curve_ax, agreement_ax) = plt.subplots(1, 2, figsize=(W, 2.63))
    handles = []
    for ellipse, style in ELL.items():
        rows = np.flatnonzero(ellipses == ellipse)
        rows = rows[np.argsort(radius[rows])]
        sample = radius[rows]
        dense = np.arange(sample.min(), sample.max() + 1)
        interpolated = np.clip(PchipInterpolator(sample, amplitudes[rows], axis=0)(dense), 0, None)
        curve_ax.plot(dense, H.probability(interpolated, theta, 0), color=style["c"], ls=style["ls"], lw=1.1)
        errors(curve_ax, sample, observed[rows], intervals[rows], style["c"], style["m"], zorder=3)
        agreement_ax.plot(predictions[rows], observed[rows], ls="none", marker=style["m"],
                          color=style["c"], mfc="white", ms=4, mew=1)
        handles.append(Line2D([], [], color=style["c"], ls=style["ls"], marker=style["m"],
                              mfc="white", ms=3.5, label=ENAME[ellipse]))
    curve_ax.set(xlabel="MacAdam radius $r$ [JND]", ylabel="$P(A)$", xlim=(0, 54), ylim=(0, 1),
                 xticks=[0, 20, 40], yticks=[0, .5, 1])
    agreement_ax.set(xlabel="Predicted $P(A)$", ylabel="Observed $P(A)$", xlim=(0, 1), ylim=(0, 1),
                     xticks=[0, .5, 1], yticks=[0, .5, 1])
    agreement_ax.plot([0, 1], [0, 1], color=".6", ls="--", lw=.8)
    corr = np.corrcoef(predictions, observed)[0, 1]
    agreement_ax.text(.96, .05, f"$r={corr:.3f}$", transform=agreement_ax.transAxes, ha="right", fontsize=FS_S)
    for ax, title in ((curve_ax, "(a) System A transfer"), (agreement_ax, "(b) Condition agreement")):
        panel(ax, title)
        plain(ax)
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=FS_S,
               bbox_to_anchor=(.51, 0), columnspacing=.9, handlelength=1.8)
    fig.subplots_adjust(left=.10, right=.98, top=.86, bottom=.28, wspace=.42)
    finish(fig, "fig_pred", bbox_inches="tight", pad_inches=.035)

A = np.array([r["a_hat"] for r in rows])
predictions = H.probability(A, H.THETA_A, 0)
np.testing.assert_allclose(predictions, [r["transfer_prediction"] for r in rows], atol=1e-12, rtol=0)
print("System A transfer r =", np.corrcoef(p, predictions)[0, 1])
ids = np.array(keys)
figure(ids[:,1], ids[:,0], A, np.array([r["ci95"] for r in rows]),
       p, predictions, H.THETA_A)
