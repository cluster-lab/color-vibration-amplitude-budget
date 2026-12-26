"""Plot System A's estimated HPE modulation amplitudes in the accepted article."""
from figstyle import W, FS_S, ELL, ENAME, one_zero, finish
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from scipy.interpolate import make_interp_spline
import accepted_model as H

LABEL_OFFSET = {8: (0.026, 0.006), 12: (-0.004, 0.017), 13: (0.030, 0.004),
                14: (0.032, -0.008), 19: (0.028, 0.005)}
conditions = {(row["ellipse"], row["radius"]): np.asarray(row["a_hat"])
              for row in H.rows("A")}
assert len(conditions) == 18

fig, ax = plt.subplots(figsize=(W, 2.80))
ax.set_axisbelow(True)
ax.grid(alpha=0.30, lw=0.5, color="#DDDDDD")
# Draw E12 last so its return arc is visible.
for idx, ellipse in enumerate(sorted(ELL, key=lambda e: e == 12)):
    z = 3 + 4 * idx
    radii = np.array(sorted(r for e, r in conditions if e == ellipse))
    points = np.array([conditions[ellipse, radius] for radius in radii])
    red_green, s_cone = points[:, 1], points[:, 2]
    interp_radii = np.arange(radii[0], radii[-1] + 1)
    degree = min(3, len(radii) - 1)
    interp_s = make_interp_spline(radii, s_cone, k=degree)(interp_radii)
    interp_rg = make_interp_spline(radii, red_green, k=degree)(interp_radii)
    style = ELL[ellipse]
    ax.plot(interp_s, interp_rg, color=style["c"], ls=style["ls"], lw=1.5, zorder=z)
    ax.plot(s_cone, red_green, ls="none", marker=style["m"], ms=5, color=style["c"],
            mfc="white", mew=1.3, zorder=z + 1)
    ax.add_patch(FancyArrowPatch((interp_s[-2], interp_rg[-2]),
                                 (interp_s[-1], interp_rg[-1]), arrowstyle="-|>",
                                 mutation_scale=10, color=style["c"], lw=1.5, zorder=z + 2))
    dx, dy = LABEL_OFFSET[ellipse]
    ax.text(interp_s[-1] + dx, interp_rg[-1] + dy, ENAME[ellipse], color=style["c"],
            fontsize=FS_S, ha="center", va="center", zorder=z + 3)

ax.set_xlabel(r"$\hat{a}_{\mathrm{S}}$")
ax.set_ylabel(r"$\hat{a}_{\mathrm{RG}}$")
ax.set_xlim(-0.02, max(.72, max(value[2] for value in conditions.values()) + .06))
ax.set_ylim(0, max(.178, max(value[1] for value in conditions.values()) + .025))
ax.set_xticks([0, .2, .4, .6])
ax.set_yticks([tick for tick in np.arange(0, .25, .05) if tick < ax.get_ylim()[1]])
ax.set_xticks(np.arange(0, .71, .1), minor=True)
one_zero(ax, keep="x")
fig.tight_layout()
finish(fig, "fig_design")
print("System A maximum estimated luminance amplitude", max(amplitude[0] for amplitude in conditions.values()))
