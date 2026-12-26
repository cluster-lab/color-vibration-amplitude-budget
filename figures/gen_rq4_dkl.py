"""Supplementary Figure S3, DKL model and the accompanying achromatic component."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from figstyle import W, FS, FS_S, C_LUM, C_RG, C_S, OI, finish
import matplotlib.pyplot as plt
from accepted_model import probability, THETA_DKL, rows
from _paths import load_json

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


def render_rq4(conds, theta, floor, *, legend_location="upper left"):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.52), gridspec_kw={"wspace":.45})
    levels = [.05,.09,.13]
    color = [C_S, C_RG, OI["green"]]
    markers = ["o","s","^"]
    for level, c, mk in zip(levels, color, markers):
        rows = sorted([r for r in conds if r["system"]=="B" and r["nom_rg"]==level], key=lambda r:r["nom_s"])
        aa = np.array([r["a"] for r in rows]); ns=np.array([r["nom_s"] for r in rows])
        grid=np.linspace(ns.min(),ns.max(),240)
        interpolated=np.clip(np.column_stack([PchipInterpolator(ns,aa[:,j])(grid) for j in range(3)]),0,None)
        axes[0].plot(interpolated[:,2],probability(interpolated,theta,1),color=c,lw=1.25)
        errors(axes[0],aa[:,2],np.array([r["observed"] for r in rows]),np.array([r["ci"] for r in rows]),c,mk,zorder=4)
        axes[1].plot(aa[:,2],aa[:,0],marker=mk,ms=3.7,mfc="white",color=c,lw=1.2,label=f"{level:g}")
    panel(axes[0],"(a) Detection on YV design series")
    panel(axes[1],"(b) Accompanying Ach component")
    axes[0].axhline(floor,color=".6",lw=.7,ls=":")
    axes[0].set(xlabel=r"$\hat{a}_{\mathrm{YV}}$",ylabel="Detection rate $P(A)$",ylim=(0,1),yticks=[0,.5,1])
    axes[1].set(xlabel=r"$\hat{a}_{\mathrm{YV}}$",ylabel=r"$\hat{a}_{\mathrm{Ach}}$",ylim=(0,None))
    axes[1].legend(title=r"$a^{\mathrm{des}}_{\mathrm{RG}}$",frameon=False,loc=legend_location,fontsize=FS_S,title_fontsize=FS_S,
                   handlelength=1.5,labelspacing=.25)
    for ax in axes: plain(ax)
    fig.tight_layout(pad=.55)
    return fig


if __name__ == "__main__":
    conditions = [{"system":r["block"], "nom_rg":r["nom_RG"], "nom_s":r["nom_S"],
                   "a":r["a_dkl"], "observed":r["p"], "ci":r["ci95"]} for r in rows("B")]
    floor = load_json("conditions.json")["catch"]["false_alarm_rate"]
    fig = render_rq4(conditions, THETA_DKL, floor, legend_location="lower right")
    finish(fig, "fig_rq4_dkl", bbox_inches="tight", pad_inches=.035)
