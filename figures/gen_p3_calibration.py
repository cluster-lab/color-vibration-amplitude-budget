"""Supplementary Fig. S1, instrument measurements."""
import numpy as np
from figstyle import W, plt, finish
from _paths import load_json


def main():
    data = load_json("calibration_plot.json")
    wavelength = data["wavelength_nm"]
    spectra = {k: np.array(v) for k, v in data["primary_spectra"].items()}
    time, voltage = data["time_ms"], data["corrected_voltage"]
    mean, se = np.array(data["relative_area_mean"]), np.array(data["relative_area_se"])
    fig = plt.figure(figsize=(W, 2.82), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.05))
    spd = fig.add_subplot(grid[:, 0])
    pulse = fig.add_subplot(grid[0, 1])
    frame = fig.add_subplot(grid[1, 1])
    for name, color in zip("RGB", ("#B33B31", "#00783F", "#275EA8")):
        spd.plot(wavelength, spectra[name] * 1000, label=name, color=color)
    spd.legend(frameon=False)
    spd.set(xlim=(380, 780), xticks=(400, 500, 600, 700), ylim=(0, None),
            xlabel="Wavelength (nm)", ylabel=r"Spectral radiance (mW m$^{-2}$ sr$^{-1}$ nm$^{-1}$)")
    pulse.plot(time, voltage, color="#323232", lw=.9)
    pulse.set(xlim=(-1.5, 27), xticks=(0, 10, 20), xlabel="Time (ms)", ylabel="Voltage (V)")
    frame.axhline(0, lw=.6, color="#aaaaaa")
    for positions, color in ((slice(0, 2), "#0072B2"), (slice(2, 4), "#D55E00")):
        frame.errorbar(np.arange(4)[positions], mean[positions], yerr=se[positions],
                       linestyle="none", marker="o", markersize=3.6, capsize=2, color=color)
    frame.set(xlim=(-.35, 3.35), xticks=range(4), xticklabels=["A1", "A2", "B1", "B2"],
              xlabel="Frame phase", ylabel="Relative area (%)")
    for axis, title in zip((spd, pulse, frame),
                           ("(a) Primary spectra", r"(b) Pulse waveform, $2^\circ$",
                            r"(c) Frame integrals, $2^\circ$")):
        axis.set_title(title, loc="left")
    with plt.rc_context({"savefig.bbox": None}):
        finish(fig, "fig_p3_calibration_measurements")


if __name__ == "__main__":
    main()
