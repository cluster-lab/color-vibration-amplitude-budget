# Cone-opponent amplitude budget for imperceptible color vibration on head-mounted displays

Stimulus generation, calibrated display and response models, and figure reproduction for the published article.

Shingo Hattori, Takefumi Hiraki, Yuta Itoh, and Yuichi Hiroi, “Cone-opponent amplitude budget for imperceptible color vibration on head-mounted displays,” *Optics Express* **34**(26), 49890–49909 (2026).

[Paper (DOI: 10.1364/OE.615597)](https://doi.org/10.1364/OE.615597) · [Supplement 1](https://doi.org/10.6084/m9.figshare.35189125.v3) · [BibTeX](paper.bib) · [Citation metadata](CITATION.cff)

## Getting started

From the repository root, using Python 3.11:

```sh
python -m pip install -r requirements.txt
python make_figures.py
python make_figures.py --loci
python -m unittest discover -s tests -v
jupyter lab tutorial.ipynb
```

The first figure command reconstructs the ten main figures and three supplementary figures in `out/`. The second also solves the stimulus loci again. [The tutorial](tutorial.ipynb) explains the calculations and illustrates the results with its saved outputs.

## Design and calibrated amplitudes

The experiment used 22 observers and 4,818 non-catch trials. The display presented two colors alternately at 22.5 Hz, with two frames per color at 90 Hz. Systems A, B and C contained 18, 18 and 25 stimulus conditions, respectively.

The stimulus-generation code works in ideal linear sRGB. HPE opponent amplitudes are computed by taking each cone class's signed half-difference divided by its mean, then applying the combinations given in the paper.

- `code/share/cfvi.py` provides the common transforms, signed opponent coordinates, absolute amplitudes, synthesis and framebuffer quantization.
- `code/codes/cfvi.py` exposes the same stimulus-generation implementation for existing scripts.
- `code/codes/macadam_newton.py` and `code/codes/macadam_newton_cam16hk.py` implement the ellipse geometry and CAM16/Helmholtz–Kohlrausch design.
- `figures/fine_loci.py` reconstructs the System-A color pairs and validates the 8-bit framebuffer commands.

The experiment solved each radius independently. To reproduce its commands, the code retains the original numerical search and luminance root-solving procedure, including rounding linear RGB to four decimal places before sRGB encoding and 8-bit quantization. Supplement 1, Sec. S2 describes the mathematical construction. For exact command reproduction the implementation uses a 2° coarse direction search minimizing the absolute chroma difference, finite-difference increments of 0.05° and 1e-5 for the nested solver, and Brent's method for the final HPE luminance constraint. These choices differ from some implementation details described in S2. The regression tests verify all 366 channel codes of the 61 recorded pairs.

The historical frequency-weighted CFVI heuristic remains available as `legacy_cfvi()` (with a compatibility alias `cfvi()`). Use `amplitudes()` or `decompose()` for the paper's HPE definition and the calibrated `accepted_model` module for predicting detection.

The behavioral analysis uses estimated physical output. The runtime interpreted the experiment's input under the P3 setting, although the stimuli were designed assuming Rec.709/sRGB. The measured primary outputs and channel tone responses provide a calibrated XYZ prediction for each command. The figures and response model distinguish design amplitudes, ideal-sRGB amplitudes and output-estimated amplitudes.

`figures/accepted_model.py` provides the calibrated output model and the fitted visibility index. The published HPE model gives a red–green/luminance half-detection threshold ratio of approximately 1.23 and a pooling exponent of 7.06. See the article and supplement for confidence intervals and the DKL comparison.

Detection rates depend on each system's fitted intercept and slope and the observer random-intercept distribution. The System-A transfer prediction uses the weights and exponent fitted using Systems B and C, with the System-A intercept and scale calibrated there. Both Fig. 1 and Fig. 9 use this same estimate. The half-detection point provides a comparison criterion. Application budgets use the desired detection rate and design-gamut constraints.

## Data and figures

| File | Contents |
| --- | --- |
| `data/conditions.json` | Stimulus commands, estimated amplitudes, counts and condition-level intervals |
| `data/accepted_model.json` | Measured display model, HPE and transfer coefficients, threshold profiles and DKL summary |
| `data/accepted_budgets.json` | Probability budgets and detector comparison |
| `data/calibration_plot.json` | Instrument measurements used in the supplementary calibration figure |
| `data/fine_loci.json` | Calculated color-pair chromaticities for Fig. 2 |
| `figures/` | Figure scripts |
| `images/` | Experiment screenshots |

`make_figures.py` produces the following figures.

| Paper | Output |
| --- | --- |
| Fig. 1 | fig_concept |
| Fig. 2 | fig_xy |
| Fig. 3 | fig_design |
| Fig. 4 | fig_stimulus |
| Fig. 5 | fig_rq1 |
| Fig. 6 | fig_rq2 |
| Fig. 7 | fig_axes |
| Fig. 8 | fig_rq4 |
| Fig. 9 | fig_pred |
| Fig. 10 | fig_budget |
| Supplement Fig. S1 | fig_p3_calibration_measurements |
| Supplement Fig. S2 | fig_probability_budgets |
| Supplement Fig. S3 | fig_rq4_dkl |

The released data contain condition-level counts, stimulus commands, calibration summaries and model results required by the figure pipeline. The published maximum-likelihood estimates and observer-level bootstrap/profile results are supplied as numerical summaries. Fitting the mixed model and re-running observer-level resampling require the underlying private responses, available upon reasonable request as described in the article's Data Availability statement.

The calibration model reconstructs static output under the measured P3 input setting. Other devices, runtime settings or viewing conditions require calibration and validation.

## License

Code is released under the MIT license. Author-generated aggregate data, figures, images and explanatory material are released under CC BY 4.0. See [LICENSES.md](LICENSES.md) for details.
