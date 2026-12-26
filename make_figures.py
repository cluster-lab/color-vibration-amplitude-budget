# -*- coding: utf-8 -*-
"""Regenerate the accepted article's ten main and three supplement figures.

Run from the repository root: python make_figures.py
Add --loci to re-solve the stimulus construction first; that step takes a few
minutes and overwrites data/fine_loci.json with the same values.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")

# fine_loci.py comes first when asked for: gen_xy3.py reads what it writes
SOLVE = ["fine_loci.py"]
DRAW = [
    "gen_fig1g.py",      # Fig. 1  fig_concept
    "gen_xy3.py",        # Fig. 2  fig_xy
    "gen_design3.py",    # Fig. 3  fig_design
    "gen_stimulus.py",   # Fig. 4  fig_stimulus
    "gen_rq1_pred.py",   # Fig. 5  fig_rq1     and Fig. 9  fig_pred
    "gen_grids.py",      # Fig. 6  fig_rq2     and Fig. 8  fig_rq4
    "gen_axes.py",       # Fig. 7  fig_axes
    "gen_budget.py",     # Fig. 10 fig_budget
    "gen_p3_calibration.py",  # Supplement Fig. S1
    "gen_probability_budgets.py",  # Supplement Fig. S2
    "gen_rq4_dkl.py",  # Supplement Fig. S3
]

EXPECTED = [
    "fig_concept", "fig_xy", "fig_design", "fig_stimulus", "fig_rq1",
    "fig_rq2", "fig_axes", "fig_rq4", "fig_pred", "fig_budget",
    "fig_p3_calibration_measurements", "fig_probability_budgets", "fig_rq4_dkl",
]

def run(script):
    print("\n=== %s " % script + "=" * (58 - len(script)))
    r = subprocess.run([sys.executable, script], cwd=FIG)
    if r.returncode:
        raise SystemExit("%s failed with exit code %d" % (script, r.returncode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loci", action="store_true", help="Recompute stimulus chromaticity loci.")
    arguments = parser.parse_args()
    scripts = (SOLVE if arguments.loci else []) + DRAW
    for s in scripts:
        run(s)
    out = os.path.join(ROOT, "out")
    files = [name + "." + ext for name in EXPECTED for ext in ("pdf", "png")]
    missing = [name for name in files
               if not os.path.isfile(os.path.join(out, name)) or os.path.getsize(os.path.join(out, name)) == 0]
    if missing:
        raise SystemExit("Missing generated figures: " + ", ".join(missing))
    print("\n%d figures written to %s" % (len(EXPECTED), out))
    for name in EXPECTED:
        print("   %s.pdf" % name)


if __name__ == "__main__":
    main()
