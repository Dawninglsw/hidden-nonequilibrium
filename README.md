# Sampling hidden nonequilibrium with three time-symmetric frames

A stationary hidden process can produce time-reversal-symmetric observations and still violate ordinary detailed balance. The manuscript compares two three-frame sampling schedules on the same driven model. It also examines the false-positive rate when a test calibrated on independent preparations is applied to overlapping observations from one equilibrium trajectory.

[Letter (PDF)](paper/letter.pdf) · [Supplement (PDF)](paper/supplement.pdf) · [Letter source](paper/letter.tex) · [Supplement source](paper/supplement.tex)

## Reproduce the results

From the directory containing this README, run the following with Python 3. The trajectory calculation uses NumPy. Install it with `python -m pip install numpy` if needed.

```sh
python scripts/interval_clocks.py
python scripts/clock_robustness.py
python scripts/trajectory_calibration.py
```

The first program uses rational arithmetic and outward enclosures to certify all 500 closed cells, the three numerical rows in Table 1, and the marked-reset completion probability. The second computes decimal estimates, including the activity rate, the conditional sign bias and the role of threshold randomization at three spacings, with lower and upper bounds displayed by rounding outwards. The third program sums over overlapping samples on a five-state reversible trajectory and checks the recursion by enumerating short trajectories. The programs print their results and check internal identities.

The optional `node scripts/three_lag_variance.js` computes variances for an earlier three-lag correlation statistic on the driven model. The Python calculations do not require Node.js.

## Read and typeset the documents

The distributed PDFs are reading editions generated from the supplied LaTeX sources using KaTeX and browser pagination. A native offline TeX build in the review environment stopped because the local Tectonic bundle lacked `tectonic-format-latex.tex`. Both sources contain their own references. In a standard TeX installation with amsmath, amssymb, geometry and hyperref, run `pdflatex letter.tex` and `pdflatex supplement.tex` twice each inside `paper` for a native typesetting of the same sources.
