# Week 02: Study-Time Statistics & Linear Regression Gradient Descent

This project analyzes a small paired dataset of study hours and quiz marks using NumPy and Matplotlib, exploring descriptive statistics, correlation, gradient descent convergence at two learning rates, outlier sensitivity, and constant-vector edge cases.

## Project Structure

- `analysis/study_statistics.py` — Main analysis script (descriptive statistics, dot product, covariance/correlation, gradient descent comparison, outlier example, and constant-vector check).
- `outputs/run_output.txt` — Saved console output from running `analysis/study_statistics.py`.
- `outputs/loss_comparison.png` — Loss-versus-iteration plot comparing learning rates `0.01` and `0.1`.
- `walkthrough/lesson.py`, `walkthrough/statistics_workshop.py`, `walkthrough/learn_one_weight.py`, `walkthrough/guided_practice.py` — Standalone Sheet 3 walkthrough scripts.
- `walkthrough/output.txt` — Saved console output from running all four Sheet 3 walkthrough scripts.
- `walkthrough/README.md` — Run commands and explanations for the Sheet 3 walkthrough scripts.
- `requirements.txt` — Python package dependencies.

## Dependencies

- Python 3.12+
- `numpy>=1.26.0`
- `matplotlib>=3.8.0`

## Installation & Run Instructions

1. Create and activate a virtual environment (for example, using `uv` or `venv`):
   ```bash
   uv venv --python 3.12 .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```
   *(Or with standard `pip`: `pip install -r requirements.txt`)*
3. Run the main analysis script and save its output:
   ```bash
   python analysis/study_statistics.py | tee outputs/run_output.txt
   ```
4. View the generated plot at `outputs/loss_comparison.png` and output log at `outputs/run_output.txt`.

## Variance & Covariance Conventions

- **Population variance (`ddof=0`)**: Divides the sum of squared deviations by $N$ (`np.var(x, ddof=0)`). Used when treating the 8 values as the entire group of interest.
- **Sample variance (`ddof=1`)**: Divides by $N - 1$ using Bessel's correction (`np.var(x, ddof=1)`). Used when estimating the variance of a larger population from a sample.
- **Standard deviation**: Reported with both `ddof=0` (`1.2484`) and `ddof=1` (`1.3346`).
- **Covariance**: `np.cov(x, y)` defaults to `ddof=1` (sample covariance, `21.3036`); the population covariance (`ddof=0`, `18.6406`) is also printed for comparison.

## Data Provenance

The paired dataset (`n = 8`) is **self-created synthetic data** constructed for this Week 02 assignment:
- `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`

## Observations

1. **Strong linear association (not causation):** `study_hours` and `quiz_marks` show a Pearson correlation of `r = 0.994997` and positive sample covariance (`21.3036`). While they move closely together in this synthetic dataset, correlation does not prove causation.
2. **Learning rate impact on gradient descent:** After standardizing `study_hours` and running 200 iterations from `(w=0.0, b=0.0)`, `lr=0.1` converged much faster to a lower final MSE (`2.247494`, line `y = 11.9599x + 31.1128`) than `lr=0.01` (`3.669686`, line `y = 11.7495x + 30.5656`).
3. **Outlier sensitivity and zero-spread edge cases:** Replacing `5.0` with `25.0` left the median unchanged (`2.7500 -> 2.7500`) while raising the mean (`2.8125 -> 5.3125`) and inflating the population variance more than 36× (`1.5586 -> 56.2461`). Conversely, the constant vector `[5, 5, 5, 5, 5, 5, 5, 5]` has `0.0000` standard deviation, making standardization and Pearson correlation undefined due to division by zero.

## Limitations

- **Tiny synthetic sample (`n = 8`):** Results illustrate mathematical concepts and do not generalize to real student populations.
- **Linearity assumption:** Simple linear regression cannot capture diminishing returns or ceiling effects (such as quiz scores capped at 100).
- **Confounding factors:** Real-world study outcomes depend on prior knowledge, study quality, sleep, and exam difficulty—none of which are modeled here.
- **Feature scaling sensitivity:** Gradient descent required standardizing `study_hours` so `lr=0.1` stayed numerically stable alongside `lr=0.01`.

## Sheet 3 Walkthrough

`walkthrough/` contains the standalone Sheet 3 scripts (`lesson.py`, `statistics_workshop.py`, `learn_one_weight.py`, `guided_practice.py`), saved terminal output (`walkthrough/output.txt`), and `walkthrough/README.md` with run commands and explanations.
