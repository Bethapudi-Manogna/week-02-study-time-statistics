# Sheet 3: Hands-On Code Walkthrough

This directory contains runnable implementations of the **LMS Sheet 3 – Hands-On Code Walkthrough** scripts and guided practice exercises.

## Run Commands

Activate the virtual environment from the project root (`/Users/manogna/Desktop/week-02-study-time-statistics`):

```bash
source .venv/bin/activate
```

Then run any of the four scripts:

```bash
python walkthrough/lesson.py
python walkthrough/statistics_workshop.py
python walkthrough/learn_one_weight.py
python walkthrough/guided_practice.py
```

The combined terminal output from all four runs is saved in `walkthrough/output.txt`.

## Scripts & What the Outputs Demonstrate

1. **`walkthrough/lesson.py`**
   - Demonstrates NumPy array defaults (`x = [2, 4, 6]` has mean `4.0` and population variance `2.6667` using `ddof=0`), a vector dot product (`[2, 3] · [4, 5] = 23`), and perfect linear correlation (`1.0`) between `x` and `2x`.
   - Runs 5 gradient-descent steps on $L(w) = w^2$ from `w = 3.0` with learning rate `0.1`, showing `w` shrinking smoothly toward `0` (`2.4 → 0.983`) and loss dropping from `5.76` to `0.966` because `w` is updated iteratively rather than reset.

2. **`walkthrough/statistics_workshop.py`**
   - Compares population variance (`ddof=0`, `2.0`) against sample variance (`ddof=1`, `2.5`) on `hours = [1, 2, 3, 4, 5]` to show how the choice of denominator (`N` vs. `N - 1`) changes variance without rounding error.
   - Computes population covariance (`ddof=0`, `23.2`) and Pearson correlation (`0.9962`) against `scores = [40, 52, 63, 72, 88]`.
   - Replaces `5` with `25`: the mean jumps from `3.0` to `7.0` while the median remains `3.0`, illustrating outlier sensitivity and why extreme values must be judged against dataset units (daily vs. weekly hours).

3. **`walkthrough/learn_one_weight.py`**
   - Learns the slope for `y = 2x` on `x = [1., 2., 3.]`, `y = [2., 4., 6.]` starting from `w = 0.0` at `rate = 0.05` over 12 steps using MSE loss and its analytic gradient.
   - Loss drops from `18.6667` to `0.0` (rounded to 4 decimals) and the learned weight reaches `1.9989`, demonstrating how gradient descent moves the parameter toward the true coefficient `2.0`.

4. **`walkthrough/guided_practice.py`**
   - **2.1 Weighted score:** Shows a dot product + bias (`10.5`) and how changing a negatively weighted feature drops the score (`6.5`).
   - **2.2 Matrix product:** Shows `AB != BA`, demonstrating matrix multiplication noncommutativity.
   - **2.3 Conditional probability:** Contrasts joint probability `P(mobile and failed) = 0.1` (denominator = all `80` requests) with conditional probability `P(failed | mobile) = 0.4` (denominator = `20` mobile requests, dropping to `0.25` when `12` successful mobile requests are added).
   - **2.4 Sampling & inference:** Shows how a noon-only sample (`120.0 ms` mean) shifts to `150.0 ms` when a peak-hour `300 ms` observation is included.
   - **2.5 Spread by hand:** Confirms `mean = 6.0`, population variance `9.0`, sample variance `12.0`, and population SD `3.0`, and shows that adding a constant (`+10`) shifts the mean (`16.0`) without changing variance (`9.0`).
   - **2.6 Nonlinear association:** Shows Pearson `r = 0.0` for symmetric quadratic data (`y = x^2`) vs. `r = 1.0` for linear `y = 3x`.
   - **2.7 Derivative approximation:** Compares forward finite differences (`12.0601` for `h=0.01`, `12.6100` for `h=0.1`) against the exact derivative `12.0`, showing smaller steps yield better approximations.
   - **2.8 Loss tracking:** Shows steady halving of `w` (`4.0, 2.0, 1.0`) and shrinking loss (`16.0, 4.0, 1.0`) at `rate = 0.25`, versus perpetual oscillation (`-8.0, 8.0, -8.0`, loss stuck at `64.0`) at `rate = 1.0`.
