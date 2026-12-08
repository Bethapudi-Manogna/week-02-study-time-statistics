"""
Week 02 Assignment: Study-Time Statistics & Linear Regression Gradient Descent.

This script analyzes a small synthetic dataset pairing weekly/daily study hours
with quiz marks. It covers:
1. Descriptive statistics (mean, median, population & sample variance, std dev)
2. Vector dot product, covariance, and Pearson correlation (and causation caveat)
3. Linear-regression gradient descent comparing learning rates 0.01 and 0.1
4. Outlier sensitivity (changing 5.0 -> 25.0)
5. Edge-case handling for a constant vector (zero standard deviation)
"""

from pathlib import Path
import matplotlib

# Use the non-interactive 'Agg' backend so plots save cleanly without a GUI window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_pearson_safely(x: np.ndarray, y: np.ndarray, label: str = "pair") -> float | None:
    """
    Compute the Pearson correlation coefficient between two 1D arrays.

    Returns None and prints a clear explanation if either array has zero
    standard deviation (because correlation divides by standard deviation,
    and dividing by zero is undefined).
    """
    std_x = float(np.std(x, ddof=0))
    std_y = float(np.std(y, ddof=0))

    if std_x == 0.0 or std_y == 0.0:
        print(
            f"[Warning - {label}] Standard deviation is zero "
            f"(std_x={std_x:.4f}, std_y={std_y:.4f}). "
            "Pearson correlation is undefined because division by zero occurs "
            "when a vector is constant."
        )
        return None

    corr_matrix = np.corrcoef(x, y)
    return float(corr_matrix[0, 1])


def standardize_features(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Standardize a 1D feature array to zero mean and unit population std dev.

    Scaling keeps gradient descent numerically stable across different
    learning rates (such as 0.01 vs 0.1).
    """
    mean_x = float(np.mean(x))
    std_x = float(np.std(x, ddof=0))
    if std_x == 0.0:
        raise ValueError("Cannot standardize a constant feature vector (std = 0).")
    x_scaled = (x - mean_x) / std_x
    return x_scaled, mean_x, std_x


def run_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
    iterations: int = 200,
    initial_w: float = 0.0,
    initial_b: float = 0.0,
) -> tuple[float, float, list[float]]:
    """
    Fit a simple linear model y_hat = w * x + b using batch gradient descent.

    Uses Mean Squared Error (MSE) loss:
        loss = (1 / n) * sum((w * x + b - y) ** 2)

    Returns the final weight w, final bias b, and the loss at every iteration.
    """
    n = len(x)
    w = float(initial_w)
    b = float(initial_b)
    loss_history: list[float] = []

    for _ in range(iterations):
        # 1. Forward pass: compute predictions using current parameters
        y_pred = w * x + b

        # 2. Compute prediction errors and Mean Squared Error (MSE) loss
        errors = y_pred - y
        loss = float(np.mean(errors ** 2))
        loss_history.append(loss)

        # 3. Compute gradients (partial derivatives of MSE with respect to w and b)
        grad_w = float((2.0 / n) * np.dot(errors, x))
        grad_b = float((2.0 / n) * np.sum(errors))

        # 4. Update parameters in the opposite direction of the gradient
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

    return w, b, loss_history


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Paired Dataset (self-created synthetic data)
    # ------------------------------------------------------------------
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

    print("=== Week 02: Study-Time Statistics & Gradient Descent ===")
    print(f"Study hours (n={len(study_hours)}): {study_hours.tolist()}")
    print(f"Quiz marks  (n={len(quiz_marks)}):  {quiz_marks.tolist()}")

    # ------------------------------------------------------------------
    # 2. Descriptive Statistics for Study Hours
    # ------------------------------------------------------------------
    # ddof=0 divides by N (population convention)
    # ddof=1 divides by N - 1 (Bessel's correction, sample convention)
    mean_hours = float(np.mean(study_hours))
    median_hours = float(np.median(study_hours))
    pop_var_hours = float(np.var(study_hours, ddof=0))
    sample_var_hours = float(np.var(study_hours, ddof=1))
    pop_std_hours = float(np.std(study_hours, ddof=0))
    sample_std_hours = float(np.std(study_hours, ddof=1))

    print("\n--- 1. Study-Hour Descriptive Statistics ---")
    print(f"Mean:                         {mean_hours:.4f}")
    print(f"Median:                       {median_hours:.4f}")
    print(f"Population variance (ddof=0): {pop_var_hours:.4f}")
    print(f"Sample variance (ddof=1):     {sample_var_hours:.4f}")
    print(f"Population std dev (ddof=0):  {pop_std_hours:.4f}")
    print(f"Sample std dev (ddof=1):      {sample_std_hours:.4f}")

    # ------------------------------------------------------------------
    # 3. Dot Product, Covariance, and Pearson Correlation
    # ------------------------------------------------------------------
    # Small vector dot product example: a . b = sum(a_i * b_i)
    vec_a = np.array([2.0, 3.0, 4.0])
    vec_b = np.array([5.0, 1.0, 2.0])
    dot_ab = float(np.dot(vec_a, vec_b))

    # Sample covariance matrix (np.cov uses ddof=1 by default)
    cov_matrix = np.cov(study_hours, quiz_marks, ddof=1)
    sample_covariance = float(cov_matrix[0, 1])

    # Population covariance (ddof=0) shown alongside for completeness
    pop_covariance = float(np.cov(study_hours, quiz_marks, ddof=0)[0, 1])

    # Pearson correlation coefficient r
    pearson_r = compute_pearson_safely(study_hours, quiz_marks, label="study_hours vs quiz_marks")

    print("\n--- 2. Dot Product, Covariance & Pearson Correlation ---")
    print(f"Small vector a: {vec_a.tolist()}, vector b: {vec_b.tolist()}")
    print(f"Dot product (a . b):            {dot_ab:.4f}")
    print(f"Sample covariance (ddof=1):     {sample_covariance:.4f}")
    print(f"Population covariance (ddof=0): {pop_covariance:.4f}")
    if pearson_r is not None:
        print(f"Pearson correlation (r):        {pearson_r:.6f}")
    print("Important note: Correlation does NOT prove causation.")

    # ------------------------------------------------------------------
    # 4. Linear-Regression Gradient Descent (lr = 0.01 vs lr = 0.1)
    # ------------------------------------------------------------------
    # Scale study_hours (z-score standardization) so gradient descent stays
    # stable for both learning rates with the same starting parameters and
    # iteration count.
    x_scaled, x_mean, x_std = standardize_features(study_hours)

    iterations = 200
    initial_w = 0.0
    initial_b = 0.0
    learning_rates = [0.01, 0.1]

    results: dict[float, tuple[float, float, list[float]]] = {}
    for lr in learning_rates:
        w_s, b_s, losses = run_gradient_descent(
            x_scaled,
            quiz_marks,
            learning_rate=lr,
            iterations=iterations,
            initial_w=initial_w,
            initial_b=initial_b,
        )
        results[lr] = (w_s, b_s, losses)

    print("\n--- 3. Linear-Regression Gradient Descent Comparison ---")
    print(
        f"Setup: standardized study_hours, initial_w={initial_w}, "
        f"initial_b={initial_b}, iterations={iterations}"
    )

    for lr in learning_rates:
        w_s, b_s, losses = results[lr]
        # Convert scaled parameters back to original study_hours units:
        # y = w_s * ((x - x_mean) / x_std) + b_s
        #   = (w_s / x_std) * x + (b_s - w_s * x_mean / x_std)
        slope_orig = w_s / x_std
        intercept_orig = b_s - (w_s * x_mean / x_std)
        print(
            f"lr={lr:<4} -> initial MSE: {losses[0]:.4f} | "
            f"final MSE: {losses[-1]:.6f} | "
            f"unscaled line: y = {slope_orig:.4f}x + {intercept_orig:.4f}"
        )

    final_loss_001 = results[0.01][2][-1]
    final_loss_010 = results[0.1][2][-1]
    print(
        f"Comparison: lr=0.1 achieves a lower final MSE ({final_loss_010:.6f}) than "
        f"lr=0.01 ({final_loss_001:.6f}) after {iterations} iterations "
        f"(difference = {final_loss_001 - final_loss_010:.6f})."
    )

    # Save the loss-versus-iteration comparison plot
    project_root = Path(__file__).resolve().parent.parent
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    plot_path = outputs_dir / "loss_comparison.png"

    iterations_axis = np.arange(1, iterations + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(
        iterations_axis,
        results[0.01][2],
        label="Learning rate = 0.01",
        linewidth=2,
    )
    plt.plot(
        iterations_axis,
        results[0.1][2],
        label="Learning rate = 0.1",
        linewidth=2,
        linestyle="--",
    )
    plt.title("Gradient Descent Loss vs. Iteration (Standardized Study Hours)")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE) Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved loss comparison plot to: {plot_path.relative_to(project_root)}")

    # ------------------------------------------------------------------
    # 5. Outlier Example: Change 5.0 -> 25.0
    # ------------------------------------------------------------------
    study_hours_outlier = study_hours.copy()
    study_hours_outlier[-1] = 25.0

    outlier_mean = float(np.mean(study_hours_outlier))
    outlier_median = float(np.median(study_hours_outlier))
    outlier_pop_var = float(np.var(study_hours_outlier, ddof=0))

    print("\n--- 4. Outlier Example (5.0 -> 25.0) ---")
    print(f"Original study hours: {study_hours.tolist()}")
    print(f"Outlier study hours:  {study_hours_outlier.tolist()}")
    print(f"Mean:                {mean_hours:.4f} -> {outlier_mean:.4f}")
    print(f"Median:              {median_hours:.4f} -> {outlier_median:.4f}")
    print(f"Population variance: {pop_var_hours:.4f} -> {outlier_pop_var:.4f}")
    print(
        "Observation: The median stays unchanged, while the mean increases sharply "
        "and the population variance grows dramatically due to the squared outlier term."
    )

    # ------------------------------------------------------------------
    # 6. Constant Vector Edge Case: [5, 5, 5, 5, 5, 5, 5, 5]
    # ------------------------------------------------------------------
    constant_vec = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    const_std = float(np.std(constant_vec, ddof=0))
    const_pop_var = float(np.var(constant_vec, ddof=0))

    print("\n--- 5. Constant Vector Edge Case ---")
    print(f"Constant vector: {constant_vec.tolist()}")
    print(f"Population variance (ddof=0): {const_pop_var:.4f}")
    print(f"Population std dev (ddof=0):  {const_std:.4f}")
    if const_std == 0.0:
        print(
            "Zero standard deviation detected: all values equal the mean (5.0), "
            "so there is zero spread and standardization would divide by zero."
        )
    compute_pearson_safely(constant_vec, quiz_marks, label="constant_vec vs quiz_marks")


if __name__ == "__main__":
    main()
