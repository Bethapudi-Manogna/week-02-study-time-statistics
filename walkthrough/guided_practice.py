import numpy as np


def guided_practice_2_1() -> None:
    print("--- Guided Practice 2.1: Compute a weighted score ---")
    x = np.array([2, 5, 1], dtype=float)
    w = np.array([3, 0.5, -2], dtype=float)
    b = 4.0
    score = float(np.dot(x, w) + b)
    print(f"x={x.tolist()}, w={w.tolist()}, b={b} -> weighted score = {score}")

    x_changed = np.array([2, 5, 3], dtype=float)
    score_changed = float(np.dot(x_changed, w) + b)
    print(f"Changed third feature to 3 -> weighted score = {score_changed}")


def guided_practice_2_2() -> None:
    print("\n--- Guided Practice 2.2: Check a matrix product ---")
    a = np.array([[1, 2], [0, 3]])
    b = np.array([[4, 1], [2, 5]])
    ab = a @ b
    ba = b @ a
    print("AB =\n", ab, sep="")
    print("BA =\n", ba, sep="")


def guided_practice_2_3() -> None:
    print("\n--- Guided Practice 2.3: Conditional probability from a table ---")
    total_requests = 80
    mobile_requests = 20
    mobile_and_failed = 8
    p_joint = mobile_and_failed / total_requests
    p_cond = mobile_and_failed / mobile_requests
    print(f"P(mobile and failed) = {p_joint}")
    print(f"P(failed | mobile) = {p_cond}")

    mobile_requests_changed = mobile_requests + 12
    p_cond_changed = mobile_and_failed / mobile_requests_changed
    print(
        f"With 12 more successful mobile requests (mobile={mobile_requests_changed}): "
        f"P(failed | mobile) = {p_cond_changed}"
    )


def guided_practice_2_4() -> None:
    print("\n--- Guided Practice 2.4: Sampling and inference ---")
    noon_times = np.array([100, 110, 120, 130, 140], dtype=float)
    print(f"Noon sample {noon_times.tolist()} ms -> mean = {noon_times.mean()} ms")

    with_peak = np.append(noon_times, 300.0)
    print(f"Added peak-hour 300 ms -> new mean = {with_peak.mean()} ms")


def guided_practice_2_5() -> None:
    print("\n--- Guided Practice 2.5: Measure spread by hand ---")
    values = np.array([3, 3, 9, 9], dtype=float)
    print(
        f"Values {values.tolist()}: mean = {values.mean()}, "
        f"population variance = {values.var(ddof=0)}, "
        f"sample variance = {values.var(ddof=1)}, "
        f"population SD = {values.std(ddof=0)}"
    )

    shifted = values + 10.0
    print(
        f"Add constant 10 -> values {shifted.tolist()}: "
        f"mean = {shifted.mean()}, population variance = {shifted.var(ddof=0)}"
    )


def guided_practice_2_6() -> None:
    print("\n--- Guided Practice 2.6: Recognize nonlinear association ---")
    x = np.array([-2, -1, 0, 1, 2], dtype=float)
    y_quad = x ** 2
    r_quad = float(np.corrcoef(x, y_quad)[0, 1])
    print(f"x={x.tolist()}, y=x^2={y_quad.tolist()} -> Pearson r = {r_quad}")

    y_lin = 3.0 * x
    r_lin = float(np.corrcoef(x, y_lin)[0, 1])
    print(f"Replace y with 3x={y_lin.tolist()} -> Pearson r = {r_lin}")


def guided_practice_2_7() -> None:
    print("\n--- Guided Practice 2.7: Approximate a derivative ---")

    def f(w: float) -> float:
        return w ** 3

    w = 2.0
    exact_derivative = 3.0 * (w ** 2)
    fd_001 = (f(w + 0.01) - f(w)) / 0.01
    fd_010 = (f(w + 0.1) - f(w)) / 0.1
    print(
        f"At w={w}: exact derivative 3w^2 = {exact_derivative}, "
        f"finite diff (h=0.01) = {fd_001:.4f}, finite diff (h=0.1) = {fd_010:.4f}"
    )


def guided_practice_2_8() -> None:
    print("\n--- Guided Practice 2.8: Track loss across updates ---")
    w = 8.0
    rate = 0.25
    print(f"Start w={w}, rate={rate}:")
    for step in range(1, 4):
        w -= rate * (2.0 * w)
        print(f"  update {step}: w = {w}, loss = {w ** 2}")

    w_osc = 8.0
    rate_osc = 1.0
    print(f"Start w={w_osc}, rate={rate_osc}:")
    for step in range(1, 4):
        w_osc -= rate_osc * (2.0 * w_osc)
        print(f"  update {step}: w = {w_osc}, loss = {w_osc ** 2}")


def main() -> None:
    guided_practice_2_1()
    guided_practice_2_2()
    guided_practice_2_3()
    guided_practice_2_4()
    guided_practice_2_5()
    guided_practice_2_6()
    guided_practice_2_7()
    guided_practice_2_8()


if __name__ == "__main__":
    main()
