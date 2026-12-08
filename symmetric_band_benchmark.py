"""Symmetric two-asset SPT benchmark. Run with Python 3, no dependencies.

Equal asset log drifts; relative log-price variance s2 per year. The controlled
logit weight y is Brownian motion reflected at +/-b. Cost is lambda per unit
of weight adjustment. The objective is stationary excess growth less that cost.
These are linear weight-space costs; tax lots and wealth-dependent spreads
require a different model.
"""
import math


def weight_slope(y):
    return 0.25 / math.cosh(y / 2) ** 2


def exact_rate(b, cost, s2):
    # Uniform stationary density in logit coordinates; each regulator has
    # mean rate s2/(4*b). Convert logit pushes to weight turnover at the edge.
    return s2 * (math.tanh(b / 2) / 4 - cost * weight_slope(b) / 2) / b


def lattice_rate(b, cost, s2, intervals):
    # Reflected nearest-neighbour chain. Outward attempted jumps at either
    # endpoint are suppressed and charged. All grid nodes have equal mass.
    h = 2 * b / intervals
    slope_sum = sum(weight_slope(-b + j * h) for j in range(intervals + 1))
    gross = s2 * slope_sum / (2 * (intervals + 1))
    turnover = s2 * weight_slope(b) / (h * (intervals + 1))
    return gross - cost * turnover


def best_band(rate):
    # Positive logit half-width; bracket covers the benchmark cost sweep.
    lo, hi = 1e-6, 4.0
    for _ in range(65):
        left = (2 * lo + hi) / 3
        right = (lo + 2 * hi) / 3
        if rate(left) < rate(right):
            lo = left
        else:
            hi = right
    b = (lo + hi) / 2
    return 0.5 * math.tanh(b / 2), rate(b)


def main():
    s2 = 2 * 0.30**2 * (1 - (-0.2))
    print("cost,exact_halfwidth,lattice_200,lattice_1600,cube_root,net_rate_per_year")
    for cost in (1e-3, 1e-4, 1e-5, 1e-6):
        width, net = best_band(lambda b: exact_rate(b, cost, s2))
        coarse, fine = [best_band(lambda b: lattice_rate(b, cost, s2, n))[0]
                        for n in (200, 1600)]
        leading = (3 * cost / 32) ** (1 / 3)
        assert abs(fine - width) < abs(coarse - width)
        assert abs(fine / width - 1) < 0.001
        assert 0 < net < s2 / 8
        print(f"{cost:g},{width:.8f},{coarse:.8f},{fine:.8f},{leading:.8f},{net:.8f}")


if __name__ == "__main__":
    main()
