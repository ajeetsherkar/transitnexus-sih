import numpy as np


def bootstrap_ci(x, stat=np.median, n=5000, alpha=0.05, seed=0):
    """
    Estimate a confidence interval using bootstrap resampling.

    Resampling with replacement means that each new sample is
    randomly selected from the original data, and the same
    observation can be selected more than once.

    Args:
        x: Original sample data.
        stat: Statistic to estimate (default: median).
        n: Number of bootstrap samples.
        alpha: Significance level (0.05 gives a 95% CI).
        seed: Random seed for reproducibility.

    Returns:
        Lower and upper bounds of the bootstrap confidence interval.
    """
    x = np.asarray(x)
    rng = np.random.default_rng(seed)

    boots = [
        stat(rng.choice(x, size=len(x), replace=True))
        for _ in range(n)
    ]

    return np.percentile(
        boots,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )


def amdahl_speedup(p, n):
    """Calculate theoretical speedup using Amdahl's Law."""
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1.")
    if n < 1:
        raise ValueError("n must be at least 1.")
    return 1 / ((1 - p) + (p / n))


def parallel_fraction(speedup, n):
    """Estimate the parallel fraction from measured speedup."""
    if speedup <= 0:
        raise ValueError("speedup must be positive.")
    if n <= 1:
        raise ValueError("n must be greater than 1.")
    p = (1 - 1 / speedup) / (1 - 1 / n)
    if not 0 <= p <= 1:
        raise ValueError("Measured speedup is outside the Amdahl model.")
    return p
