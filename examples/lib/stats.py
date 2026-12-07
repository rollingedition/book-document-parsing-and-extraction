"""Seeded bootstrap intervals over documents or queries, the paired difference, and the established-difference rule.

Introduced in chapter 2 (intervals), chapter 3 (paired differences). This file holds the intervals; chapter 3 adds
the paired difference and the established-difference rule below.
"""
import numpy

from . import SEED

RESAMPLES = 2000  # resamples of the documents, as the book's metrics define (Evaluating LLM Applications, chapter 8)


def bootstrap_interval(values, seed=SEED, resamples=RESAMPLES):
    """The mean of one value per document, with a 95% percentile bootstrap interval over documents.

    The documents are resampled with a generator seeded here, so the interval is the same on every run. Returns
    (mean, low, high) as floats: the mean is the point estimate, and the interval is the 2.5th and 97.5th percentiles
    of the resampled means."""
    x = numpy.asarray(values, dtype=float)
    rng = numpy.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(resamples, len(x)))  # one row of document indices per resample
    means = x[draws].mean(axis=1)
    low, high = numpy.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(low), float(high)
