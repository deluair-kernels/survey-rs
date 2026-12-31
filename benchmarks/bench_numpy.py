"""Independent two-pass Taylor linearization for sorted strata and clusters."""

from time import perf_counter_ns

import numpy as np

h, psu, w, y = np.loadtxt("input.csv", delimiter=",", skiprows=1, unpack=True).copy()
clusters = np.r_[0, np.flatnonzero((np.diff(h) != 0) | (np.diff(psu) != 0)) + 1]
strata = np.r_[0, np.flatnonzero(np.diff(h[clusters])) + 1]
sizes = np.diff(np.r_[strata, len(clusters)])
sw = w.sum()
start = perf_counter_ns()
mean = (w @ y) / sw
z = np.add.reduceat(w * (y - mean), clusters)
center = np.add.reduceat(z, strata) / sizes
ss = np.add.reduceat((z - np.repeat(center, sizes)) ** 2, strata)
se = np.sqrt((ss * sizes / (sizes - 1)).sum()) / sw
print((perf_counter_ns() - start) / 1e6, mean, se)
