"""One Snes9x core per process, with a single BLAS thread per worker."""

import multiprocessing
import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

context = multiprocessing.get_context("spawn")
