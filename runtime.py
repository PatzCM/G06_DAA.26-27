"""
runtime.py — Must be imported *before* numpy / sklearn / lightgbm.

The execution container is CPU-quota limited (2 cores) while reporting 16 logical CPUs.
Native thread pools (OpenBLAS, OpenMP) would otherwise spawn 16 threads each and thrash.
"""
import os
import warnings

_N = os.environ.get("N_JOBS", "2")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1" if _var != "OMP_NUM_THREADS" else _N)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
