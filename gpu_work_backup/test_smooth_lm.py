import os, time, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
from smooth_eqI_mod import smooth_offset_init
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

# Patch test_unroll_pcg30 ONLY to:
# 1) Add current-sum regularization (FixSumCoilCurrent) so J^T J has no current-scale nullspace
# 2) Use smooth quadratic hinge (softplus) on fe/cc/cp/cv? Wait: let us keep test_unroll_pcg30 fast analytic J
#    and test: (a) NOT freezing icc0/icp0 across steps, (b) current sum reg, (c) smaller r_arc=0.5
with open("/home/noe/coilstellaration-work/test_unroll_pcg30.py") as f:
    src_u = f.read().split("st_unr =")[0]

# Check how test_unroll_pcg30 does 1 step in make_stage_unrolled:
# Wait: we can just write a clean 1-step analytic build_Agc + true while_loop in 100 lines!
print("src_u len:", len(src_u))
