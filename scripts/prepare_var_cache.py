import os
import sys
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import orjson
from pathlib import Path
from coilstellaration import data_utils
from coilstellaration.machine_learning import train as ml_train

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
import paths

OUT = paths.data_cache("variable_shape_train.npz")
OUT.parent.mkdir(parents=True, exist_ok=True)

df = data_utils.load_ml_baseline_dataframe(track="variable_shape", split="train")
print(f"Loaded {len(df)} variable_shape rows", flush=True)

train_df, holdout_df = ml_train.split_train_holdout(df, fraction=0.05)
holdout_ids = set(holdout_df["constellaration_boundary_id"].astype(str))
is_holdout = df["constellaration_boundary_id"].astype(str).isin(holdout_ids).to_numpy()

b0 = orjson.loads(df.iloc[0]["json_constellaration_boundary"])
n_pol, n_tor = len(b0["r_cos"]), len(b0["r_cos"][0])
N = len(df)
max_nc = 8
max_m = 15

b_rcos = np.zeros((N, n_pol, n_tor), dtype=np.float32)
b_zsin = np.zeros((N, n_pol, n_tor), dtype=np.float32)
coil_x = np.zeros((N, max_nc, max_m), dtype=np.float32)
coil_y = np.zeros((N, max_nc, max_m), dtype=np.float32)
coil_z = np.zeros((N, max_nc, max_m), dtype=np.float32)
currents = np.zeros((N, max_nc), dtype=np.float32)
nfp_arr = np.zeros(N, dtype=np.int32)
ncoils_arr = np.zeros(N, dtype=np.int32)
coil_order = np.zeros(N, dtype=np.int32)

for i, (jb, jc) in enumerate(zip(df["json_constellaration_boundary"], df["json_desc_coilset"])):
    b = orjson.loads(jb)
    c = orjson.loads(jc)
    b_rcos[i] = b["r_cos"]
    b_zsin[i] = b["z_sin"]
    nfp_arr[i] = int(b["n_field_periods"])
    nc = len(c["coil_x_n"])
    ncoils_arr[i] = nc
    m = len(c["coil_x_n"][0])
    pad = (max_m - m) // 2
    coil_x[i, :nc, pad:pad+m] = c["coil_x_n"]
    coil_y[i, :nc, pad:pad+m] = c["coil_y_n"]
    coil_z[i, :nc, pad:pad+m] = c["coil_z_n"]
    currents[i, :nc] = c["currents"]
    coil_order[i] = (m - 1) // 2

reqs = np.stack([
    df["reqs/normalized_min_coil_to_coil_distance"].to_numpy(np.float32),
    df["reqs/normalized_min_coil_plasma_distance"].to_numpy(np.float32),
    df["reqs/normalized_max_coil_curvature"].to_numpy(np.float32),
    df["reqs/regcoil_maximum_normalized_field_error"].to_numpy(np.float32),
], axis=1)
minor_r = df["desc_metrics/minor_radius"].to_numpy(np.float32)

np.savez(
    OUT,
    boundary_r_cos=b_rcos,
    boundary_z_sin=b_zsin,
    coil_x_n=coil_x,
    coil_y_n=coil_y,
    coil_z_n=coil_z,
    currents=currents,
    n_field_periods=nfp_arr,
    n_coils_per_half_period=ncoils_arr,
    coil_order=coil_order,
    reqs=reqs,
    minor_radius=minor_r,
    is_holdout=is_holdout,
)
print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), nfps={np.unique(nfp_arr)}, ncoils={np.unique(ncoils_arr)}, holdout={is_holdout.sum()}/{N}", flush=True)
