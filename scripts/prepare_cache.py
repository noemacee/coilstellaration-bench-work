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

OUT = paths.data_cache("fixed_shape_train.npz")
OUT.parent.mkdir(parents=True, exist_ok=True)

df = data_utils.load_ml_baseline_dataframe(track="fixed_shape", split="train")
print(f"Loaded {len(df)} rows")

train_df, holdout_df = ml_train.split_train_holdout(df, fraction=0.05)
holdout_ids = set(holdout_df["constellaration_boundary_id"].astype(str))
is_holdout = df["constellaration_boundary_id"].astype(str).isin(holdout_ids).to_numpy()

# Infer shapes from first row
b0 = orjson.loads(df.iloc[0]["json_constellaration_boundary"])
c0 = orjson.loads(df.iloc[0]["json_desc_coilset"])
n_pol = len(b0["r_cos"])
n_tor = len(b0["r_cos"][0])
n_coils = len(c0["coil_x_n"])
n_modes = max(
    len(orjson.loads(s)["coil_x_n"][0])
    for s in df["json_desc_coilset"].iloc[::100]
)
# Check exact max n_modes across all rows
max_m = 0
N = len(df)
b_rcos = np.zeros((N, n_pol, n_tor), dtype=np.float32)
b_zsin = np.zeros((N, n_pol, n_tor), dtype=np.float32)
cx_list, cy_list, cz_list = [], [], []
currents = np.zeros((N, n_coils), dtype=np.float32)

for i, (jb, jc) in enumerate(zip(df["json_constellaration_boundary"], df["json_desc_coilset"])):
    b = orjson.loads(jb)
    c = orjson.loads(jc)
    b_rcos[i] = b["r_cos"]
    b_zsin[i] = b["z_sin"]
    m = len(c["coil_x_n"][0])
    if m > max_m:
        max_m = m
    cx_list.append(c["coil_x_n"])
    cy_list.append(c["coil_y_n"])
    cz_list.append(c["coil_z_n"])
    currents[i] = c["currents"]

coil_x = np.zeros((N, n_coils, max_m), dtype=np.float32)
coil_y = np.zeros((N, n_coils, max_m), dtype=np.float32)
coil_z = np.zeros((N, n_coils, max_m), dtype=np.float32)
coil_order = np.zeros(N, dtype=np.int32)
for i in range(N):
    m = len(cx_list[i][0])
    pad = (max_m - m) // 2
    coil_x[i, :, pad:pad+m] = cx_list[i]
    coil_y[i, :, pad:pad+m] = cy_list[i]
    coil_z[i, :, pad:pad+m] = cz_list[i]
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
    coil_order=coil_order,
    reqs=reqs,
    minor_radius=minor_r,
    is_holdout=is_holdout,
)
print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), max_m={max_m}, holdout={is_holdout.sum()}/{N}")
