import pickle
from pathlib import Path
import numpy as np

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

phi_j = (np.arange(5) + 0.5) * (np.pi / 15.0)
n_pts = 32
th = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
m_arr = np.arange(5)[:, None]
n_arr = np.arange(-4, 5)[None, :]
ang = m_arr[None, None, :, :] * th[None, :, None, None] - 3.0 * n_arr[None, None, :, :] * phi_j[:, None, None, None]
cos_b = np.cos(ang).reshape(5, n_pts, 45)
sin_b = np.sin(ang).reshape(5, n_pts, 45)

dft = np.zeros((n_pts, 15), np.float32)
dft[:, 0] = 1.0 / n_pts
for k in range(1, 8):
    dft[:, k] = (2.0 / n_pts) * np.cos(k * th)
    dft[:, 7 + k] = (2.0 / n_pts) * np.sin(k * th)

class GeomRunner:
    def __init__(self, scale_mult, d_mult, cur_val):
        self.s, self.d, self.c = scale_mult, d_mult, cur_val
    def run(self, inputs):
        brc = np.asarray(inputs["boundary_r_cos"], np.float32).reshape(45)
        bzs = np.asarray(inputs["boundary_z_sin"], np.float32).reshape(45)
        req_cp = float(inputs["requirement_metrics"][1])
        R_s = cos_b @ brc
        Z_s = sin_b @ bzs
        Rc = np.mean(R_s, axis=1, keepdims=True)
        Zc = np.mean(Z_s, axis=1, keepdims=True)
        dR, dZ = R_s - Rc, Z_s - Zc
        rad = np.sqrt(dR**2 + dZ**2 + 1e-8)
        mr = np.mean(rad)
        offset = self.d * req_cp * mr
        R_c = Rc + dR * (self.s + offset / rad)
        Z_c = Zc + dZ * (self.s + offset / rad)
        return {
            "coil_x_n": (R_c * np.cos(phi_j[:, None])) @ dft,
            "coil_y_n": (R_c * np.sin(phi_j[:, None])) @ dft,
            "coil_z_n": Z_c @ dft,
            "currents": np.full((5,), self.c, np.float32),
        }

for sc in (1.0, 1.15):
    for dm in (1.0, 1.25, 1.5):
        m = GeomRunner(sc, dm, 3e5)
        all_inst, s_strs, cache = [], [], {}
        for s in ("loose", "medium", "tight"):
            preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
            bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
            sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
            all_inst.extend(bs.per_instance)
            s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
        tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
        print(f"Geom(s={sc:.2f}, d={dm:.2f}) | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)
