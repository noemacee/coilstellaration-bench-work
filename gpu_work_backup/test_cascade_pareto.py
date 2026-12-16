import os, time, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnxruntime as ort

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_flow_seed import sample_euler
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)
v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))['params'])

@jax.jit
def run_flow(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_v9(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v9(v9_p, brc, bzs, req)
    return jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])

so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s_ph = ort.InferenceSession('/home/noe/coilstellaration-work/ref_models/phanerozoic_corrected.onnx', sess_options=so, providers=['CPUExecutionProvider'])
s_nq = ort.InferenceSession('/home/noe/coilstellaration-work/ref_models/nannaqin_ctbv.onnx', sess_options=so, providers=['CPUExecutionProvider'])

def run_ort(sess, inp):
    feeds = {
        'boundary_r_cos': np.asarray(inp['boundary_r_cos'], np.float32),
        'boundary_z_sin': np.asarray(inp['boundary_z_sin'], np.float32),
        'requirement_metrics': np.asarray(inp['requirement_metrics'], np.float32),
        'n_field_periods': np.asarray(3, np.int64),
        'n_coils_per_half_period': np.asarray(5, np.int64),
    }
    in_names = {x.name for x in sess.get_inputs()}
    feeds = {k: v for k, v in feeds.items() if k in in_names}
    cx, cy, cz, ci = sess.run(['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents'], feeds)
    return {'coil_x_n': cx, 'coil_y_n': cy, 'coil_z_n': cz, 'currents': ci}

class CascadeRunner:
    def __init__(self, use_ph=True):
        self.use_ph = use_ph
        self.exits = []
        self.times = []
    def run(self, inp):
        t0 = time.perf_counter()
        brc = jnp.asarray(inp['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inp['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inp['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)

        x0 = run_flow(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)):
            self.exits.append(0)
            self.times.append((time.perf_counter()-t0)*1000)
            cm = np.asarray(x0[:225]).reshape(5,3,15)*R0; ci = np.asarray(x0[225:])*1e5*R0
            return {'coil_x_n': cm[:,0,:], 'coil_y_n': cm[:,1,:], 'coil_z_n': cm[:,2,:], 'currents': ci}

        x1 = run_v9(brc, bzs, req)
        if bool(chk30(x1, rc_n, zs_n, req)):
            self.exits.append(1)
            self.times.append((time.perf_counter()-t0)*1000)
            cm = np.asarray(x1[:225]).reshape(5,3,15)*R0; ci = np.asarray(x1[225:])*1e5*R0
            return {'coil_x_n': cm[:,0,:], 'coil_y_n': cm[:,1,:], 'coil_z_n': cm[:,2,:], 'currents': ci}

        if self.use_ph:
            out_ph = run_ort(s_ph, inp)
            cm_ph = jnp.stack([jnp.asarray(out_ph['coil_x_n']), jnp.asarray(out_ph['coil_y_n']), jnp.asarray(out_ph['coil_z_n'])], axis=1) / R0
            x2 = jnp.concatenate([cm_ph.reshape(225), jnp.asarray(out_ph['currents']) / (1e5 * R0)])
            if bool(chk30(x2, rc_n, zs_n, req)):
                self.exits.append(2)
                self.times.append((time.perf_counter()-t0)*1000)
                return out_ph

        out_nq = run_ort(s_nq, inp)
        self.exits.append(3)
        self.times.append((time.perf_counter()-t0)*1000)
        return out_nq

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
cache = {}

for use_ph in (False, True):
    m = CascadeRunner(use_ph=use_ph)
    # Warmup
    m.run({'boundary_r_cos': eval_by_s['loose'][0].boundary.r_cos, 'boundary_z_sin': eval_by_s['loose'][0].boundary.z_sin, 'requirement_metrics': np.ones(4, np.float32)})
    m.exits.clear(); m.times.clear()
    all_inst = []
    for s in ('loose', 'medium', 'tight'):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        all_inst.extend(bs.per_instance)
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    cts = {k: round(m.exits.count(k)/60, 3) for k in sorted(set(m.exits))}
    print(f'use_ph={str(use_ph):5s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | time={np.mean(m.times):.2f}ms | exits={cts}', flush=True)
