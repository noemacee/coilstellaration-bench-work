import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
from train_dense_nn import forward_dense, dense_physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "rb") as f:
    ws = pickle.load(f)
p_init = ws["p_init"]
stats = ws["stats"]

# Load wide_teacher_w0, wide_teacher_w1, and v11_teacher_12k
dc = Path.home() / "coilstellaration-work" / "data_cache"
w0 = np.load(dc / "wide_teacher_w0.npz")
w1 = np.load(dc / "wide_teacher_w1.npz")
v11 = np.load(dc / "v11_teacher_12k.npz")

# Combine: repeat wide_teacher 3x so 12k wide + 12k v11 = 50/50 balance!
keys = ["b_rcos", "b_zsin", "mr", "reqs", "cx", "cy", "cz", "ci"]
data = {}
for k in keys:
    wide_k = np.concatenate([w0[k], w1[k]], axis=0)
    data[k] = np.concatenate([wide_k, wide_k, wide_k, v11[k]], axis=0)

N_tot = data["b_rcos"].shape[0]
# Hold out last 512 of wide_teacher (unique) for val? Actually use first 256 of w0 as val and rest as train!
# Simpler: split w0[:256] as val_wide, rest as train!
val_b = {k: jnp.asarray(w0[k][:256]) for k in keys}
train_data = {}
for k in keys:
    wide_tr = np.concatenate([w0[k][256:], w1[k]], axis=0)
    train_data[k] = np.concatenate([wide_tr, wide_tr, wide_tr, v11[k]], axis=0)
N = train_data["b_rcos"].shape[0]
print(f"Train samples: {N} (balanced wide+v11) | Val wide samples: 256")

c_std_j, i_std_j = jnp.asarray(stats["c_std"]), jnp.asarray(stats["i_std"])
n_tor = 9

def loss_fn(pi_p, batch):
    c_modes, curr, R0 = jax.vmap(lambda brc, bzs, rq: forward_dense(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
    px = c_modes[:, :, 0, :] * R0[:, None, None]
    py = c_modes[:, :, 1, :] * R0[:, None, None]
    pz = c_modes[:, :, 2, :] * R0[:, None, None]
    pi = curr * R0[:, None]
    p_coils = jnp.stack([px, py, pz], axis=2) / R0[:, None, None, None]
    t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0[:, None, None, None]
    mse_c = jnp.mean(((p_coils - t_coils) / c_std_j[None]) ** 2)
    mse_i = jnp.mean(((pi / R0[:, None] - batch["ci"] / R0[:, None]) / i_std_j[None]) ** 2)
    l_phys, (sp, vfe, vcc, vcp, vcv) = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"])
    l = 2.0 * mse_c + 1.0 * mse_i + 0.35 * l_phys
    return l, (sp, mse_c, vfe, vcc, vcp, vcv)

rng = np.random.default_rng(42)
B = 64
def sample_batch():
    idx = rng.integers(0, N, size=B)
    return {k: jnp.asarray(train_data[k][idx]) for k in keys}

opt = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 4e-4, 400, 10000, 1e-6), weight_decay=1e-4),
)
opt_s = opt.init(p_init)

@jax.jit
def step(p, o, b):
    (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
    u, o = opt.update(g, o, p)
    return optax.apply_updates(p, u), o, l, aux

@jax.jit
def eval_val(p):
    return loss_fn(p, val_b)

t0 = time.time()
best_val = 1e9
print("Training dense_1024_teacher (10,000 steps, B=64)...")
for s in range(1, 10001):
    p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
    if s == 1 or s % 1000 == 0:
        vl, vaux = eval_val(p_init)
        vl_f = float(vl)
        sp, mc, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
        if np.isfinite(vl_f) and vl_f < best_val:
            best_val = vl_f
            with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_teacher.pkl", "wb") as f:
                pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
        print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} mse_c={mc:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)
