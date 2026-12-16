import time
import numpy as np
import jax, jax.numpy as jnp
import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
import gen_lm_teacher as glt

train, val = base.load_data()
rng = np.random.default_rng(777)
B = 128
brc = jnp.asarray(val["boundary_r_cos"][:B])
bzs = jnp.asarray(val["boundary_z_sin"][:B])
mr = jnp.asarray(val["minor_radius"][:B])
reqs = jnp.asarray(sample_wide_reqs(rng, B))

t0 = time.time()
px, py, pz, pi, aux = glt.solve_batch(brc, bzs, mr, reqs)
jax.block_until_ready(px)
print(f"gen_lm_teacher solve_batch (128): {time.time()-t0:.2f}s | strict={float(aux[0]):.4f} v_fe={float(aux[1]):.4f} v_cc={float(aux[2]):.4f} v_cp={float(aux[3]):.4f} v_cv={float(aux[4]):.4f}")

# Per-sample breakdown
def per_sample(rc, zs, m, x, y, zc, c, q):
    l, (sp, vfe, vcc, vcp, vcv) = physics_loss_v4(rc[None], zs[None], m[None], x[None], y[None], zc[None], c[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
    return sp, vfe, vcc, vcp, vcv

sps, vfes, vccs, vcps, vcvs = jax.vmap(per_sample)(brc, bzs, mr, px, py, pz, pi, reqs)
sps, vfes, vccs, vcps, vcvs = [np.array(a) for a in (sps, vfes, vccs, vcps, vcvs)]
fail = sps < 0.5
print(f"Total fail: {fail.sum()}/{B} ({fail.mean()*100:.1f}%)")
print(f"  fail fe>0: {(vfes>0).sum()} (mean={vfes[vfes>0].mean() if (vfes>0).any() else 0:.3f}, max={vfes.max():.3f})")
print(f"  fail cc>0: {(vccs>0).sum()} (mean={vccs[vccs>0].mean() if (vccs>0).any() else 0:.3f}, max={vccs.max():.3f})")
print(f"  fail cp>0: {(vcps>0).sum()} (mean={vcps[vcps>0].mean() if (vcps>0).any() else 0:.3f}, max={vcps.max():.3f})")
print(f"  fail cv>0: {(vcvs>0).sum()} (mean={vcvs[vcvs>0].mean() if (vcvs>0).any() else 0:.3f}, max={vcvs.max():.3f})")
print("  Req quantiles of failed vs passed (cc, cp, cv, fe):")
reqs_np = np.array(reqs)
for j, nm in enumerate(["cc", "cp", "cv", "fe"]):
    print(f"    {nm}: fail_med={np.median(reqs_np[fail, j]):.4f} vs pass_med={np.median(reqs_np[~fail, j]):.4f}")
