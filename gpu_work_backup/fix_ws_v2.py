with open('/home/noe/coilstellaration-work/train_ws_v2_d24.py') as f:
    s = f.read()

s = s.replace('dx0 = pcg_diag(A0, -g0, n_pcg)', 'dx0 = pcg_diag(jax.lax.stop_gradient(A0), -g0, n_pcg)')
s = s.replace('dx = pcg_diag(A, -g, n_pcg)', 'dx = pcg_diag(jax.lax.stop_gradient(A), -g, n_pcg)')
s = s.replace(
    '    for s in range(1, 4001):',
    '    vl0, vaux0 = eval_val(p_init)\n    sp0 = float(vaux0[0])\n    print(f"  step    0 | val={float(vl0):.3f} | strict={sp0:.3f} fe={float(vaux0[1]):.3f} cc={float(vaux0[2]):.3f} cp={float(vaux0[3]):.3f} cv={float(vaux0[4]):.3f}", flush=True)\n    best_st = sp0\n    for s in range(1, 4001):'
)
with open('/home/noe/coilstellaration-work/train_ws_v2_d24.py', 'w') as f:
    f.write(s)
