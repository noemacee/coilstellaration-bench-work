with open('/home/noe/coilstellaration-work/export_flow_ctbv_v2.py') as f:
    s = f.read()

s = s.replace('24, 24, 3)', '16, 16, 3)')
s = s.replace('n_pts=32', 'n_pts=24').replace('32)[None, :]', '24)[None, :]').replace('5 * 32', '5 * 24').replace('30 * 32', '30 * 24').replace('/ 32', '/ 24')
s = s.replace('n_pts=96', 'n_pts=64').replace('96', '64')
s = s.replace('n_pts=128', 'n_pts=96')
s = s.replace(
    '    mean_fe = jnp.mean(jnp.abs(Bx*nx + By*ny + Bz*nz) / B_mag)\n    return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (mean_fe <= reqs[3] * 0.75)',
    '    fe_pt = jnp.abs(Bx*nx + By*ny + Bz*nz) / B_mag\n    mean_fe = jnp.mean(fe_pt)\n    max_fe = jnp.max(fe_pt)\n    return (min_cc >= reqs[0] * 1.03) & (min_cp >= reqs[1] * 1.03) & (max_cv <= reqs[2] * 0.97) & (mean_fe <= reqs[3] * 0.62) & (max_fe <= reqs[3] * 1.25)'
)
with open('/home/noe/coilstellaration-work/export_flow_ctbv_v2.py', 'w') as f:
    f.write(s)
