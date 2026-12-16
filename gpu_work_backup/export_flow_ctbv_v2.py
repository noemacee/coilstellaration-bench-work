import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from jax2onnx import to_onnx
import onnx
from onnx import helper, TensorProto

from train_flow_seed import sample_euler
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)

# Fast 16x16, P=24, Pcc=64, Pcv=64 feasibility check (~1.5 ms) using MEAN field error!
cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 16, 16, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=24, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=64, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
dt_bs = jnp.float32(2.0 * np.pi / 24)
mask_cc = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, 64, 30, 64)).reshape(5 * 64, 30 * 64)

def check_feasible_mean(xv, rc_n, zs_n, reqs):
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * 64), (cm[:, 1, :] @ B_cc).reshape(1, 5 * 64), (cm[:, 2, :] @ B_cc).reshape(1, 5 * 64)
    acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, 64)
    acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, 64)
    acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, 64)
    acx, acy, acz = acx30.reshape(1, 30 * 64), acy30.reshape(1, 30 * 64), acz30.reshape(1, 30 * 64)
    idx_cc = jnp.argmin((ccx.T - acx)**2 + (ccy.T - acy)**2 + (ccz.T - acz)**2 + mask_cc, axis=-1)
    cj, nq = idx_cc // 64, idx_cc % 64
    nq1 = (nq + 1) % 64
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jnp.clip(((ccx[0] - ax)*abx + (ccy[0] - ay)*aby + (ccz[0] - az)*abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0)
    dx_cc, dy_cc, dz_cc = ccx[0] - (ax + t_seg*abx), ccy[0] - (ay + t_seg*aby), ccz[0] - (az + t_seg*abz)
    min_cc = jnp.sqrt(jnp.min(dx_cc*dx_cc + dy_cc*dy_cc + dz_cc*dz_cc) + 1e-10) / mr_unit
    min_cp = jnp.sqrt(jnp.min((sx - acx)**2 + (sy - acy)**2 + (sz - acz)**2) + 1e-8) / mr_unit
    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    cx_x, cx_y, cx_z = dcy*d2z - dcz*d2y, dcz*d2x - dcx*d2z, dcx*d2y - dcy*d2x
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    max_cv = jnp.max(jnp.sqrt(cx_x*cx_x + cx_y*cx_y + cx_z*cx_z + 1e-10) / (spd2 * jnp.sqrt(spd2))) * mr_unit
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * 24), (cm[:, 1, :] @ B_bs).reshape(1, 5 * 24), (cm[:, 2, :] @ B_bs).reshape(1, 5 * 24)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * 24) * dt_bs, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * 24) * dt_bs, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * 24) * dt_bs
    px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * 24)
    py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * 24)
    pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * 24)
    dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * 24)
    dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * 24)
    dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * 24)
    I_rep = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), 24)[None, :]
    rx, ry, rz = sx - px, sy - py, sz - pz
    r2 = rx*rx + ry*ry + rz*rz + 1e-8
    wI = I_rep * (jax.lax.rsqrt(r2) / r2)
    Bx, By, Bz = jnp.sum((dly*rz - dlz*ry)*wI, 1, keepdims=True), jnp.sum((dlz*rx - dlx*rz)*wI, 1, keepdims=True), jnp.sum((dlx*ry - dly*rx)*wI, 1, keepdims=True)
    B_mag = jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
    fe_pt = jnp.abs(Bx*nx + By*ny + Bz*nz) / B_mag
    mean_fe = jnp.mean(fe_pt)
    max_fe = jnp.max(fe_pt)
    return (min_cc >= reqs[0] * 1.03) & (min_cp >= reqs[1] * 1.03) & (max_cv <= reqs[2] * 0.97) & (mean_fe <= reqs[3] * 0.50) & (max_fe <= reqs[3] * 1.05)

def prefix_graph(g, pfx, input_map, is_sub=False):
    name_map = dict(input_map)
    if is_sub:
        for gi in g.input:
            name_map[gi.name] = pfx + gi.name
            gi.name = pfx + gi.name
    for init in g.initializer:
        name_map[init.name] = pfx + init.name
        init.name = pfx + init.name
    for node in g.node:
        if node.name: node.name = pfx + node.name
        for i, inp in enumerate(node.input):
            if inp in name_map: node.input[i] = name_map[inp]
            elif inp:
                name_map[inp] = pfx + inp
                node.input[i] = name_map[inp]
        for i, out in enumerate(node.output):
            if out:
                name_map[out] = pfx + out
                node.output[i] = name_map[out]
        if node.op_type == 'Split' and len(node.input) == 1 and not any(a.name == 'num_outputs' for a in node.attribute):
            node.attribute.append(helper.make_attribute('num_outputs', len(node.output)))
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                prefix_graph(attr.g, pfx, {k: v for k, v in name_map.items()}, is_sub=True)
    for out in g.output:
        if out.name in name_map: out.name = name_map[out.name]

def upgrade_reduce_axes(g, pfx='up_'):
    cnt = [0]
    def _walk(gr):
        for node in gr.node:
            if node.op_type in ('ReduceMin', 'ReduceMax', 'ReduceMean', 'ReduceSum', 'ReduceProd', 'ReduceL2', 'ReduceLogSumExp'):
                axes_attr = None
                for i, a in enumerate(node.attribute):
                    if a.name == 'axes':
                        axes_attr = list(a.ints)
                        del node.attribute[i]
                        break
                if axes_attr is not None and len(node.input) == 1:
                    iname = f'{pfx}ax_{cnt[0]}'
                    cnt[0] += 1
                    g.initializer.append(helper.make_tensor(iname, TensorProto.INT64, [len(axes_attr)], axes_attr))
                    node.input.append(iname)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _walk(attr.g)
    _walk(g)

def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = sample_euler(f_p, b_rcos, b_zsin, reqs, z_bank[0], dx_std, 4)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok0 = check_feasible_mean(xv, rc_n, zs_n, reqs)
    return ok0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

specs_main = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
m0 = to_onnx(s0_fn, specs_main, model_name='s0')
in_names = ['boundary_r_cos', 'boundary_z_sin', 'requirement_metrics', 'n_field_periods', 'n_coils_per_half_period']
for idx, nm in enumerate(in_names):
    old = m0.graph.input[idx].name
    m0.graph.input[idx].name = nm
    for node in m0.graph.node:
        for i, v in enumerate(node.input):
            if v == old: node.input[i] = nm
for idx, nm in enumerate(['ok0', 's0_cx', 's0_cy', 's0_cz', 's0_cur']):
    old = m0.graph.output[idx].name
    m0.graph.output[idx].name = nm
    for node in m0.graph.node:
        for i, v in enumerate(node.output):
            if v == old: node.output[i] = nm
        for i, v in enumerate(node.input):
            if v == old: node.input[i] = nm

m_nq = onnx.load('/home/noe/coilstellaration-work/ref_models/nannaqin_ctbv.onnx')
upgrade_reduce_axes(m_nq.graph, 'nqax_')
prefix_graph(m_nq.graph, 'nq_', {nm: nm for nm in in_names}, is_sub=False)
nq_outs = [m_nq.graph.output[i] for i in range(4)]
else0_g = helper.make_graph(list(m_nq.graph.node), 'else_nq', [], nq_outs, initializer=list(m_nq.graph.initializer))

def make_out_tensors(pfx):
    return [
        helper.make_tensor_value_info(pfx+'cx', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cy', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cz', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cur', TensorProto.FLOAT, [5]),
    ]

then0_nodes = [
    helper.make_node('Identity', ['s0_cx'], ['t0_cx']),
    helper.make_node('Identity', ['s0_cy'], ['t0_cy']),
    helper.make_node('Identity', ['s0_cz'], ['t0_cz']),
    helper.make_node('Identity', ['s0_cur'], ['t0_cur']),
]
then0_g = helper.make_graph(then0_nodes, 'then0', [], make_out_tensors('t0_'))
if0_node = helper.make_node('If', ['ok0'], ['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents'], then_branch=then0_g, else_branch=else0_g)

main_outs = [
    helper.make_tensor_value_info('coil_x_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('coil_y_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('coil_z_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('currents', TensorProto.FLOAT, [5]),
]
final_g = helper.make_graph(list(m0.graph.node) + [if0_node], 'flow_ctbv_v2', list(m0.graph.input), main_outs, initializer=list(m0.graph.initializer))
opsets = [helper.make_opsetid('', 23), helper.make_opsetid('com.microsoft', 1)]
final_m = helper.make_model(final_g, opset_imports=opsets, ir_version=max(m0.ir_version, m_nq.ir_version))
p_meta = final_m.metadata_props.add()
p_meta.key = 'supported_tracks'
p_meta.value = 'fixed_shape'
onnx.save(final_m, 'flow_ctbv_v2.onnx')
print('Saved flow_ctbv_v2.onnx, size MB:', Path('flow_ctbv_v2.onnx').stat().st_size / 1e6, flush=True)
