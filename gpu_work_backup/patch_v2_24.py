with open('/home/noe/coilstellaration-work/export_flow_ctbv_v2.py') as f:
    s = f.read()

s = s.replace('16, 16, 3)', '24, 24, 3)')
s = s.replace('n_pts=24', 'n_pts=32').replace('24)[None, :]', '32)[None, :]').replace('5 * 24', '5 * 32').replace('30 * 24', '30 * 32').replace('/ 24', '/ 32')
s = s.replace('n_pts=64', 'n_pts=96').replace('64', '96')
s = s.replace('n_pts=96', 'n_pts=128')
s = s.replace('mean_fe <= reqs[3] * 0.92', 'mean_fe <= reqs[3] * 0.75')
with open('/home/noe/coilstellaration-work/export_flow_ctbv_v2.py', 'w') as f:
    f.write(s)
