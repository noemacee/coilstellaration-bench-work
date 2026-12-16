with open('/home/noe/coilstellaration-work/export_flow_ctbv_fast.py') as f:
    s = f.read()

old = "            for attr in node.attribute:"
new = "            if node.op_type == 'Split' and len(node.input) == 1 and not any(a.name == 'num_outputs' for a in node.attribute):\n                node.attribute.append(helper.make_attribute('num_outputs', len(node.output)))\n            for attr in node.attribute:"
assert old in s
s = s.replace(old, new, 1)
with open('/home/noe/coilstellaration-work/export_flow_ctbv_fast.py', 'w') as f:
    f.write(s)
