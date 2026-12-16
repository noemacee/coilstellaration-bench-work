import time, pickle
import numpy as np
from pathlib import Path
from leaderboard.src.backend import evaluate
from leaderboard.src.backend.onnx_model import OnnxModel

class ProfOnnx(OnnxModel):
    def __init__(self, p):
        super().__init__(p)
        self.logs = []
    def run(self, inputs):
        t0 = time.perf_counter()
        out = super().run(inputs)
        dt = (time.perf_counter() - t0) * 1000
        self.logs.append((dt, bool(out['used_proposal']), bool(out['proxy_rejected']), bool(out['p6_restart_attempted']), bool(out['p6_restart_passed']), bool(out['p6_main_resumed'])))
        return out

m = ProfOnnx(Path('/home/noe/coilstellaration-work/nannaqin_hf/model.onnx'))
CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
for s in ('loose', 'medium', 'tight'):
    m.logs.clear()
    ds = pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb'))
    evaluate.inference_model(model=m, eval_datas=ds, deadline=None)
    ts = [x[0] for x in m.logs]
    up = sum(x[1] for x in m.logs)
    pr = sum(x[2] for x in m.logs)
    p6a = sum(x[3] for x in m.logs)
    p6p = sum(x[4] for x in m.logs)
    p6m = sum(x[5] for x in m.logs)
    print(f'{s:6s}: avg_ms={np.mean(ts):6.2f} | used_prop={up}/20 proxy_rej={pr}/20 p6_att={p6a}/20 p6_pass={p6p}/20 p6_main={p6m}/20', flush=True)
    for i, x in enumerate(m.logs):
        print(f'  {s}[{i:2d}] {x[0]:6.2f}ms prop={int(x[1])} rej={int(x[2])} p6a={int(x[3])} p6p={int(x[4])} p6m={int(x[5])}', flush=True)
