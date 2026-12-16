import pickle
from pathlib import Path
import numpy as np
import onnxruntime as ort
from coilstellaration.benchmark import scoring, scoring_types
from leaderboard.src.backend import config, evaluate, onnx_model

m_flow = onnx_model.OnnxModel(str(Path.home() / "coilstellaration-work" / "flow_phys_1shot.onnx"))
m_pcg = onnx_model.OnnxModel(str(Path.home() / "coilstellaration-work" / "pcg_e2e_4433.onnx"))
m_casc = onnx_model.OnnxModel(str(Path.home() / "coilstellaration-work" / "flow_pcg_cascade.onnx"))

for name, mdl in [("pcg_e2e_4433", m_pcg), ("flow_pcg_cascade", m_casc)]:
    all_scores, all_times = [], []
    for st in ("loose", "medium", "tight"):
        ds = pickle.load(open(Path.home() / "coilstellaration-work" / "eval_cache" / f"fixed_shape_{st}_n20.pkl", "rb"))
        preds, times = evaluate.inference_model(model=mdl, eval_datas=ds, deadline=None)
        bs, nf = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        print(f"{name:18s} [{st:6s}] strict={sm['strict_feasibility']:.3f} mean={sm['mean']:.3f} time={np.nanmean(times)*1000:.1f}ms")
        all_scores.extend(bs.per_instance)
        all_times.extend(times)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    print(f"==> {name:18s} OVERALL strict={ov['strict_feasibility']:.4f} mean={ov['mean']:.4f} time={np.nanmean(all_times)*1000:.1f}ms")
