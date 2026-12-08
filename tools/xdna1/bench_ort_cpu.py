"""ORT CPU baseline in core-ms (process CPU time) per frame for 1/4/8 threads.  env MODEL"""
import os, time, numpy as np, onnxruntime as ort
M = os.environ.get("MODEL", "/model/yolov9-s-v22-best_320.onnx"); x = np.random.rand(1, 3, 320, 320).astype(np.float32)
for th in (1, 4, 8):
    so = ort.SessionOptions(); so.intra_op_num_threads = th; so.log_severity_level = 3; so.add_session_config_entry('session.intra_op.allow_spinning', os.environ.get('SPIN', '1'))
    s = ort.InferenceSession(M, so, providers=["CPUExecutionProvider"])
    for _ in range(5): s.run(None, {"images": x})
    c0, w0 = time.process_time(), time.perf_counter(); n = 60
    for _ in range(n): s.run(None, {"images": x})
    print(f"ORT {th} thread(s): wall {(time.perf_counter()-w0)/n*1e3:.1f} ms, CPU {(time.process_time()-c0)/n*1e3:.1f} core-ms per frame")
