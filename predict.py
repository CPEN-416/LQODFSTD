"""
Long-time prediction with a trained FAN
"""
import numpy as np
import torch

from fan import FAN
from train import ode_solve
from operator_inputs import build_Htr, build_h0


if __name__ == "__main__":
    model_file = "fan_TFIM_N3_c_clean.pt"
    t_max = 100.0

    model = torch.load(model_file, weights_only=False)
    labels, p, dt = model["labels"], model["params"], model["dt"]

    fan = FAN(len(labels), w_raw=model["w_raw"])
    fan.load_state_dict(model["state_dict"]) # copies weights of model

    Htr = build_Htr(p, labels)
    h0 = build_h0(labels)

    # predict h(t)
    times = np.linspace(0, t_max, round(t_max / dt) + 1)
    with torch.no_grad():
        h = ode_solve(fan, Htr, h0, times).numpy()

    out = model_file.replace("fan_", "pred_").replace(".pt", ".npz")
    np.savez(out, times=times, h=h, basis=np.array(labels))
    print(f"predicted h(t) for t in [0, {t_max:g}]: shape {h.shape}, saved {out}")
