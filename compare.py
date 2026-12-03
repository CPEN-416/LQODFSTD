"""
Compare a trained FAN's long-time prediction with exact diagonalization (paper Fig. 3 / Fig. 4).

What this script does:
----------------------
1. Loads a trained model file written by train.py or run_experiment.py
   (fan_<model>_N<N>_<data>.pt).
2. Predicts the Pauli coefficients h(t) for t in [0, 100] by integrating
   dh/dt = H_tr h + G(t) h(0) (same ode_solve as training).
3. Computes the references:
     * exact c_i(t)            - exact diagonalization, truncated basis (ground truth for h)
     * H_tr only               - e^{H_tr t} h(0), i.e. no FAN (shows the FAN is needed)
     * full C(t)               - exact correlation function, no truncation
     * truncated C(t)          - C(t) rebuilt from the exact c_i(t) of the truncated basis
4. Builds the correlation function from the prediction and from the training
   data (t <= 20), Fourier transforms Im C(t) and finds the spectral peaks.
5. Saves two figures and prints a summary:
     figures/<tag>_coefficients.png   (like Fig. 3a): two c_i(t) curves vs exact and H_tr-only
     figures/<tag>_correlation.png    (like Fig. 3b/4b): Im C(t), relative errors, spectrum

Definitions used (our choices where the paper is not explicit):
  C(t) from coefficients:  C(t) = <Omega| O_tr(t) O_X |Omega>,  O_tr(t) = sum_i c_i(t) sigma_i
  Spectrum:                |FFT| of Im C(t) extended to negative t (Im C is odd), as in operator_inputs.py
  Relative error:          |Im C_a(t) - Im C_b(t)| / max_t |Im C_full(t)|
  Mean coefficient error:  mean over basis strings and t in (20, 100] of |h_i(t) - c_i(t)|

Run:
    python compare.py fan_TFIM_N3_exact.pt
    python compare.py fan_TFIM_N3_c_clean.pt --step 0.02
"""

import argparse
import os
import numpy as np
import pennylane as qp
import torch
from scipy.linalg import expm
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")                     # save to files, no window
import matplotlib.pyplot as plt

from fan import FAN
from train import ode_solve
from operator_inputs import build_Htr, build_h0
from pauli_basis import to_pennylane
from exact_data import ExactSystem, model_name

T_TRAIN = 20.0                            # paper's training window t in [0, 20]
N_PAD = 2 ** 14                           # zero padding for a smooth spectrum (same as operator_inputs.py)

# Colours: two hues for the two compared methods, neutrals for references
EXACT, TRUNC, BLUE, ORANGE, GRID = "#191919", "#8a8a8a", "#257de0", "#f47230", "#e6e6e6"


# ----------------------------------------------------------------------------- helpers
def load_model(path):
    """Load a model file saved by train.py; returns (fan, checkpoint dict)."""
    ck = torch.load(path, weights_only=False)
    fan = FAN(len(ck["labels"]), w_raw=ck["w_raw"])
    fan.load_state_dict(ck["state_dict"])
    fan.eval()
    return fan, ck


def load_training_data(ck):
    """Return (times, c) for the short-time data the model was trained on."""
    p, labels = ck["params"], ck["labels"]
    if ck["data_type"] == "c_exact":     # exact data is recomputed, no file needed
        times = np.arange(round(T_TRAIN / ck["dt"]) + 1) * ck["dt"]
        return times, ExactSystem(p, labels).coefficients(times)
    path = f"data_{model_name(p)}_N{p.N}.npz"   # data_generator.py output
    data = np.load(path)
    return data["times"], data[ck["data_type"]]


def correlation_vector(p, labels, omega):
    """v_i = <Omega| sigma_i O_X |Omega>, so that C(t) = sum_i c_i(t) v_i."""
    wires = list(range(p.N))
    O = sum(qp.matrix(qp.PauliX(i), wire_order=wires) for i in wires)
    Oomega = O @ omega
    return np.array([omega.conj() @ qp.matrix(to_pennylane(s), wire_order=wires) @ Oomega for s in labels])


def spectrum(imC, dt):
    """Fourier spectrum |S(w)| of Im C(t) sampled every dt from t = 0 (odd extension to t < 0)."""
    y = np.concatenate([-imC[:0:-1], imC])
    S = np.abs(np.fft.rfft(y, n=N_PAD)) * dt
    w = 2 * np.pi * np.fft.rfftfreq(N_PAD, d=dt)
    return w, S


def top_peaks(w, S, k, rel_prominence=0.05):
    """The k tallest peaks of S (excluding w ~ 0), returned sorted by frequency."""
    idx, _ = find_peaks(S, prominence=rel_prominence * S.max())
    idx = idx[w[idx] > 0.5]                                   # ignore the zero-frequency (constant) part
    return np.sort(w[idx[np.argsort(S[idx])[::-1][:k]]])


def pick_coefficients(labels):
    """Two two-qubit strings to plot, like the paper's Y1Y0 and Z2Z1 for N = 3."""
    want = ["YYI", "IZZ"] if len(labels[0]) == 3 else []
    found = [s for s in want if s in labels]
    for pattern in ("YY", "ZZ"):                               # fall back to first YY and ZZ strings
        if len(found) < 2:
            found += [s for s in labels if s.replace("I", "") == pattern and s not in found][:1]
    return found[:2]


def pretty(s):
    """'YYI' -> 'Y0 Y1' (qubit indices start at 0, as in the paper)."""
    return " ".join(f"{c}{k}" for k, c in enumerate(s) if c != "I")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Compare FAN prediction with exact results.")
    ap.add_argument("model_file")
    ap.add_argument("--t_max", type=float, default=100.0)
    ap.add_argument("--step", type=float, default=0.005, help="RK4 step for prediction (paper: 0.005)")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    fan, ck = load_model(args.model_file)
    p, labels, dt, h0 = ck["params"], ck["labels"], ck["dt"], build_h0(ck["labels"])
    tag = os.path.splitext(os.path.basename(args.model_file))[0].replace("fan_", "")
    times = np.arange(round(args.t_max / dt) + 1) * dt
    n_tr = round(T_TRAIN / dt) + 1                            # points with t <= 20

    # --- prediction, H_tr-only baseline and exact references
    Htr = build_Htr(p, labels)
    with torch.no_grad():
        h_pred = ode_solve(fan, Htr, h0, times, args.step).numpy()
    h_htr = np.array([expm(Htr * t) @ h0 for t in times])
    ex = ExactSystem(p, labels)
    c_exact = ex.coefficients(times)
    t_data, c_data = load_training_data(ck)

    # --- correlation functions: C(t) = sum_i c_i(t) v_i for truncated quantities, exact for full
    v = correlation_vector(p, labels, ex.ground_state())
    C_full = ex.correlation(times).imag
    C_trunc = (c_exact @ v).imag
    C_pred = (h_pred @ v).imag
    C_data = (c_data @ v).imag

    # --- spectra and peaks
    weights, gaps = ex.spectral_weights()
    lines = (gaps > 1e-6) & (weights > 1e-6 * weights.max())  # exact excitation energies that O_X excites
    strong = lines & (weights >= 0.02 * weights[lines].max())  # lines with >= 2% of the strongest weight
    k = int(min(strong.sum(), 8))                              # compare as many peaks as strong exact lines
    w_d, S_d = spectrum(C_data, dt)
    w_p, S_p = spectrum(C_pred, dt)
    exact_lines = np.sort(gaps[strong])
    peaks = {"short data (t<=20)": top_peaks(w_d, S_d, k),
             "prediction (t<=%g)" % args.t_max: top_peaks(w_p, S_p, k)}

    def nearest(pk):
        """Distance from each found peak to the nearest strong exact excitation energy."""
        return np.array([np.abs(exact_lines - x).min() for x in pk])

    # --- summary numbers
    after = times > T_TRAIN
    err_pred = np.abs(h_pred[after] - c_exact[after]).mean()
    err_htr = np.abs(h_htr[after] - c_exact[after]).mean()
    err_fit = np.abs(h_pred[:n_tr] - c_exact[:n_tr]).mean()
    scale = np.abs(C_full).max()
    lines_out = [
        f"model: {args.model_file}   ({model_name(p)}, N={p.N}, {len(labels)} strings, "
        f"trained on {ck['data_type']}, {len(ck.get('losses', []))} iterations, w_raw={np.round(ck['w_raw'], 3)})",
        f"mean |h - c_exact|  t<=20 (fit): {err_fit:.3f}   t in (20,{args.t_max:g}] FAN: {err_pred:.3f}   H_tr only: {err_htr:.3f}",
        f"relative error of Im C (mean / max over t): truncation vs full "
        f"{np.abs(C_trunc - C_full).mean() / scale:.3f} / {np.abs(C_trunc - C_full).max() / scale:.3f}, "
        f"prediction vs truncated {np.abs(C_pred - C_trunc).mean() / scale:.3f} / {np.abs(C_pred - C_trunc).max() / scale:.3f}",
        "strongest exact excitation energies E_n - E_0: " + str(np.round(np.sort(gaps[strong]), 3)),
    ] + [f"peaks from {name:20s}: {np.round(pk, 3)}   distance to nearest exact line: {np.round(nearest(pk), 3)} "
         f"(mean {nearest(pk).mean():.3f})" for name, pk in peaks.items()] + [
        f"frequency resolution 2*pi/T: T=20 -> {2 * np.pi / 20:.3f},  T={args.t_max:g} -> {2 * np.pi / args.t_max:.3f}"]
    print("\n".join(lines_out))

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"{tag}_summary.txt"), "w") as f:
        f.write("\n".join(lines_out) + "\n")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: coefficients over time (paper Fig. 3a)
    chosen = pick_coefficients(labels)
    zoom = (args.t_max - 15, args.t_max)                       # right column: last 15 time units, far from the data
    fine = np.linspace(zoom[0], zoom[1], 601)                  # smooth exact curve for the zoom
    c_fine = ex.coefficients(fine)
    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 2.9 * len(chosen)),
                             gridspec_kw={"width_ratios": [2.2, 1]}, squeeze=False)
    for row, s in zip(axes, chosen):
        i = labels.index(s)
        full, zm = row
        full.axvspan(0, T_TRAIN, color=BLUE, alpha=0.07, lw=0)
        full.axvspan(*zoom, color=TRUNC, alpha=0.10, lw=0)      # marks the zoomed window
        for ax in (full, zm):
            sel = (times >= zoom[0]) if ax is zm else slice(None)
            ax.plot(times[sel], h_htr[sel, i], color=BLUE, lw=1.4, label="$H_{tr}$ only")
            if ax is zm:
                ax.plot(fine, c_fine[:, i], color=EXACT, lw=1.2, label="exact")
            ax.plot(times[sel], c_exact[sel, i], color=EXACT, lw=0, marker="x", ms=3, label="_exact pts")
            ax.plot(times[sel], h_pred[sel, i], color=ORANGE, lw=2, ls=":", label="$H_{tr}$ + FAN (prediction)")
            ax.grid(True, color=GRID, lw=0.8)
        full.set_ylabel(f"$c_{{{pretty(s)}}}(t)$")
        zm.set_xlim(*zoom)
        zm.set_title(f"zoom: t in [{zoom[0]:g}, {zoom[1]:g}]", fontsize=9)
    axes[-1, 0].set_xlabel("time t")
    axes[-1, 1].set_xlabel("time t")
    handles, names = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{model_name(p)}, N = {p.N}: Pauli coefficients (training data t ≤ {T_TRAIN:g} shaded blue)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(args.outdir, f"{tag}_coefficients.png"), dpi=200)
    plt.close(fig)

    # --- Figure 2: correlation function, relative errors, spectrum (paper Fig. 3b / 4b)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [1.3, 0.8, 1.3]})
    a1.axvspan(0, T_TRAIN, color=BLUE, alpha=0.07, lw=0)
    a1.plot(times, C_full, color=EXACT, lw=1.6, label="full (exact)")
    a1.plot(times, C_trunc, color=TRUNC, lw=1.6, ls="--", label="truncated $w\\leq2$ (exact)")
    a1.plot(times, C_pred, color=ORANGE, lw=2, ls=":", label="prediction")
    a1.plot(t_data, C_data, color=BLUE, lw=0, marker="x", ms=3.5, label=f"training data ({ck['data_type']})")
    a1.set_ylabel("Im C(t)")
    a1.set_xlabel("time t")
    a1.set_title(f"{model_name(p)}, N = {p.N}: correlation function and spectrum")
    a1.legend(frameon=False, ncol=2, fontsize=9, loc="upper right")
    a1.set_ylim(a1.get_ylim()[0], a1.get_ylim()[1] + 0.45 * np.ptp(a1.get_ylim()))   # room for legend

    a2.plot(times, np.abs(C_trunc - C_full) / scale, color=TRUNC, lw=1.6, label="truncated vs full")
    a2.plot(times, np.abs(C_pred - C_trunc) / scale, color=ORANGE, lw=1.6, label="prediction vs truncated")
    a2.set_ylabel("relative error")
    a2.set_xlabel("time t")
    a2.legend(frameon=False, ncol=2, fontsize=9, loc="upper left")

    wmax = max(1.3 * exact_lines.max(), 4.0)
    for g in exact_lines:                                       # strong exact spectrum lines
        a3.axvline(g, color=TRUNC, lw=1.2, zorder=0)
    a3.plot([], [], color=TRUNC, lw=1.2, label="exact excitation energies")
    keep_d, keep_p = w_d <= wmax, w_p <= wmax
    a3.plot(w_d[keep_d], S_d[keep_d] / S_d[keep_d & (w_d > 0.5)].max(), color=BLUE, lw=1.8,
            label=f"short data, t ≤ {T_TRAIN:g}")
    a3.plot(w_p[keep_p], S_p[keep_p] / S_p[keep_p & (w_p > 0.5)].max(), color=ORANGE, lw=1.8,
            label=f"prediction, t ≤ {args.t_max:g}")
    a3.set_xlim(0.5, wmax)
    a3.set_ylim(0, 1.25)
    a3.set_xlabel("frequency ω")
    a3.set_ylabel("|S(ω)| (normalised)")
    a3.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in (a1, a2, a3):
        ax.grid(True, color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"{tag}_correlation.png"), dpi=200)
    plt.close(fig)
    print(f"saved {args.outdir}/{tag}_coefficients.png, {tag}_correlation.png, {tag}_summary.txt")


if __name__ == "__main__":
    main()
