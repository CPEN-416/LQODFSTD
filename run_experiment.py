#Runs a full experiment in one command: data -> input frequencies -> train FAN -> save model -> compare
#
#Examples:
#   python run_experiment.py --N 3 --model TFIM               # Fig. 3(b), exact data
#   python run_experiment.py --N 3 --model MFIM --n_freqs 4   # Fig. 3(c), chaotic model
#   python run_experiment.py --N 8 --model TFIM --n_freqs 7   # 8-qubit case, exact data
#   python run_experiment.py --N 3 --data c_noisy             # train on data_generator.py output
#
#Settings are from Appendix F (t in [0, 20], dt = 0.2, L = 3, d_h = 10, Adam lr 1e-3, 1000 iterations, RK4),
#except the RK4 step is 0.02 instead of 0.005 (about 3x faster, changes h by ~1e-4 for N = 3)

import argparse
import subprocess
import sys
import time
import numpy as np
import torch

from fan import FAN
from train import train
from pauli_basis import local_pauli_basis
from operator_inputs import build_Htr, build_h0, extract_w_raw
from exact_data import ExactSystem, ising_params

DT, T_TRAIN = 0.2, 20.0


#Picks the n_freqs tallest spectral peaks of the training data that are at or above min_freq
#Noisy data decays, which shows up as fake slow peaks that make the prediction drift away,
#so we keep asking extract_w_raw for one more peak and drop the slow ones. min_freq = 0 is just extract_w_raw
def pick_frequencies(p, labels, c, n_freqs, min_freq):
    k = n_freqs
    while True:
        w = extract_w_raw(p, labels, c, DT, k) #k tallest peaks, sorted by frequency
        keep = w[w >= min_freq]
        if len(keep) >= n_freqs or len(w) < k: #enough peaks, or no more peaks to find
            if len(w) < k or k > n_freqs:
                print(f"dropped peaks below {min_freq}: {np.round(w[w < min_freq], 3)}")
            return keep
        k += 1


def main():
    ap = argparse.ArgumentParser(description="Train a FAN on short-time data and compare with exact results.")
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--model", choices=["TFIM", "MFIM"], default="TFIM")
    ap.add_argument("--data", default="c_exact",
                    help="c_exact (computed here) or a key of data_<model>_N<N>.npz, e.g. c_clean, c_noisy, c_shots")
    ap.add_argument("--n_freqs", type=int, default=2, help="input frequencies (paper's counts fit 2 for N=3, 7 for N=8)")
    ap.add_argument("--min_freq", type=float, default=0.0,
                    help="ignore spectral peaks below this frequency, e.g. 1.0 for noisy data (fake slow peaks)")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--step", type=float, default=0.02, help="RK4 step (paper: 0.005)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_compare", action="store_true", help="skip compare.py at the end")
    args = ap.parse_args()

    torch.manual_seed(args.seed) #same FAN starting weights every run
    p = ising_params(args.N, args.model)
    labels = local_pauli_basis(args.N, args.model)

    #short-time training data, t = 0, 0.2, ..., 20
    if args.data == "c_exact":
        times = np.arange(round(T_TRAIN / DT) + 1) * DT
        c = ExactSystem(p, labels).coefficients(times)
    else:
        d = np.load(f"data_{args.model}_N{args.N}.npz")
        times, c = d["times"], d[args.data]
        assert list(d["basis"]) == labels, "data file basis does not match local_pauli_basis"

    #Neural ODE inputs: H_tr, h(0) and input frequencies from the data spectrum
    Htr, h0 = build_Htr(p, labels), build_h0(labels)
    w_raw = pick_frequencies(p, labels, c, args.n_freqs, args.min_freq)
    fan = FAN(len(labels), w_raw=w_raw)
    print(f"{args.model} N={args.N}: {len(labels)} Pauli strings, data={args.data}, "
          f"w_raw={np.round(w_raw, 3)}, FAN parameters={sum(q.numel() for q in fan.parameters())}")

    #train (Adam, lr 1e-3, 1000 iterations)
    t0 = time.time()
    losses = train(fan, Htr, h0, times, c, iters=args.iters, seed=args.seed,
                   log_every=max(1, args.iters // 20), step_size=args.step)
    print(f"training took {(time.time() - t0) / 60:.1f} min")

    #save in the same format as train.py so predict.py and compare.py can read it
    lowcut = f"_minfreq{args.min_freq:g}" if args.min_freq > 0 else "" #keep runs with and without the cut apart
    out = f"fan_{args.model}_N{args.N}_{args.data}{lowcut}.pt"
    torch.save({"state_dict": fan.state_dict(), "w_raw": w_raw, "labels": labels, "params": p,
                "dt": DT, "data_type": args.data, "losses": losses, "step_size": args.step,
                "min_freq": args.min_freq}, out)
    print("saved", out)

    #compare with exact results and make the figures
    if not args.no_compare:
        subprocess.run([sys.executable, "compare.py", out, "--step", str(args.step)], check=True)


if __name__ == "__main__":
    main()
