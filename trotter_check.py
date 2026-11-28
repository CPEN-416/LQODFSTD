"""
Trotter check: how close is the step-by-step (Trotterized) evolution to the exact one?

What this script does:
----------------------
For the N=3 Ising chain (integrable TFIM and chaotic MFIM) it computes the
Pauli coefficients c_i(t) = Tr[O(t) sigma_i] / 2^N of O = sum_i X_i in two ways:
  * exact:   O(t) = e^{iHt} O e^{-iHt}, from the full Hamiltonian matrix
  * Trotter: O(t) = U^dag O U, where U is built from the gates in quantum_circuit.py
and reports the Trotter error = largest |c_trotter - c_exact| over all Pauli
strings in the truncated basis and all times t in [0, 20] (the training window).

Outputs (saved to figures/):
  trotter_check.png   four panels:
    (a, b) error vs step size dt for 1st and 2nd order, TFIM and MFIM.
           Expected slopes: error ~ dt (1st order) and ~ dt^2 (2nd order).
    (c)    error vs time at the paper's setting (dt = 0.2, 1st order)
    (d)    one coefficient over time, exact vs Trotter, to show what the error looks like

Run:  python trotter_check.py
"""

import os
import numpy as np
import pennylane as qp
import matplotlib
matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt

from quantum_circuit import IsingParams, ising_hamiltonian, trotter_step
from pauli_basis import local_pauli_basis, to_pennylane

N = 3
T_TRAIN = 20.0                       # paper's training window t in [0, 20]
DTS = [0.4, 0.2, 0.1, 0.05, 0.025]   # step sizes to sweep (all divide 20 exactly)
MODELS = {                           # paper Eq. S9 parameters
    "TFIM": IsingParams(N=N, J=1.0, h=1.0, m=0.0),
    "MFIM": IsingParams(N=N, J=1.0, h=-1.05, m=0.5),
}
BLUE, ORANGE = "#257de0", "#f47230"  # colours for 1st and 2nd order (or TFIM / MFIM)
WIRES = list(range(N))
D = 2 ** N


def setup(p: IsingParams, model: str):
    """Return (H matrix, O matrix, list of Pauli-string matrices, labels) for one model."""
    labels = local_pauli_basis(N, model)
    H = qp.matrix(ising_hamiltonian(p), wire_order=WIRES)
    O = sum(qp.matrix(qp.PauliX(i), wire_order=WIRES) for i in WIRES)   # O_X = sum X_i
    sigmas = [qp.matrix(to_pennylane(s), wire_order=WIRES) for s in labels]
    return H, O, sigmas, labels


def coefficients(U, O, sigmas):
    """Pauli coefficients c_i = Tr[U^dag O U sigma_i] / d for one evolution matrix U."""
    Ot = U.conj().T @ O @ U                           # Heisenberg picture O(t)
    return np.array([np.trace(Ot @ s).real / D for s in sigmas])


def exact_series(H, O, sigmas, times):
    """Exact c_i(t) for every time, using the eigendecomposition of H (U = V e^{-iEt} V^dag)."""
    E, V = np.linalg.eigh(H)
    out = []
    for t in times:
        U = V @ np.diag(np.exp(-1j * E * t)) @ V.conj().T
        out.append(coefficients(U, O, sigmas))
    return np.array(out)                              # shape (n_times, n_strings)


def trotter_series(p, O, sigmas, dt, order, n_steps):
    """Trotter c_i(t) at t = 0, dt, 2dt, ..., n_steps*dt, reusing one step's matrix."""
    step = qp.matrix(lambda: trotter_step(p, dt, WIRES, order), wire_order=WIRES)()
    U = np.eye(D, dtype=complex)
    out = [coefficients(U, O, sigmas)]
    for _ in range(n_steps):
        U = step @ U                                  # one more Trotter step
        out.append(coefficients(U, O, sigmas))
    return np.array(out)


def max_error(p, model, dt, order):
    """Largest |c_trotter - c_exact| over the basis and all times in [0, T_TRAIN]."""
    H, O, sigmas, _ = setup(p, model)
    n = int(round(T_TRAIN / dt))
    times = np.arange(n + 1) * dt
    return np.abs(trotter_series(p, O, sigmas, dt, order, n) - exact_series(H, O, sigmas, times)).max()


def main():
    os.makedirs("figures", exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))

    # (a, b) error vs dt, both orders, one panel per model
    print("Max Trotter error over t in [0, 20]:")
    for ax, (model, p) in zip(axes[0], MODELS.items()):
        for order, colour, marker in [(1, BLUE, "o"), (2, ORANGE, "s")]:
            errs = [max_error(p, model, dt, order) for dt in DTS]
            slope = np.polyfit(np.log(DTS), np.log(errs), 1)[0]   # fitted power of dt
            print(f"  {model} order {order}: " + ", ".join(f"dt={d}: {e:.4f}" for d, e in zip(DTS, errs))
                  + f"  -> slope {slope:.2f}")
            ax.loglog(DTS, errs, marker=marker, color=colour, lw=2, ms=7,
                      label=f"order {order} (slope {slope:.2f})")
        ax.axvline(0.2, color="#999999", lw=1, ls=":")              # paper's step size
        ax.text(0.2, ax.get_ylim()[0] * 1.3, " paper dt", color="#666666", fontsize=8)
        ax.set_xticks(DTS)                                          # plain tick labels at the swept dts
        ax.set_xticklabels([str(d) for d in DTS])
        ax.minorticks_off()
        ax.set_title(f"({'a' if model == 'TFIM' else 'b'}) {model}: error vs step size")
        ax.set_xlabel("Trotter step dt")
        ax.set_ylabel("max |c_trotter - c_exact|, t in [0, 20]")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        ax.legend(frameon=False)

    # (c) error vs time at the paper's setting: dt = 0.2, 1st order
    ax = axes[1, 0]
    dt, n = 0.2, int(round(T_TRAIN / 0.2))
    times = np.arange(n + 1) * dt
    for (model, p), colour in zip(MODELS.items(), (BLUE, ORANGE)):
        H, O, sigmas, _ = setup(p, model)
        err_t = np.abs(trotter_series(p, O, sigmas, dt, 1, n) - exact_series(H, O, sigmas, times)).max(axis=1)
        ax.plot(times, err_t, color=colour, lw=2, label=model)
    ax.set_title("(c) Error vs time at paper setting (dt = 0.2, 1st order)")
    ax.set_xlabel("time t")
    ax.set_ylabel("max |c_trotter - c_exact| over basis")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False)

    # (d) one coefficient over time, TFIM, exact vs Trotter (dt = 0.2, 1st order)
    ax = axes[1, 1]
    p = MODELS["TFIM"]
    H, O, sigmas, labels = setup(p, "TFIM")
    k = labels.index("ZZI")                           # a two-qubit coefficient (paper Fig. 3a shows Z2Z1)
    fine = np.linspace(0, T_TRAIN, 401)
    ax.plot(fine, exact_series(H, O, sigmas, fine)[:, k], color="#191919", lw=2, label="exact")
    ax.plot(times, trotter_series(p, O, sigmas, dt, 1, n)[:, k], color=BLUE, lw=0,
            marker="o", ms=4, label="Trotter (dt = 0.2, order 1)")
    ax.set_title("(d) TFIM coefficient of ZZI over time")
    ax.set_xlabel("time t")
    ax.set_ylabel("c_ZZI(t)")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_ylim(-0.1, 1.1)                            # leave headroom for the legend
    ax.legend(frameon=False, loc="upper center", ncol=2)

    fig.tight_layout()
    fig.savefig("figures/trotter_check.png", dpi=200)
    print("Saved figures/trotter_check.png")


if __name__ == "__main__":
    main()
