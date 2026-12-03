"""
Exact (noiseless, no Trotter error) reference data from exact diagonalization.

The paper trains its main numerical results (Fig. 3) on exact data:
"The FAN is trained on short-time data t in [0, 20] from exact diagonalization".
This module computes those exact values, plus the exact correlation function C(t)
used as the ground truth in the comparison plots.

Quantities (O_X = sum_i X_i, d = 2^N):
    c_i(t) = Tr[O_X(t) sigma_i] / d,         O_X(t) = e^{iHt} O_X e^{-iHt}
    C(t)   = <Omega| O_X(t) O_X |Omega>      (full correlation, no truncation)

Run from the command line to write a training data file in the same format as
data_generator.py, with the exact coefficients stored under the key "c_exact":

    python exact_data.py --N 3 --model TFIM
    python exact_data.py --N 8 --model TFIM

Dense matrices of size 2^N x 2^N are used, so this is meant for N <= ~10.
"""

import argparse
import numpy as np
import pennylane as qp

from pauli_basis import local_pauli_basis, to_pennylane
from quantum_circuit import IsingParams, ising_hamiltonian

# Paper Eq. (S9) parameters for the two models (J = 1 in both)
MODEL_PARAMS = {"TFIM": dict(J=1.0, h=1.0, m=0.0),
                "MFIM": dict(J=1.0, h=-1.05, m=0.5)}


def ising_params(N: int, model: str) -> IsingParams:
    """Return the paper's IsingParams for an N-spin TFIM or MFIM chain."""
    return IsingParams(N=N, **MODEL_PARAMS[model])


def model_name(p: IsingParams) -> str:
    """Guess the model name from its parameters (m = 0 means TFIM)."""
    return "TFIM" if p.m == 0 else "MFIM"


class ExactSystem:
    """Exact diagonalization of one Ising chain, reused for all exact quantities.

    Args:
        p: Ising parameters.
        labels: Pauli strings of the truncated basis (from local_pauli_basis).
    """

    def __init__(self, p: IsingParams, labels):
        wires = list(range(p.N))
        self.p, self.labels, self.d = p, list(labels), 2 ** p.N
        H = qp.matrix(ising_hamiltonian(p), wire_order=wires)
        self.E, self.V = np.linalg.eigh(H)                 # H = V diag(E) V^dag
        O = sum(qp.matrix(qp.PauliX(i), wire_order=wires) for i in wires)
        self.O_eig = self.V.conj().T @ O @ self.V           # O_X in the energy basis
        # Pauli strings in the energy basis, so evolution is just phases
        self.sig_eig = [self.V.conj().T @ qp.matrix(to_pennylane(s), wire_order=wires) @ self.V
                        for s in self.labels]

    def coefficients(self, times) -> np.ndarray:
        """Exact c_i(t) for every time; shape (len(times), len(labels))."""
        out = np.zeros((len(times), len(self.labels)))
        for k, t in enumerate(times):
            ph = np.exp(1j * self.E * t)                    # e^{iE t}
            Ot = (ph[:, None] * self.O_eig) * ph.conj()[None, :]   # e^{iHt} O e^{-iHt} (energy basis)
            # Tr[O(t) sigma]/d, using Tr[A B] = sum_ab A_ab B_ba
            out[k] = [np.sum(Ot * s.T).real / self.d for s in self.sig_eig]
        return out

    def correlation(self, times) -> np.ndarray:
        """Exact full C(t) = <Omega|O_X(t) O_X|Omega> = sum_n |<n|O|Omega>|^2 e^{-i(E_n - E_0)t}."""
        w, gaps = self.spectral_weights()
        return np.array([np.sum(w * np.exp(-1j * gaps * t)) for t in times])

    def spectral_weights(self):
        """Weights |<n|O_X|Omega>|^2 and excitation energies E_n - E_0 (the exact spectrum lines)."""
        return np.abs(self.O_eig[:, 0]) ** 2, self.E - self.E[0]

    def ground_state(self) -> np.ndarray:
        """Ground state |Omega> in the computational basis."""
        return self.V[:, 0]


def main():
    ap = argparse.ArgumentParser(description="Write exact training data c_exact(t) for t in [0, T].")
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--model", choices=list(MODEL_PARAMS), default="TFIM")
    ap.add_argument("--dt", type=float, default=0.2)      # paper: delta t = 0.2
    ap.add_argument("--T", type=float, default=20.0)      # paper: training window t in [0, 20]
    args = ap.parse_args()

    p = ising_params(args.N, args.model)
    labels = local_pauli_basis(args.N, args.model)
    times = np.arange(round(args.T / args.dt) + 1) * args.dt   # 0, 0.2, ..., 20 (101 points)
    c = ExactSystem(p, labels).coefficients(times)

    out = f"data_{args.model}_N{args.N}_exact.npz"
    np.savez(out, c_exact=c, times=times, basis=np.array(labels))
    print(f"{args.model} N={args.N}: {len(labels)} Pauli strings x {len(times)} times -> {out}")


if __name__ == "__main__":
    main()
