#Exact reference data from exact diagonalization (no Trotter error, no noise)
#
#The paper trains Fig. 3 on exact data, so this gives the same c_i(t), and also the full C(t) used as the ground truth.
#   c_i(t) = Tr[O_X(t) sigma_i] / d
#   C(t) = <Omega| O_X(t) O_X |Omega>
#
#Run: python exact_data.py --N 3 --model TFIM   (writes c_exact to data_<model>_N<N>_exact.npz)
#Uses dense 2^N x 2^N matrices, so only for small N (about 10 or less)

import argparse
import numpy as np
import pennylane as qp

from pauli_basis import local_pauli_basis, to_pennylane
from quantum_circuit import IsingParams, ising_hamiltonian

#eq S9 parameters for both models
MODEL_PARAMS = {"TFIM": dict(J=1.0, h=1.0, m=0.0),
                "MFIM": dict(J=1.0, h=-1.05, m=0.5)}


def ising_params(N: int, model: str) -> IsingParams: #gets the paper's Ising parameters for a TFIM or MFIM chain
    return IsingParams(N=N, **MODEL_PARAMS[model])


def model_name(p: IsingParams) -> str: #gets the model name from its parameters (m = 0 means TFIM)
    return "TFIM" if p.m == 0 else "MFIM"


class ExactSystem: #exact diagonalization of one Ising chain, reused for all the exact values

    def __init__(self, p: IsingParams, labels):
        wires = list(range(p.N))
        self.p, self.labels, self.d = p, list(labels), 2 ** p.N
        H = qp.matrix(ising_hamiltonian(p), wire_order=wires)
        self.E, self.V = np.linalg.eigh(H) #H = V diag(E) V^dag
        O = sum(qp.matrix(qp.PauliX(i), wire_order=wires) for i in wires)
        self.O_eig = self.V.conj().T @ O @ self.V #O_X in the energy basis
        #Pauli strings in the energy basis, so time evolution is just phases
        self.sig_eig = [self.V.conj().T @ qp.matrix(to_pennylane(s), wire_order=wires) @ self.V
                        for s in self.labels]

    def coefficients(self, times) -> np.ndarray: #exact Pauli coefficients c_i(t)
        out = np.zeros((len(times), len(self.labels)))
        for k, t in enumerate(times):
            ph = np.exp(1j * self.E * t) #e^{iEt}
            Ot = (ph[:, None] * self.O_eig) * ph.conj()[None, :] #e^{iHt} O e^{-iHt} in the energy basis
            #Tr[O(t) sigma]/d, using Tr[A B] = sum_ab A_ab B_ba
            out[k] = [np.sum(Ot * s.T).real / self.d for s in self.sig_eig]
        return out

    #exact full correlation function C(t) = sum_n |<n|O|Omega>|^2 e^{-i(E_n - E_0)t}
    def correlation(self, times) -> np.ndarray:
        w, gaps = self.spectral_weights()
        return np.array([np.sum(w * np.exp(-1j * gaps * t)) for t in times])

    def spectral_weights(self): #exact spectrum lines: weights |<n|O_X|Omega>|^2 and excitation energies E_n - E_0
        return np.abs(self.O_eig[:, 0]) ** 2, self.E - self.E[0]

    def ground_state(self) -> np.ndarray: #ground state |Omega> in the computational basis
        return self.V[:, 0]


def main():
    ap = argparse.ArgumentParser(description="Write exact training data c_exact(t) for t in [0, T].")
    ap.add_argument("--N", type=int, default=3)
    ap.add_argument("--model", choices=list(MODEL_PARAMS), default="TFIM")
    ap.add_argument("--dt", type=float, default=0.2) #paper: dt = 0.2
    ap.add_argument("--T", type=float, default=20.0) #paper: training window t in [0, 20]
    args = ap.parse_args()

    p = ising_params(args.N, args.model)
    labels = local_pauli_basis(args.N, args.model)
    times = np.arange(round(args.T / args.dt) + 1) * args.dt #0, 0.2, ..., 20 (101 points)
    c = ExactSystem(p, labels).coefficients(times)

    out = f"data_{args.model}_N{args.N}_exact.npz"
    np.savez(out, c_exact=c, times=times, basis=np.array(labels))
    print(f"{args.model} N={args.N}: {len(labels)} Pauli strings x {len(times)} times -> {out}")


if __name__ == "__main__":
    main()
