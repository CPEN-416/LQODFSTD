import numpy as np
import pennylane as qp
from pauli_basis import local_pauli_basis, to_pennylane
from quantum_circuit import IsingParams, ising_hamiltonian

def build_Htr(p: IsingParams, labels):
    wires = list(range(p.N))
    d = 2 ** p.N

    H = qp.matrix(ising_hamiltonian(p), wire_order=wires) # matrix rep of Hamiltonian
    matrices = [qp.matrix(to_pennylane(s), wire_order=wires) for s in labels] # matrix for each Pauli string

    n = len(labels)
    Htr = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            comm = matrices[i] @ matrices[j] - matrices[j] @ matrices[i] # [o_i, o_j]
            Htr[i, j] = -1j * np.trace(H @ comm) / d # formula for Htr on page 3

    return Htr.real # matrix is real (page 8), throwaway complex parts

if __name__ == "__main__":
    p = IsingParams(3, 1.0, 1.0, 0)
    labels = local_pauli_basis(3, model="TFIM")    
    Htr = build_Htr(p, labels)