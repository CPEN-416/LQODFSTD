import numpy as np
import pennylane as qp
from pauli_basis import local_pauli_basis, to_pennylane
from quantum_circuit import IsingParams, ising_hamiltonian

def build_Htr(p: IsingParams, labels):
    """
    Builds the H_tr matrix to be used for the differential equation. 
    Htr_ij = iTr(H[o_i, o_j])/d

    Args:
        p: Ising Parameters for size
        labels: Pauli strings that define o_i 
    
    Returns:
        N x N matrix 
    """
    wires = list(range(p.N))
    d = 2 ** p.N

    H = qp.matrix(ising_hamiltonian(p), wire_order=wires) # matrix rep of Hamiltonian
    matrices = [qp.matrix(to_pennylane(s), wire_order=wires) for s in labels] # matrix for each Pauli string

    n = len(labels)
    Htr = np.zeros((n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            comm = matrices[i] @ matrices[j] - matrices[j] @ matrices[i] # [o_i, o_j]
            Htr[i, j] = -1j * np.trace(H @ comm) / d 

    return Htr.real # matrix is real (page 8), throwaway complex parts

def build_h0(labels):
    """
    Build h(0) for the differential equation. This assumes that the operator is O_X = sum X_i as done in the paper

    Args:
        labels: Pauli strings
    
    Returns: 
        h(0) array 
    """
    h0 = np.array([1.0 if s.replace("I", "") == "X" else 0.0 for s in labels])
    return h0

if __name__ == "__main__":
    p = IsingParams(3, 1.0, 1.0, 0)
    labels = local_pauli_basis(3, model="TFIM")    
    Htr = build_Htr(p, labels)
    h0 = build_h0(labels)