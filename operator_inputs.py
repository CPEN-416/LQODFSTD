"""
Creates the inputs for the FAN/ODE before the training phase
"""
import numpy as np
import pennylane as qp
from scipy.signal import find_peaks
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
    Build h(0) for the differential equation, which is the initial operator, which in the paper is O_X = sum X_i

    Args:
        labels: Pauli strings
    
    Returns: 
        h(0) array 
    """
    h0 = np.array([1.0 if s.replace("I", "") == "X" else 0.0 for s in labels])
    return h0

def extract_w_raw(p: IsingParams, labels, c, dt, n_freqs):
    """
    Extract the raw frequencies from training data
    Using formula C(t) = ⟨Ω| O(t)O(0)|Ω⟩ and then taking the peaks of the Fourier spectrum of Im C(t)

    Args:
        p: Ising parameters for size
        labels: pauli strings
        c: weights of pauli strings for operator
        dt: step length
        n_freqs: number of desired frequencies from FT
    
    Returns:
        A array of the n_freqs tallest spectral peaks
    """

    wires = list(range(p.N))

    # ground state of Hamiltonian
    H = qp.matrix(ising_hamiltonian(p), wire_order=wires)
    vals, vecs = np.linalg.eigh(H)
    omega = vecs[:, 0]

    O_X = sum(qp.matrix(qp.PauliX(i), wire_order=wires) for i in wires) # O(0) = O_X = sum X_i
    sigmas = np.array([qp.matrix(to_pennylane(s), wire_order=wires) for s in labels])

    c = np.asarray(c)
    C = np.zeros(len(c), dtype=complex)
    for k in range(len(c)):
        O_tr = np.tensordot(c[k], sigmas, axes=1)  # O_tr(t) = sum_i c(t)o_i
        C[k] = omega.conj() @ O_tr @ O_X @ omega   # C(t) = ⟨Ω| O_tr(t)O(0)|Ω⟩
 
    y = C.imag # use only imaginary components, will give same result
    y_full = np.concatenate([-y[:0:-1], y]) # Im C is odd so can flip it
 
    n_pad = 2**14 # for finer precision
    F = np.fft.rfft(y_full, n=n_pad) * dt
    freqs = 2 * np.pi * np.fft.rfftfreq(n_pad, d=dt)
    S = np.abs(F)

    # get n_freqs peaks
    peaks, _ = find_peaks(S, prominence=0.05 * S.max())
    tallest = peaks[np.argsort(S[peaks])[::-1][:n_freqs]] 
    if len(tallest) < n_freqs:
        print(f"WARNING: found only {len(tallest)} peaks, asked for {n_freqs}")

    return np.sort(freqs[tallest])

if __name__ == "__main__":
    p = IsingParams(3, 1.0, 1.0, 0)
    labels = local_pauli_basis(3, model="TFIM")    
    Htr = build_Htr(p, labels)
    h0 = build_h0(labels)