"""

What this module does:
----------------------
1. Builds the TFIM Hamiltonian
2. Builds the Trotterized time-evolution circuits U(t) ~ exp(-iHt)
3. Builds the data acquisition circuit that measures one Pauli coeff using 2 variants (extending from paper)
    Variant a) uses 2N+1 qubit circuit and measures the ancilla (what was done in the paper) - "ancilla"
    Variant b) N-qubit circuit that samples random product eig states of sigma_i and weight by the eig value - "product"
4. Extract references for validation: exact Heisenberg evolution and exact noiseless Trotter evolution
5. The truncated local Pauli basis P_N^tr

"""

import pennylane as qp
import numpy as np
import matplotlib as plt

from dataclasses import dataclass
from typing import Optional, Sequence

# class for Ising parameters
@dataclass(frozen=True)
class IsingParams:
    N: int = 3 # number of qubits (one qubit for each fermion in the spin chain model)
    J: float = 1.0 # interaction coeff (-1 for anti-parallel spin preference, 1 for parallel spin preference)
    h: float = 1.0 # transverse coeff (can be 1 for integrable model, and 1.05 for chaotic model)
    m: float = 0.0 # transverse Z-portion coeff (only for MFIM)

# class for noise model options
@dataclass(frozen=True)
class NoiseModel:
    p1: float
    p2: float
    p_ro: float
    gamma: float

    @property
    def is_noiseless(self) -> bool:
        return self.p1 == self.p2 == self.p_ro == self.gamma == 0.0

NOISELESS = NoiseModel(0.0, 0.0, 0.0, 0.0)


# Hamiltonian constructor

def ising_hamiltonian(p: IsingParams, wires: Optional[Sequence] = None) -> qp.Hamiltonian:
   
    w = list(range(p.N)) if wires is None else list(wires) # enumerating wires and building contingency if none passed
    coeffs, ops = [], []
   
    for i in range(p.N - 1):
        coeffs.append(-p.J) # computing Pauli coeffs for interaction layer
        ops.append(qp.PauliZ(w[i]) @ qp.PauliZ(w[i+1])) # applying ZZ gates
    
    for i in range(p.N):
        coeffs.append(-p.h) # Pauli coeffs for X portion of field
        ops.append(qp.PauliX(w[i])) # applying X gates
        # adding MFIM terms if necessary
        if p.m:
           coeffs.append(-p.m) # Pauli coeffs for Z portion of field
           ops.append(qp.PauliZ(w[i])) # applying Z gates 
        
    return qp.Hamiltonian(coeffs, ops)


# Trotter evolution functions

def transverse_layer(p: IsingParams, wires, tau: float, noise: NoiseModel = NOISELESS, reverse: bool = False) -> None:

    ops = [(qp.RX, p.h), (qp.RZ, p.m)] # operators for case of TFIM and MFIM
    
    for w in wires:
        for gate, c in (reversed(ops) if reverse else ops):
            if c:
                gate(-2.0*c*tau, wires=w) # applying gates in appropriate order

def interaction_layer(p: IsingParams, wires, tau: float, noise: NoiseModel = NOISELESS) -> None:
    
    # applying the ZZ gates in even- then odd-bond bricks
    for start in (0, 1):
        for i in range(start, p.N - 1, 2):
            qp.IsingZZ(-2.0*p.J*tau, wires=[wires[i], wires[i+1]])

def trotter_step(p: IsingParams, dt: float, wires=None, order: int = 1, noise: NoiseModel = NOISELESS) -> None:
    
    # Order 1: transverse field applied before interaction
    # Order 2: mirrored, error is O(dt^3)/step

    w = list(range(p.N)) if wires is None else list(wires)

    if order == 1:
        transverse_layer(p, w, dt, noise)
        interaction_layer(p, w, dt, noise)
    elif order == 2:
        transverse_layer(p, w, dt/2, noise)
        interaction_layer(p, w, dt, noise)
        transverse_layer(p, w, dt/2, noise, reverse=True)
    else:
        raise ValueError("order must be 1 or 2")

    # applying amplitude damping if necessary
    if noise.gamma:
        for q in w:
            qp.AmplitudeDamping(noise.gamma, wires=q)


# helper function to determine the integer number of Trotter steps
def n_steps(t: float, dt: float) -> int:
    n = int(round(t/dt))
    if not np.isclose(n*dt, t):
        raise ValueError(f"t={t} is not a multiple of dt={dt}")
    return n

# helper function to evolve the system with n_steps
def evolve(p: IsingParams, t: float, dt: float = 0.2, wires=None, order: int = 1, noise: NoiseModel = NOISELESS) -> None:
    for _ in range(n_steps(t, dt)):
        trotter_step(p, dt, wires, order, noise)

