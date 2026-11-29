"""

What this module does:
----------------------
1. Builds the Ising Hamiltonian (TFIM, or MFIM when m != 0)
2. Builds the Trotterized time-evolution circuits U(t) ~ exp(-iHt)
3. Builds the data acquisition circuit that measures one Pauli coeff c_i(t) (modes):
    "bell"       2N+1 qubits: Bell pairs make the system maximally mixed, then an ancilla
                 prepares rho_i = (I + sigma_i)/d (what was done in the paper)
    "depolarize" N+1 qubits: same ancilla circuit, maximally mixed state from a full
                 depolarizing channel (only possible in simulation)
    "product"    N qubits: samples product eigenstates of sigma_i and weights by the eigenvalue
4. series(): efficient c_i(t) on a whole time grid using per-Trotter-step snapshots

The truncated local Pauli basis P_N^tr lives in pauli_basis.py.

"""
from __future__ import annotations

import pennylane as qp
import numpy as np
from scipy.linalg import expm

from dataclasses import dataclass
from functools import reduce
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence

Sites = Dict[int, str]

# class for Ising parameters
@dataclass(frozen=True)
class IsingParams:
    N: int = 3 # number of qubits (one qubit for each fermion in the spin chain model)
    J: float = 1.0 # interaction coeff (-1 for anti-parallel spin preference, 1 for parallel spin preference)
    h: float = 1.0 # transverse coeff (1 for integrable TFIM, -1.05 for chaotic MFIM)
    m: float = 0.0 # transverse Z-portion coeff (only for MFIM)

# class for noise model options
@dataclass(frozen=True)
class NoiseModel:
    p1: float # depolarizing error after 1-qubit gate
    p2: float # depolarizing error after 2-qubit gate
    p_ro: float # readout bit flip error
    gamma: float # damping per Trotter step

    @property
    def is_noiseless(self) -> bool:
        return self.p1 == self.p2 == self.p_ro == self.gamma == 0.0

NOISELESS = NoiseModel(0.0, 0.0, 0.0, 0.0)

# noise generation functions
def noise_1qubit(noise: NoiseModel, w) -> None:
    if noise.p1:
        qp.DepolarizingChannel(noise.p1, wires=w)

_PAULI_1Q = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]

def two_qubit_depolarizing_kraus(p: float) -> List[np.ndarray]:
    # rho -> (1-p) rho + p/15 sum_{P != II} P rho P  (P runs over the 15 non-identity 2-qubit Paulis)
    kraus = [np.sqrt(1 - p) * np.eye(4, dtype=complex)]
    for a, b in product(range(4), repeat=2):
        if a or b:
            kraus.append(np.sqrt(p / 15) * np.kron(_PAULI_1Q[a], _PAULI_1Q[b]))
    return kraus

def noise_2qubit(noise: NoiseModel, w1, w2) -> None:
    if noise.p2:
        qp.QubitChannel(two_qubit_depolarizing_kraus(noise.p2), wires=[w1, w2])

def pauli_name(sigma: Sites) -> str:
    # {0: "Y", 1: "Y"} -> "Y0Y1" (used for progress printing)
    return "".join(f"{P}{k}" for k, P in sorted(sigma.items())) or "I"

#-------------------------#
# Hamiltonian constructor #
#-------------------------#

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

#-----------------------------#
# Trotter evolution functions #
#-----------------------------#

def transverse_layer(p: IsingParams, wires, tau: float, noise: NoiseModel = NOISELESS, reverse: bool = False) -> None:

    ops = [(qp.RX, p.h), (qp.RZ, p.m)] # operators for case of TFIM and MFIM
    
    for w in wires:
        for gate, c in (reversed(ops) if reverse else ops):
            if c:
                gate(-2.0*c*tau, wires=w) # applying gates in appropriate order
                noise_1qubit(noise, w)

def interaction_layer(p: IsingParams, wires, tau: float, noise: NoiseModel = NOISELESS) -> None:

    # applying the ZZ gates in even- then odd-bond bricks
    for start in (0, 1):
        for i in range(start, p.N - 1, 2):
            qp.IsingZZ(-2.0*p.J*tau, wires=[wires[i], wires[i+1]])
            noise_2qubit(noise, wires[i], wires[i+1])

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

#---------------------------------------------------#
# Initial state preparation rho_i = (I + sigma_i)/d #
#---------------------------------------------------#

CTRL = {"X": qp.CNOT, "Y": qp.CY, "Z": qp.CZ}

def prep_ancilla_rho(sigma: Sites, sys, anc, env, noise: NoiseModel) -> None:
    
    # make sys maximally mixed (Bell pairs if env given, else full depolarizing), the H - ctrl sigma - H on ancilla qubit
    
    if env is not None:
        for e, s in zip(env, sys):
            qp.Hadamard(e)
            noise_1qubit(noise, e)
            qp.CNOT([e,s])
            noise_2qubit(noise, e, s)
    else:
        for s in sys:
            qp.DepolarizingChannel(0.75, wires=s)

    qp.Hadamard(anc)
    noise_1qubit(noise, anc)

    for site, P in sorted(sigma.items()):
        CTRL[P](wires=[anc, sys[site]])
        noise_2qubit(noise, anc, sys[site])

    qp.Hadamard(anc)
    noise_1qubit(noise, anc)

def prep_eigenstate(P: str, bit: int, w, noise: NoiseModel) -> None:
    if bit:
        qp.PauliX(w)
        noise_1qubit(noise, w)
    if P == "X":
        qp.Hadamard(w)
        noise_1qubit(noise, w)
    elif P == "Y":
        qp.Hadamard(w)
        noise_1qubit(noise, w)
        qp.S(w)
        noise_1qubit(noise, w)

def measure_basis_and_readout(sys, extra, noise: NoiseModel) -> None:

    # rotate the system to the X basis and apply readout bit flips on everything measured

    for s in sys:
        qp.Hadamard(s)
        noise_1qubit(noise, s)
    
    if noise.p_ro:
        for w in list(sys) + list(extra):
            qp.BitFlip(noise.p_ro, wires=w)

#------------------------#
# Coefficient estimators #
#------------------------#

class CoefficientCircuit:

    # builds and runs the circuit for c_i(t)

    def __init__(self, p: IsingParams, mode: str = "depolarize", noise: NoiseModel = NOISELESS, shots: Optional[int] = None, 
                 dt: float = 0.2, order: int = 1, estimator: str = "sign", n_bitstrings: Optional[int] = None, device: str = "default.mixed", seed: Optional[int] = None):

        self.p, self.mode, self.noise, self.shots = p, mode, noise, shots
        self.dt, self.order, self.estimator, self.n_bitstrings = dt, order, estimator, n_bitstrings
        self.rng = np.random.default_rng(seed)
        N = p.N
        self.sys = list(range(N))

        if mode == "bell":
            self.env, self.anc = list(range(N, 2*N)), 2*N
        elif mode == "depolarize":
            self.env, self.anc = None, N
        elif mode == "product":
            self.env, self.anc = None, None
        else:
            raise ValueError(mode)

        n_wires = N + (N if mode == "bell" else 0) + (0 if mode == "product" else 1)
        self.n_wires = n_wires
        dev = qp.device(device, wires=n_wires, seed=seed) if device == "default.mixed" else qp.device(device, wires=n_wires)
        self.ancilla_qnode = qp.set_shots(qp.QNode(self.ancilla_circuit, dev), shots)
        self.product_qnode = qp.set_shots(qp.QNode(self.product_circuit, dev), shots)

    # circuits

    def ancilla_circuit(self, sigma: Sites, t: float):
        
        prep_ancilla_rho(sigma, self.sys, self.anc, self.env, self.noise)
        evolve(self.p, t, self.dt, self.sys, self.order, self.noise)
        measure_basis_and_readout(self.sys, [self.anc], self.noise)

        if self.estimator == "sign":
            return [qp.expval(qp.Z(self.anc) @ qp.Z(s)) for s in self.sys]
        P0 = qp.Projector([0], wires=self.anc)
        return [qp.expval(P0)] + [qp.expval(P0 @ qp.Z(s)) for s in self.sys]

    def product_circuit(self, sigma: Sites, bits: Sequence[int], t: float):

        for j in self.sys:
            prep_eigenstate(sigma.get(j, "Z"), bits[j], j, self.noise)
        
        evolve(self.p, t, self.dt, self.sys, self.order, self.noise)
        measure_basis_and_readout(self.sys, [], self.noise)
        return [qp.expval(qp.Z(s)) for s in self.sys]

    def draw(self, sigma: Sites, t: float, bits=None) -> str:
        if self.mode == "product":
            return qp.draw(self.product_qnode)(sigma, bits or [0] * self.p.N, t)
        return qp.draw(self.ancilla_qnode)(sigma, t)

    # estimator

    def __call__(self, sigma: Sites, t: float) -> float:
        
        if self.mode != "product":
            r = np.asanyarray(self.ancilla_qnode(sigma, t), dtype=float)
            if self.estimator == "sign":
                return float(r.sum())
            return  float(r[1:].sum() / r[0])

        N = self.p.N

        if self.n_bitstrings is None:
            bitstrings = list(product((0,1), repeat=N))
        else:
            bitstrings = [tuple(self.rng.integers(0, 2, N)) for _ in range(self.n_bitstrings)]

        acc = 0.0

        for bits in bitstrings:
            sign = np.prod([(-1)**bits[j] for j in sigma])
            acc += sign*float(np.sum(self.product_qnode(sigma, list(bits), t)))
        
        return acc / len(bitstrings)

    def estimate_with_error(self, sigma: Sites, t: float, shots: int):

        if self.mode == "product":
            raise NotImplementedError("use ancilla modes for per-shot error bars")

        wires = self.sys + [self.anc]

        def circ(sigma, t):
            prep_ancilla_rho(sigma, self.sys, self.anc, self.env, self.noise)
            evolve(self.p, t, self.dt, self.sys, self.order, self.noise)
            measure_basis_and_readout(self.sys, [self.anc], self.noise)
            return qp.sample(wires=wires)

        dev = qp.device("default.mixed", wires=self.n_wires, seed=int(self.rng.integers(2**31)))
        samples = np.asarray(qp.set_shots(qp.QNode(circ, dev), shots)(sigma, t))
        ox = np.sum(1-2*samples[:,:-1], axis=1) # sum_j (-1)^{b_j}
        a = samples[:,-1]
        vals = ox*(1-2*a) if self.estimator == "sign" else ox[a == 0]
        return float(vals.mean()), float(vals.std(ddof=1)) / np.sqrt(len(vals))


    def snapshot_ancilla(self, sigma: Sites, n_max: int):
        prep_ancilla_rho(sigma, self.sys, self.anc, self.env, self.noise)
        qp.Snapshot(tag="0")

        for n in range(1, n_max+1):
            trotter_step(self.p, self.dt, self.sys, self.order, self.noise)
            qp.Snapshot(tag=str(n))

        return qp.expval(qp.Z(self.sys[0]))

    def snapshot_product(self, sigma: Sites, bits, n_max: int):
        for j in self.sys:
            prep_eigenstate(sigma.get(j, "Z"), bits[j], j, self.noise)
        qp.Snapshot(tag="0")

        for n in range(1, n_max+1):
            trotter_step(self.p, self.dt, self.sys, self.order, self.noise)
            qp.Snapshot(tag=str(n))
        
        return qp.expval(qp.Z(self.sys[0]))
        
    def outcome_probs(self, rho: np.ndarray) -> np.ndarray:

        n = self.n_wires
        keep = self.sys + ([] if self.anc is None else [self.anc])
        r = np.asarray(rho).reshape((2,)*(2*n))
        drop = [w for w in range(n) if w not in keep]

        for k, w in enumerate(sorted(drop)):
            ax = w - k
            r = np.trace(r, axis1=ax, axis2=ax + r.ndim // 2)

        m = len(keep)
        # Hadamard on every system qubit (X-basis readout), identity on the ancilla if present
        Hs = reduce(np.kron, [np.array([[1,1],[1,-1]])/np.sqrt(2)]*self.p.N + ([] if self.anc is None else [np.eye(2)]))
        r = r.reshape((2**m, 2**m))
        probs = np.real(np.diag(Hs @ r @ Hs.T.conj())).reshape((2,)*m).clip(min=0)
        q_sys = 2*self.noise.p1 / 3
        q_sys = q_sys + self.noise.p_ro - 2*q_sys*self.noise.p_ro
        flips = [q_sys]*self.p.N + ([self.noise.p_ro] if self.anc is not None else [])

        for ax, q in enumerate(flips):
            if q:
                probs = (1-q)*probs + q*np.flip(probs, axis=ax)

        return probs

    def values(self):

        m = self.p.N + (0 if self.anc is None else 1)
        bits = np.indices((2,)*m)
        ox = sum(1-2*bits[j] for j in range(self.p.N))
        
        if self.anc is None:
            return ox, np.ones_like(ox, bool)

        a = bits[-1]

        if self.estimator == "sign":
            return ox*(1-2*a), np.ones_like(ox, bool)

        return ox, a == 0

    def estimate(self, probs, shots):
        vals, mask = self.values()
        p, v = probs[mask].ravel(), vals[mask].ravel()

        if shots is None:
            return float(p @ v / p.sum()), 0.0

        allp = probs.ravel() / probs.sum()
        counts = self.rng.multinomial(shots, allp).reshape(probs.shape)[mask].ravel()
        nk = counts.sum()
        mean = counts @ v / nk

        return float(mean), float(np.sqrt((counts @ (v - mean)**2) / (nk - 1) / nk))
    
    def series(self, basis: List[Sites], times: Iterable[float], shots: Optional[int] = None, progress: bool = False, return_error: bool = False):

        shots = self.shots if shots is None else shots
        times = list(times)
        idx = [n_steps(t, self.dt) for t in times]
        n_max = max(idx)
        out, err = np.zeros((len(times), len(basis))), np.zeros((len(times), len(basis)))

        for k, s in enumerate(basis):
            if self.mode != "product":
                snaps = qp.snapshots(qp.QNode(self.snapshot_ancilla, self.ancilla_qnode.device))(s, n_max)
                
                for j, n in enumerate(idx):
                    out[j,k], err[j,k] = self.estimate(self.outcome_probs(snaps[str(n)]), shots)
           
            else:
                bitstrings = (list(product((0,1), repeat=self.p.N)) if self.n_bitstrings is None else [tuple(self.rng.integers(0, 2, self.p.N)) for _ in range(self.n_bitstrings)])
                
                for bits in bitstrings:
                    sign = np.prod([(-1)**bits[j] for j in s])
                    snaps = qp.snapshots(qp.QNode(self.snapshot_product, self.product_qnode.device))(s, list(bits), n_max)
                   
                    for j, n in enumerate(idx):
                        e, se = self.estimate(self.outcome_probs(snaps[str(n)]), shots)
                        out[j,k] += sign*e / len(bitstrings)
                        err[j,k] += se**2 / len(bitstrings)**2

                err[:,k] = np.sqrt(err[:,k])
            
            if progress:
                print(f" {pauli_name(s):6s} done ({k+1}/{len(basis)})", flush=True)

        return (out, err) if return_error else out
