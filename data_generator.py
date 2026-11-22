from pauli_basis import local_pauli_basis
import pennylane as qp
from pennylane import numpy as np
import matplotlib.pyplot as plt
from quantum_circuit import IsingParams, evolve, prep_ancilla_rho, measure_basis_and_readout, NOISELESS, NoiseModel
from noise_generation import noise_model

N = 3
J = 1.0
h = 1.0
m = 0

p = IsingParams(N, J, h, m)


def circuit(sigma, t, dt, order):
    prep_ancilla_rho(sigma, list(range(N)), N, None,  NOISELESS) #preps the ancilla on the last wire
    evolve(p, t, dt, list(range(N)), order, NOISELESS) #does the trotter evolution
    measure_basis_and_readout(list(range(N)), [N], NOISELESS) #converts and measures in the pauli basis
    return qp.probs(wires=list(range(N)) + [N])


def convert_string_to_sigma(s): #comes out of pauli basis as a string, need enumation for circuit
    sigma = {}                 
    for i, c in enumerate(s):  
        if c != "I":           
            sigma[i] = c       
    return sigma
        

if __name__ == "__main__":
    local_basis = local_pauli_basis(N, model="TFIM")
    
    sigmas = convert_string_to_sigma(local_basis[0]) 
        
    dev = qp.device("default.mixed", wires=N+1, seed=8) 
    dev_noisy = qp.noise.insert(dev, noise_model, [0.005, 0.001, 0.002])
    
    circuit_clean = qp.QNode(circuit, dev)
    circuit_noisy = qp.QNode(circuit, dev_noisy)
    
    probs = circuit_clean(sigmas, 0.0, 0.2, 1)
    print(probs)
    probs_noisy = circuit_noisy(sigmas, 0.0, 0.2, 1)
    print(probs_noisy)

    