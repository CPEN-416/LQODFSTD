from pauli_basis import local_pauli_basis
import pennylane as qp
import numpy as np
import matplotlib.pyplot as plt
from quantum_circuit import IsingParams, evolve, prep_ancilla_rho, measure_basis_and_readout, NOISELESS, NoiseModel, CoefficientCircuit
from noise_generation import noise_model

N = 3
J = 1.0
h = 1.0
m = 0
dt = 0.2
order = 1
model = "TFIM"
mode = "depolarize"
estimator = "sign"

p = IsingParams(N, J, h, m)

def convert_string_to_sigma(s): #comes out of pauli basis as a string, need enumation for circuit. ie "YX" -> {0: "Y", 1: "X"}. We ignore I
    sigma = {}
    for i, c in enumerate(s): 
        if c != "I":       
            sigma[i] = c
    return sigma
        
#Responsible for generating the data for the noisy and non-noisy cases. Params above can change. Change the params above to cahnge the type of data generated

if __name__ == "__main__":
    local_basis = local_pauli_basis(N, model=model) #local pauli basis setup
    
    sigmas = {}
    for i in range(len(local_basis)):
        sigmas[i] = convert_string_to_sigma(local_basis[i]) 
        
    # same noise setup as noise_generation.py
    dev = qp.device("default.mixed", wires=N+1, seed=8) 
    dev_noisy = qp.noise.insert(dev, noise_model, [0.0005, 0.0001, 0.0002])
    
    cc_clean = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order) #runs the clean ancilla circuit itself
    
    cc_noisy = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order)
    cc_noisy.ancilla_qnode = qp.QNode(cc_noisy.ancilla_circuit, dev_noisy) #make sure it uses the noisy ancilla, not the clean
    cc_noisy_shots = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order)
    cc_noisy_shots.ancilla_qnode = qp.set_shots(qp.QNode(cc_noisy_shots.ancilla_circuit, dev_noisy), shots=8192) #noisy ancilla plus shots
    
    n_times = 101 #from paper
    times = []
    for i in range(n_times):
        times.append(i * dt) #create time array with 101 steps of size dt
        
    #init tables
    c_clean_table = np.zeros((len(times), len(local_basis)))
    c_noisy_table = np.zeros((len(times), len(local_basis)))
    c_shots_table = np.zeros((len(times), len(local_basis)))
    
    #populate the tables with the results of the clean, noisy, and noisy+shots circuits
    for i in range(len(sigmas)):
        for j in range(len(times)):
            c_clean_table[j, i] = cc_clean(sigmas[i], times[j])
            c_noisy_table[j, i] = cc_noisy(sigmas[i], times[j])
            c_shots_table[j, i] = cc_noisy_shots(sigmas[i], times[j])
        
    #https://numpy.org/devdocs/reference/generated/numpy.savez.html
    np.savez(f"data_{model}_N{N}.npz", 
             c_clean=c_clean_table, c_noisy=c_noisy_table, c_shots=c_shots_table, times=np.array(times), basis=np.array(local_basis))
    