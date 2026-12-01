import pennylane as qp
from pennylane import numpy as np
import matplotlib.pyplot as plt
from quantum_circuit import IsingParams, evolve


# from previous years slides https://github.com/glassnotes/CPEN-400Q/blob/main/demos/Lecture18-Demos.ipynb
# and online tutorials https://pennylane.ai/demos/tutorial_how_to_use_noise_models
# We use 3 differnet modes of noise generation, depolarization (gate error) as well as phase and amplituded dampening as covered in class
def noise_model(p_dep, p_ampdamp, p_phasedamp, wires):
    qp.DepolarizingChannel(p_dep, wires=wires)
    qp.AmplitudeDamping(p_ampdamp, wires=wires)
    qp.PhaseDamping(p_phasedamp, wires=wires)
    

def sim_noise(p: IsingParams, t: float, dt: float = 0.2, wires=None, order: int = 1):
    evolve(p, t, dt, wires, order) # calls the trotter evolution circuit
    return qp.probs(wires=0)
    

if __name__ == "__main__":
    p = IsingParams(3, 1.0, 1.0, 0) # set params here

    # we have a non noisy decvice and a noisy device so that we can compare the results between them
    dev = qp.device("default.mixed", wires=p.N, seed=8) # seed: https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_mixed.DefaultMixed.html
    dev_noisy = qp.noise.insert(dev, noise_model, [0.005, 0.001, 0.002])

    clean = qp.QNode(sim_noise, dev)
    noisy = qp.QNode(sim_noise, dev_noisy)
    noisy_shots = qp.set_shots(noisy, shots=8192) # we also add shot noise for more realistic results. The paper uses 8192 shots

    p_clean = clean(p=p, t=1.0, dt=0.2, order=1)
    p_noisy = noisy(p=p, t=1.0, dt=0.2, order=1)
    p_shots = noisy_shots(p=p, t=1.0, dt=0.2, order=1)

    print("no noise:", p_clean)
    print("noise:", p_noisy)
    print("noise + shots:", p_shots)