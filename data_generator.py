import os
os.environ["OMP_NUM_THREADS"] = "1" #one thread per worker, so parallel workers dont fight over the same cores
from pauli_basis import local_pauli_basis
import pennylane as qp
import numpy as np
import matplotlib.pyplot as plt
import time
import shutil
import argparse
from multiprocessing import Pool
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
versions = ["c_clean", "c_noisy", "c_shots"] #which data to generate. For 8 qubits each version takes days on one core, so you can pick just one
n_workers = 1 #how many cores to use. 1 = one core does everything (same as before)

p = IsingParams(N, J, h, m)

def convert_string_to_sigma(s): #comes out of pauli basis as a string, need enumation for circuit. ie "YX" -> {0: "Y", 1: "X"}. We ignore I
    sigma = {}
    for i, c in enumerate(s):
        if c != "I":
            sigma[i] = c
    return sigma

def make_circuits(p): #same clean / noisy / noisy+shots setup as before. Each worker builds its own, circuits cant be shared between cores
    # same noise setup as noise_generation.py
    dev = qp.device("default.mixed", wires=p.N+1, seed=8)
    dev_noisy = qp.noise.insert(dev, noise_model, [0.0005, 0.0001, 0.0002])

    cc_clean = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order) #runs the clean ancilla circuit itself

    cc_noisy = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order)
    cc_noisy.ancilla_qnode = qp.QNode(cc_noisy.ancilla_circuit, dev_noisy) #make sure it uses the noisy ancilla, not the clean
    cc_noisy_shots = CoefficientCircuit(p, mode="depolarize", estimator="sign", dt=dt, order=order)
    cc_noisy_shots.ancilla_qnode = qp.set_shots(qp.QNode(cc_noisy_shots.ancilla_circuit, dev_noisy), shots=8192) #noisy ancilla plus shots

    return {"c_clean": cc_clean, "c_noisy": cc_noisy, "c_shots": cc_noisy_shots}

def run_one_string(job): #runs every time step for one pauli string. This is the job each core gets
    s, p, times, versions, part_folder = job
    part_file = os.path.join(part_folder, f"{s}.npz")
    if os.path.exists(part_file): #already finished in an earlier run (ie the pc slept or crashed), so reuse it
        saved = np.load(part_file)
        if all(v in saved.files for v in versions):
            return s, {v: saved[v] for v in versions}

    circuits = make_circuits(p)
    sigma = convert_string_to_sigma(s)
    results = {}
    for v in versions:
        results[v] = np.zeros(len(times))
        for j in range(len(times)):
            results[v][j] = circuits[v](sigma, times[j])

    temp_file = os.path.join(part_folder, f"{s}_temp.npz")
    np.savez(temp_file, **results) #save progress for this string
    os.replace(temp_file, part_file) #rename only once fully written, so a crash cant leave a half written file
    return s, results

#Responsible for generating the data for the noisy and non-noisy cases. Params above can change. Change the params above to cahnge the type of data generated
#Can also be changed from the command line, ie for the 8 qubit data on 14 cores:
#   python data_generator.py --N 8 --versions c_shots --workers 14

if __name__ == "__main__":
    parser = argparse.ArgumentParser() #all optional, running with no options uses the params above
    parser.add_argument("--N", type=int, default=N)
    parser.add_argument("--versions", nargs="+", default=versions, choices=["c_clean", "c_noisy", "c_shots"])
    parser.add_argument("--workers", type=int, default=n_workers)
    args = parser.parse_args()
    N, versions, n_workers = args.N, args.versions, args.workers
    p = IsingParams(N, J, h, m)

    local_basis = local_pauli_basis(N, model=model) #local pauli basis setup

    n_times = 101 #from paper
    times = []
    for i in range(n_times):
        times.append(i * dt) #create time array with 101 steps of size dt

    part_folder = f"parts_{model}_N{N}" #progress for each finished pauli string goes here, deleted at the end
    os.makedirs(part_folder, exist_ok=True)
    jobs = []
    for s in local_basis:
        jobs.append((s, p, times, versions, part_folder))

    #init tables
    tables = {}
    for v in versions:
        tables[v] = np.zeros((len(times), len(local_basis)))

    #populate the tables, each core takes the next pauli string that isnt done yet
    start = time.time()
    with Pool(n_workers) as pool:
        done = 0
        for s, results in pool.imap_unordered(run_one_string, jobs):
            i = local_basis.index(s)
            for v in versions:
                tables[v][:, i] = results[v]
            done += 1
            print(f"{s} done ({done}/{len(local_basis)}), {(time.time() - start) / 60:.1f} min so far")

    #keep any versions already in the file that we didnt regenerate this time
    out_file = f"data_{model}_N{N}.npz"
    if os.path.exists(out_file):
        old = np.load(out_file)
        if list(old["basis"]) == local_basis:
            for k in old.files:
                if k.startswith("c_") and k not in tables:
                    tables[k] = old[k]

    #https://numpy.org/devdocs/reference/generated/numpy.savez.html
    np.savez(out_file, **tables, times=np.array(times), basis=np.array(local_basis))
    shutil.rmtree(part_folder) #everything is in the data file now
    print(f"saved {out_file} ({', '.join(sorted(tables))})")
