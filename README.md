# LQODFSTD

Recreation of results for the paper **"Learning Quantum Operator Dynamics from Short-Time Data"**
by Jinyang Li, Satoshi Iso, Shunji Matsuura, Lingxiao Wang and Xiaoyang Wang
([arXiv:2603.14699](https://arxiv.org/pdf/2603.14699)). CPEN 416 final project.

**Idea in one paragraph.** Quantum hardware can only measure an observable for a short time before
decoherence sets in, which limits how precisely its energy spectrum can be resolved (resolution ~ 2π/T).
The paper expands the observable O_X(t) = Σ X_i(t) in Pauli strings, keeps only spatially local strings,
and learns how their coefficients evolve with a Neural ODE, dh/dt = H_tr h(t) + G(t) h(0), where a
frequency-aware network (FAN) models G(t). Trained on t ∈ [0, 20], the model is integrated to t = 100,
giving a spectrum about 5× sharper.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root.

## Reproducing the results

| Paper result | Command | Output |
|---|---|---|
| Fig. 3(a,b): N = 3 integrable TFIM | `python run_experiment.py --N 3 --model TFIM` | `figures/TFIM_N3_c_exact_*.png` |
| Fig. 3(c): N = 3 chaotic MFIM | `python run_experiment.py --N 3 --model MFIM --n_freqs 4` | `figures/MFIM_N3_c_exact_*.png` |
| Fig. 4: N = 8 TFIM, exact data | `python run_experiment.py --N 8 --model TFIM --n_freqs 7` | `figures/TFIM_N8_c_exact_*.png` |
| Fig. 4: N = 8 TFIM, simulated noisy hardware data (see below for making the data) | `python run_experiment.py --N 8 --n_freqs 7 --data c_shots --min_freq 1.0` | `figures/TFIM_N8_c_shots_minfreq1_*.png` |
| Trotter error check (our addition) | `python trotter_check.py` | `figures/trotter_check.png` |

`run_experiment.py` does the whole pipeline in one command: builds the short-time data, extracts the input
frequencies, trains the FAN (1000 iterations), saves `fan_<model>_N<N>_<data>.pt`, and runs `compare.py`.
Each run prints a summary and also writes it to `figures/<tag>_summary.txt`.

Training takes about 30-40 min for N = 3 and about 1 h for N = 8 on a laptop CPU.
Use `--iters 100` for a quick demo run.

### Training on simulated circuit data (Trotter and noise)

```bash
python data_generator.py                        # writes data_TFIM_N3.npz: c_clean, c_noisy, c_shots
python run_experiment.py --N 3 --data c_clean   # Trotterized circuit data, no noise
python run_experiment.py --N 3 --data c_noisy   # with the simulated hardware noise
python run_experiment.py --N 3 --data c_shots   # with noise and 8192-shot sampling
```

For N = 8 the circuit simulation is slow (about 63 s per noisy circuit, 3,636 circuits per data version, so ~63 h on
one core). `data_generator.py` can generate only the versions you need and spread the Pauli strings over several cores.
Finished strings are saved, so rerunning the same command after a crash or restart continues where it stopped:

```bash
python data_generator.py --N 8 --versions c_shots --workers 16   # ~11 h on a 16-core i7-13700
python run_experiment.py --N 8 --n_freqs 7 --data c_shots --min_freq 1.0
```

`--min_freq 1.0` ignores spectral peaks below ω = 1 when choosing the FAN's input frequencies. Noisy data decays,
which shows up as fake slow peaks; without the cut the prediction drifts away (see results below).

### Running the pieces separately

```bash
python exact_data.py --N 3 --model TFIM         # exact training data -> data_TFIM_N3_exact.npz
python train.py                                 # trains on data_TFIM_N3.npz (settings at the bottom of train.py)
python predict.py                               # h(t) for t in [0, 100] -> pred_*.npz
python compare.py fan_TFIM_N3_c_clean.pt        # figures + summary for any trained model file
```

## What each file does

| File | Purpose |
|---|---|
| `quantum_circuit.py` | Ising Hamiltonian (paper Eq. S9), Trotter layers, noise channels, and the ancilla circuit that measures a Pauli coefficient c_i(t) |
| `pauli_basis.py` | Truncated local Pauli basis: weight ≤ 2 on neighbouring qubits, plus the TFIM symmetry reduction (11 strings for N = 3, 36 for N = 8, 27 for the MFIM) |
| `noise_generation.py`, `noise_generation.ipynb` | Simulated hardware noise model (depolarizing, amplitude and phase damping) |
| `data_generator.py` | Runs the measurement circuits to produce short-time data: clean (Trotter only), noisy, and noisy with shots; can use several cores and resume after a stop |
| `exact_data.py` | Exact c_i(t), C(t) and excitation energies from exact diagonalization (the ground truth) |
| `operator_inputs.py` | Neural ODE inputs: truncated Hamiltonian H_tr, initial values h(0), input frequencies from the short-time spectrum |
| `fan.py` | Frequency-aware network G(t) = Σ_m [C_m(t) cos(ŵ_m t) + S_m(t) sin(ŵ_m t)] (paper Eq. 4) |
| `train.py` | Neural ODE training: RK4 solver, the paper's random time sampling, MSE loss, Adam |
| `predict.py` | Long-time prediction from a trained model |
| `compare.py` | Prediction vs exact: coefficient plots (Fig. 3a), Im C(t), relative errors and spectrum (Fig. 3b/4b) |
| `run_experiment.py` | One-command pipeline for a full experiment |
| `trotter_check.py` | Trotter error vs step size and over time, compared with exact evolution |

## Results so far

Trained models are included (`fan_*.pt`), so `python compare.py <model file>` re-makes any figure without retraining.
"Prediction error" is the mean |h_i(t) − c_i(t)| over t ∈ (20, 100]; "peak distance" is the mean distance from each
predicted spectral peak to the nearest exact excitation energy (frequency resolution 2π/T is 0.31 for T = 20 and 0.063 for T = 100).

| Case | Training data | Prediction error (FAN) | Prediction error (H_tr only) | Predicted peaks | Exact excitation energies |
|---|---|---|---|---|---|
| TFIM N = 3 | exact | **0.063** | 0.277 | 3.379, 6.096 | 3.384, 6.098 |
| TFIM N = 3 | Trotter circuit (`c_clean`) | 0.273 | 0.277 | 3.329, 6.050 | 3.384, 6.098 |
| MFIM N = 3 (chaotic) | exact | 0.181 | 0.206 | main peak 2.358 | main peak 2.346 |
| TFIM N = 8 | exact | 0.194 | 0.256 | mean peak distance 0.10 | 11 strong lines between 1.46 and 7.66 |
| TFIM N = 8 | noisy circuit + shots (`c_shots`) | 4.163 | 0.256 | mean peak distance 0.076 | (same) |
| TFIM N = 8 | `c_shots`, peaks below 1.0 ignored | **0.201** | 0.256 | mean peak distance 0.167; e.g. 6.347, 7.15, 4.008 | 6.357, 7.131, 4.051 |

* **N = 3 TFIM** reproduces Fig. 3: the prediction follows the exact curves to t = 100 and the spectrum is much sharper than from t ≤ 20 alone.
* Training on **Trotterized data** shifts the predicted peaks by ~0.05, about the T = 100 resolution: Trotter error matters.
* **Chaotic MFIM**: as in the paper, the time-domain prediction degrades but the dominant low-lying peak is sharp and correct.
* **N = 8**: the FAN improves on H_tr alone and several peaks land on exact lines (1.50, 5.41, 6.12, 6.16), but others are
  off by ~0.2. The paper's 8-qubit network size (L, d_h) is not given; we used the N = 3 settings with 7 frequencies.
* **N = 8 on noisy circuit data**: the short-time spectrum of the noisy data has fake peaks at 0.125, 0.453 and 0.769
  (no exact line lies below 1.46). Used as FAN input frequencies, they make the prediction drift slowly away (error 4.16).
  Ignoring peaks below 1.0 fixes this: the prediction error (0.201) is then close to the exact-data run (0.194).
  Some peaks are very accurate (6.347 vs 6.357, 7.15 vs 7.131), others are off by ~0.3.

Training times (1000 iterations, RK4 step 0.02): 32 min (TFIM N = 3), 39 min (MFIM N = 3), 59 min (TFIM N = 8) on a 2-core machine;
about 55 min for N = 8 on a 16-core i7-13700.

## Choices where the paper is not explicit

* **Training data for Fig. 3** is exact (the paper says "from exact diagonalization"). Trotterized data at
  δt = 0.2 differs from exact by up to ~0.28 (see `figures/trotter_check.png`), which visibly shifts the predicted peaks.
* **Number of input frequencies**: 2 for N = 3 TFIM, 7 for N = 8, and 4 for the MFIM (the paper gives no number; 4 are clearly visible in its short-time spectrum). With these, the FAN parameter counts are
  5,568 and 199,873, versus the paper's 5,579 and 199,909 (both differ by exactly the number of Pauli strings).
* **RK4 step**: 0.02 in `run_experiment.py` instead of the paper's 0.005, about 3× faster; it changes h(t) by ~1e-4 for N = 3.
* **Pauli basis**: the paper's symmetry rule (Eq. S12) gives 13 strings for N = 3. The two X_iX_{i+1} strings have
  identically zero coefficients for O_X in the TFIM (checked numerically in `pauli_basis.py`); removing them gives the paper's 11 and 36.
* **N = 8 hardware data**: the paper used the IBM ibm_phoenix device (17 qubits, ancilla protocol). We simulate it with
  `data_generator.py` instead, using its `depolarize` mode (N + 1 = 9 qubits) with the noise model from
  `noise_generation.py` and 8192 shots. This is a simplified noise model, not the real device's.
* **Low-frequency cut**: ignoring input frequencies below 1.0 for noisy data is our choice; it can be justified without
  knowing the exact answer, because decoherence makes the signal decay, which appears as slow spurious peaks.

## Contributions

*To be completed by the group.*
