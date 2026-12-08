<div align="center">
Implementation of the Framework from Learning Quantum Operator Dynamics from Short-Time Data

University of British Columbia<br> Department of Electrical and Computer Engineering<br> CPEN 416 2026W1

Arsh Kang, Hirdianshu Singla, James Kerr, Thomas Wood

</div> <div style="page-break-after: always;"></div>
Abstract

We reimplemented the operator-learning framework of Li et al. [1], which predicts long-time quantum dynamics from short-time data, and reproduced its main results in simulation. Each Pauli coefficient of the observable $O_X = \sum_j X_j$ is measured with an ancilla-based state-preparation circuit and a first-order Trotter evolution in PennyLane. A frequency-aware network (FAN) in PyTorch then learns the missing memory term of the coefficients' equation of motion, and the equation is integrated from $t = 0$ to $t = 100$.

For the 3-site transverse-field Ising model trained on exact data, the FAN cut the mean coefficient error over $t \in (20, 100]$ from 0.277 (truncated Hamiltonian alone) to 0.063 and placed both spectral peaks within 0.005 of the exact excitation energies. For an 8-site chain trained on simulated noisy circuit data with 8,192 shots, the prediction error was 0.201, close to the 0.194 obtained from exact data, after discarding input frequencies below $\omega = 1$. Across all cases the FAN sharpened the spectral peaks from a resolution of 0.31 to 0.063 but did not move them closer to the exact lines than peak-picking on the short-time data already did. Trotter error, not the network, dominated the error when training on noiseless circuit data.

1 Introduction

Real-time dynamics of quantum observables encode the excitation spectrum of a many-body system, but current quantum hardware can only evolve a state for a short time before decoherence destroys the signal. A time series of length $T$ resolves frequencies only to about $\delta\omega = 2\pi/T$, so short evolution times give blurry spectra and hide energy gaps [1].

The paper Learning Quantum Operator Dynamics from Short-Time Data [1] proposes a neural ordinary differential equation (Neural ODE) framework to reconstruct long-time dynamics from short-time data. The observable is expanded in Pauli strings, locality and symmetry reduce the number of coefficients to a tractable set, and a physics-informed network learns how those coefficients evolve. The authors report a spectrum about five times more precise for an 8-site Ising spin chain measured on IBM's ibm_phoenix quantum computer, and suggest applications in quantum simulation and quantum error correction.

Our project reimplements this framework end to end in PennyLane and PyTorch. We had no access to quantum hardware, so short-time data comes from a density matrix simulation of the same circuits with a software noise model and finite-shot sampling. We reproduce the paper's 3-site results for the integrable and chaotic Ising chains, and its 8-site experiment using simulated noisy data in place of hardware data.

2 Background and theory

The framework turns an exponentially large operator-evolution problem into a small set of coupled coefficients, then learns the one term of their equation of motion that cannot be computed directly.

2.1 The Ising spin chain

The classical Ising spin chain (Ising-Lenz model) is a mathematical model of ferromagnetism that uses discrete variables to represent magnetic dipole moments of atomic spins [2]. The quantum Ising spin chain adds a field along the x axis, which does not commute with the ZZ coupling, so the spins have quantum dynamics [3]. It features the following Hamiltonian for the one-dimensional model:

$$H = -J\sum_{i=1}^{N-1} Z_i Z_{i+1} - h\sum_{i=1}^{N} X_i - m\sum_{i=1}^{N} Z_i \tag{1}$$

The sums are computed over all lattice sites in the spin chain (represented by $N$ qubits), with the first term accounting for nearest-neighbor interactions, and the second and third terms accounting for external field interactions on the lattice sites. The transverse field Ising model (TFIM) has $J = 1$, $h = 1$, and $m = 0$. The mixed field Ising model (MFIM) has $J = 1$, $h = -1.05$, and $m = 0.5$. With $J > 0$ the coupling is ferromagnetic, meaning aligned adjacent magnetic dipoles are desirable (lower energy), while the field terms favour spins aligned with the external field.

2.2 Heisenberg picture and Pauli expansion

The Heisenberg picture is a formulation of quantum mechanics in which observables have a dependency on time and the states are time independent [4]. A Heisenberg-evolved observable can be decomposed into the complete $N$-qubit Pauli basis $P_N := \{I, X, Y, Z\}^{\otimes N}$ as follows:

$$O(t) = e^{iHt}\, O\, e^{-iHt} = \sum_{\sigma_i \in P_N} c_i(t)\, \sigma_i, \qquad c_i(t) = \frac{1}{2^N}\mathrm{Tr}\left[O(t)\,\sigma_i\right] \tag{2}$$

Here, $c_i(t)$ are real coefficients due to the Hermiticity of the observable, $O$. Predicting the long-time behavior of the observable is therefore converted to predicting the long-time evolution of the coefficients, $c_i(t)$. The coefficients can be measured on a quantum computer: if the system is prepared in the state $\rho_i = (I + \sigma_i)/2^N$ and evolved, the expectation value of $O$ gives (from the paper) [1]:

$$\mathrm{Tr}\left[O e^{-iHt} \rho_i e^{iHt}\right] = \mathrm{Tr}\left[O(t)\rho_i\right] = c_i(t) + \frac{1}{2^N}\mathrm{Tr}[O] \tag{3}$$

If the observable $O$ is written as a linear combination of non-identity Pauli strings, then it is traceless. Therefore, the equation simplifies to only the Pauli coefficients and evaluating the coefficients corresponds to evaluating the quantum operator dynamics over time. How $\rho_i$ is prepared is described in Section 3.1.

2.3 Correlation function and spectrum

The physical target is the ground-state correlation function. Inserting energy eigenstates $|E_n\rangle$ shows that it is a sum of oscillations at the excitation energies:

$$C(t) = \langle\Omega|\, O_X(t)\, O_X\, |\Omega\rangle = \sum_n \left|\langle\Omega|O_X|E_n\rangle\right|^2 e^{-i(E_n - E_0)t} \tag{4}$$

Its Fourier transform therefore peaks at $E_n - E_0$ and only states that $O_X$ connects to the ground state contribute, which keeps the spectrum sparse. Because the Ising Hamiltonian is real, $C(-t) = C^*(t)$, so a window $[0, T]$ can be extended to $[-T, T]$ before transforming [1].

2.4 Local truncation and symmetry

Measuring all $4^N$ coefficients is exponential in $N$. Two reductions make the problem tractable:

Locality—the Lieb-Robinson bound limits how fast an operator spreads: coefficients of strings outside a light cone of radius about $vt$ are exponentially small [1]. We keep only strings of Pauli weight $\le 2$ on neighboring sites.
Symmetry—the TFIM commutes with the global bit flip $S = \prod_j X_j$, and so does $O_X$. Every string that anti-commutes with $S$ then has $c_i(t) = 0$ at all times [1].

These two rules leave 13 strings for $N = 3$. We found numerically that the two $X_i X_{i+1}$ strings also have identically zero coefficients for $O_X$ in the TFIM; dropping them gives exactly the paper's counts of 11 ($N = 3$) and 36 ($N = 8$). The MFIM has no bit-flip symmetry, so only locality applies and $N = 3$ keeps 27 strings.

2.5 Equation of motion and the memory term

Substituting the Pauli expansion into the Heisenberg equation gives a linear system for the coefficients, $dc_i(t)/dt = \sum_j L_{ij} c_j$, with $L_{ij} = -i\,\mathrm{Tr}(H[\sigma_i, \sigma_j])/2^N$ a real anti-symmetric matrix [1]. Splitting the strings into kept ($P$) and discarded ($Q$) sets and eliminating $Q$ gives the evolution of the kept coefficients $h(t) := (c_1(t), \ldots, c_{N_{tr}}(t))^T$:

$$\frac{dh(t)}{dt} = H^{tr} h(t) + G(t)\, h(0) \tag{5}$$

$H^{tr}$ is the Hamiltonian restricted to the kept strings and is known exactly. $G(t)$ is a propagator that carries the memory of everything leaking into and back out of the discarded strings. It involves exponentially many non-local strings, so it cannot be computed directly; the framework learns it from data instead.

2.6 Software noise

Considering that we did not have hardware to run the circuits, we had to simulate noise using software. Therefore, there is some underlying theory regarding the simulated noise. Our software noise model consists of a depolarizing channel, a phase damping channel and an amplitude damping channel [6].

The depolarizing channel is as follows:

$$\Phi(\rho) = (1-p)\rho + \frac{p}{3}X\rho X + \frac{p}{3}Y\rho Y + \frac{p}{3}Z\rho Z$$

With $p$ being the probability of error, $\Phi$ the channel, and $\rho$ the initial state with no error. $X$, $Y$ and $Z$ refer to the Pauli gates. In simple terms, the $(1-p)\rho$ term represents the no-error case, while each other term represents a kind of error: $X$ being the bit flip, $Z$ being the phase flip and $Y$ being both simultaneously, since $Y = iXZ$. This depolarizing channel allows us to represent both the phase flip and the bit flip at the same time. This can also be written as $\Phi(\rho) = (1 - 4p/3)\rho + (4p/3)\, I/2$, a mix of the original state with the maximally mixed state.

The amplitude damping channel models energy loss from $|1\rangle$ to $|0\rangle$ and is a combination of 2 Kraus matrices, $\Phi(\rho) = K_0 \rho K_0^\dagger + K_1 \rho K_1^\dagger$, with

$$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-\gamma} \end{pmatrix}, \qquad K_1 = \begin{pmatrix} 0 & \sqrt{\gamma} \\ 0 & 0 \end{pmatrix}$$

where $\gamma$ is the probability of the damping occurring.

The phase damping channel models loss of phase coherence without energy loss. It is similar, another combination of 2 Kraus matrices, $\Phi(\rho) = K_0 \rho K_0^\dagger + K_1 \rho K_1^\dagger$, but instead with

$$K_0 = \begin{pmatrix} 1 & 0 \\ 0 & \sqrt{1-\lambda} \end{pmatrix}, \qquad K_1 = \begin{pmatrix} 0 & 0 \\ 0 & \sqrt{\lambda} \end{pmatrix}$$

where $\lambda$ is the probability of phase damping.

2.7 Neural operator learning

As mentioned above, $G(t)$ cannot be computed directly and must be learnt from the data. However, a plain fully connected network is biased towards slowly varying functions and struggles to represent oscillations efficiently. In the End Note of the paper, it is found that $G(t)$ is a sum of oscillations, so we can use a frequency-aware network to efficiently approximate $G(t)$ [1]. This leads to the equation that defines the elements of the propagator:

$$G_{ij}(t) = \sum_{m=1}^{N_f}\left[C_{ijm}(t)\cos(\hat\omega_m t) + S_{ijm}(t)\sin(\hat\omega_m t)\right], \qquad \hat\omega_m = \sum_{m'} W^{(f)}_{mm'}\,\omega_{m'} \tag{6}$$

where $C$ and $S$ are envelope functions that are learnt through a fully connected network of $L$ tanh layers, and the frequencies $\hat\omega_m$ are a linear combination of the raw input frequencies $\omega_m$. The matrix $W^{(f)}$ in this combination is also a learnable parameter of the frequency-aware network.

All the weights inside this network are adjusted through the training process. Each training step solves the ODE of Equation (5) and compares the resulting $h(t)$ with the training data by computing the mean squared error across a time range. This is the loss function that is used by the optimizer of this network.

3 Implementation
3.1 Initial state preparation

The paper prepares the initial state $\rho_i = (I + \sigma_i)/2^N$ for each Pauli string whose coefficient, $c_i(t)$, is to equal the expectation value of the observable after evolution (Equation 3). The first step is to make the system maximally mixed. The authors state two methods for achieving the maximally mixed state $I/2^N$, where $I$ is the $N$-qubit identity matrix. One way is to prepare the purified Bell state $|\Phi^+\rangle^{\otimes N}$, with $|\Phi^+\rangle := (|00\rangle + |11\rangle)/\sqrt{2}$, which requires an environment qubit for each system qubit. The other is to randomly sample Pauli gates with equal probability, which average to the maximally mixed state. Both methods then use an ancillary qubit to apply $(I + \sigma_i)/2$, so the Bell-state method requires $2N + 1$ qubits in total. The circuit in Figure 1 below ($d = 2^N$), reproduced from the End Note of the paper [1], shows how the Pauli is applied to the maximally mixed state; the ancilla is then measured, setting the system to the desired state ½ of the time.

<p align="center"> <img src="figures/initial_state_circuit.png" alt="Figure 1" width="600"><br> <em>Figure 1: Ancilla qubit measurement to produce initial state (reproduced from [1]).</em> </p>

The probability cannot improve from ½, and it remains this value regardless of $N$. In this implementation, the PennyLane depolarizing channel (with $p = 3/4$, which gives exactly $I/2$ on each qubit) is used to replace the initial step of achieving the maximally mixed state, yielding the same resulting state but with a simpler code implementation and requiring fewer qubits: $N + 1$ instead of $2N + 1$, so 9 instead of 17 for the 8-qubit case.

We also do not discard the shots where the ancilla is measured as 1. In that case the system is in $(I - \sigma_i)/2^N$, which gives $-c_i(t)$ instead of $c_i(t)$, so we multiply those shots by $-1$ and keep them. This still gives an unbiased estimate of $c_i(t)$ while using every shot, and in a test at 2,000 shots it reduced the standard error by about 30%.

3.2 Trotterized evolution

Next, the state is fed into the quantum circuit for its short-time evolution. The circuit applied is the Ising spin chain model in one dimension. The option is given to apply the TFIM or the MFIM by adjusting the parameters of the IsingParams class in the code accordingly. We decided a class to represent the Ising model to be evaluated would be the best way to generalize our code for both scenarios.

The following step is to time-evolve the state using Suzuki-Trotter decomposition to break the Ising spin chain Hamiltonian into a sum of simpler operators [5]. Since the terms of the Hamiltonian do not commute, this is an approximation, $e^{-iH\delta t} \approx e^{-iH_{ZZ}\delta t}\, e^{-iH_X \delta t}$, with an error that grows with the time step (first order). The Pauli strings measured are the truncated set from Section 2.4, which is chosen before any circuit is run.

The Trotterization was performed using a timestep of $\delta t = 0.2$, so 100 steps reach $t = 20$, and data is recorded at 101 time points from $t = 0$ to $t = 20$. The ZZ and X terms of the Hamiltonian were implemented using $RZZ(-2J\delta t)$ and $RX(-2h\delta t)$ gates, respectively, with an additional $RZ(-2m\delta t)$ for the MFIM. The RZZ gates are applied first on even bonds and then on odd bonds, so that gates sharing a qubit are never applied at the same time. Finally, $O_X$ is measured by applying a Hadamard to every system qubit, measuring in the Z basis, and summing the $\pm 1$ outcomes.

To check how much error the Trotterization itself adds, we compared the Trotterized coefficients with exact evolution for $N = 3$. At $\delta t = 0.2$ the Trotterized coefficients differed from the exact ones by up to about 0.28 within $t \le 20$, and the error decreased with the step size at close to the expected rate.

3.3 Noise simulation

This is where the software noise comes into play. We generated four sets of training data, each containing $c_i(t)$ for every kept Pauli string at the 101 time points:

Exact (c_exact): computed by exact diagonalization of the full Hamiltonian, with no circuit. This is the data the paper uses for its main results, and it is used for our main results as well.
Clean (c_clean): our Trotterized circuit on a device with no added noise. This is used to see the effect of Trotter error (Section 4.2).
Noisy (c_noisy): the same circuit on a noisy device. As previously mentioned, we have 3 main channels of noise from PennyLane: the depolarizing channel ($p = 5\times10^{-4}$), the amplitude damping channel ($\gamma = 10^{-4}$) and the phase damping channel ($\lambda = 2\times10^{-4}$). These are inserted after every gate, on every qubit the gate acts on. For background information please refer to Section 2.6.
Noisy with shots (c_shots): the noisy device with 8,192 shots per measurement, similar to the paper. This is used as our stand-in for hardware data (Section 4.5).

Our noise model does not include readout error or a separate two-qubit gate error, so it is simpler than the noise on a real device.

3.4 FAN implementation

Next, the FAN implementation uses the existing PyTorch torch.nn library to build its architecture. We define a FAN class that inherits the base class nn.Module, which allows easy parameter tracking and gradient calculations. This class is constructed using 4 inputs: the number of kept Pauli strings $n$, the raw frequencies from the training data, the number of layers $L$, and the hidden dimension $d_h$, which gives the size of each layer. For the 3 qubit case: $n = 11$, $L = 3$, $d_h = 10$ [1]. For the 8 qubit case, the network size was not given, but the given total of 199,909 parameters is consistent with $L$ and $d_h$ remaining unchanged. Each layer is fully connected to the next, with the small addition of a tanh layer which applies tanh to each of the nodes. The output layer is just a fully connected layer that gets reshaped into the envelope functions $C$ and $S$, which act as coefficients to a cosine and sine component of each element in $G(t)$ as described in Section 2.7.

The raw frequencies which form these cosine and sine components are determined before training by calculating the correlation function and its spectrum as described in Section 2.3. The one difference from what was described there is that instead of using $O_X(t)$, we use the truncated operator $O_{tr}(t)$ built from the training coefficients. The raw frequencies are the frequencies of the $N_f$ tallest peaks in the spectrum, where $N_f = 2$ for the 3 qubit TFIM, 4 for the 3 qubit MFIM and 7 for the 8 qubit TFIM. For noisy data, peaks below a chosen frequency can also be ignored (Section 4.5). These frequencies serve as a good guess for the frequencies used by the FAN, which come from applying a weight matrix to them. This matrix is initialized as the identity and is a learnable parameter as discussed earlier.

3.5 Neural ODE and training

With the structure of the FAN described, and with all the required inputs determined, the remaining portion is to train the network to learn what $G(t)$ is so that solving the ODE gives an $h(t)$ that matches the training data. As mentioned in Section 2.7, each training iteration solves the ODE to get $h(t)$ and then computes the loss function by comparing it with the training data. We use the torchdiffeq library to handle the ODE solving portion of this process. Specifically, the function odeint is used with the same 4th order Runge-Kutta integration as the paper, but with time steps of 0.02 instead of the paper's 0.005 to reduce training time without increasing the errors drastically. This integration starts from the known initial coefficients at $t = 0$ and ends at a different time value for each iteration based upon a random sampling. Appendix F of the paper describes a random sampling method for the loss function where a random starting time is chosen, then a subset of time points, up to half of the total time points, from this starting time to the end point is chosen [1]. Only these points are used for calculating the mean squared error instead of the entire range. This process is done for 1000 iterations as the paper suggests, using an Adam optimizer with a learning rate of $10^{-3}$ to handle the adjustments of each of the weights throughout the training process.

4 Results

For the results, we trained all models with the settings from the Implementation section: a FAN with a hidden size of 10, 1000 Adam iterations with a learning rate of $10^{-3}$, and training data from $t = 0$ to 20 with a time step of 0.2. After training, we used each model to predict up to $t = 100$. For the RK4 solver we used a step of 0.02 instead of the paper's 0.005, which made training about 3 times faster. For the 3-qubit TFIM we checked that this changed the predicted coefficients by only around $10^{-4}$, which is much smaller than the prediction errors in Table 1. To check the accuracy of our model, we compared the predictions with the exact values that we got by diagonalizing the full Hamiltonian. The prediction error in Table 1 is the average absolute difference between the predicted and exact Pauli coefficients for $20 < t \le 100$, which is the part the model never saw during training. We have also reported the error while only using the Hamiltonian $H_{tr}$, to see how much the FAN actually helps.

4.1 3-Qubit TFIM (Exact Training Data)

Figure 2 shows the predicted Pauli coefficients for the 3-qubit TFIM trained on the exact data. The prediction stays close to the exact coefficients all the way to $t = 100$, even though the model was only trained on $t \le 20$. The figure also has a zoomed-in section for $t = 85$ to 100, where the FAN prediction is still in phase with the exact values, while the prediction using only the truncated Hamiltonian $H_{tr}$ has drifted off. The prediction error is 0.063 with the FAN and 0.277 with $H_{tr}$ only, so it is evident that the FAN reduces the error by more than four times. Figure 3 shows the correlation function and its spectrum. The main goal of the method is to find the excitation energies (Section 2.3) from the peaks in this spectrum. We got two peaks at $\omega = 3.379$ and 6.096, and the exact excitation energies are 3.384 and 6.098. Both peaks are within the frequency resolution of $2\pi/T = 0.063$ (for $T = 100$) of the exact values.

<p align="center"> <img src="figures/TFIM_N3_c_exact_coefficients.png" alt="Figure 2" width="700"><br> <em>Figure 2: Pauli coefficients over time for the 3-qubit TFIM trained on exact data, showing the prediction, the exact values and H_tr only, with a zoom on t = 85 to 100.</em> </p> <p align="center"> <img src="figures/TFIM_N3_c_exact_correlation.png" alt="Figure 3" width="600"><br> <em>Figure 3: Correlation function, relative errors and spectrum for the 3-qubit TFIM trained on exact data.</em> </p>
4.2 Effect of Trotter Error in the Training Data

Next, after running the training on exact data, we ran the same 3-qubit TFIM case, but this time trained on data from our noiseless Trotterized circuit (first order, $\delta t = 0.2$) (Figure 4). Here the FAN barely helped: the prediction error is 0.273, compared to 0.277 with $H_{tr}$ only. The main reason the FAN did not help is that it learns whatever dynamics are in the training data. The circuit data follows the Trotterized evolution, which is slightly different from the exact evolution (in our Trotter check, the Trotterized coefficients differed from the exact ones by up to about 0.28). So the FAN learns the Trotterized dynamics instead of the exact ones, and when we compare its prediction to the exact values, most of its improvement over $H_{tr}$ is lost. In fact, the noiseless Trotterized evolution itself differs from the exact evolution by 0.260 on the same error measure over $20 < t \le 100$, so even a model that learned the Trotterized data perfectly would have an error of about 0.26. The predicted peaks are at 3.329 and 6.050, which are both about 0.05 lower than the exact values. The peaks we found directly from the short training data (3.375 and 6.086) were still close to the exact values, so most of the shift comes from the long-time prediction.

This run also used three input frequencies instead of two, and the third was a slow frequency at $\omega = 0.117$, which does not match any real energy gap. What we mean by this is that the FAN uses the tallest peaks in the spectrum of the training data as its input frequencies. A frequency of 0.117 corresponds to a period of $2\pi/0.117 \approx 54$, which is much longer than our training window of $t \le 20$, and it is also below the frequency resolution of $2\pi/20 \approx 0.31$ for this window. So it is not a real oscillation in the data; since the spectrum only has two real peaks, asking for a third picked up a low-frequency artifact. This means the run is not exactly comparable with Section 4.1, and repeating it with two input frequencies would separate the two effects. Since the method only learns from short-time data, even small errors in that data get bigger when the model predicts far into the future.

<p align="center"> <img src="figures/TFIM_N3_c_clean_correlation.png" alt="Figure 4" width="600"><br> <em>Figure 4: Correlation function and spectrum for the 3-qubit TFIM trained on Trotterized circuit data (c_clean).</em> </p>
4.3 Chaotic MFIM

After the TFIM, we moved on to the mixed-field Ising model (MFIM) (Figure 5). The MFIM uses the same Ising chain, but adds an extra field of $m = 0.5$ in the Z direction (with $h = -1.05$). This makes the model chaotic, and it also breaks the bit-flip symmetry. So the MFIM needs 27 Pauli strings instead of 11. The main (tallest) spectral peak is predicted at $\omega = 2.358$, compared to the exact excitation energy of 2.346, so it is off by only 0.012. The prediction error is 0.181 with the FAN and 0.206 with $H_{tr}$ only, so the FAN still helps, but much less than for the TFIM, where it reduced the error by more than four times. The smaller peaks are also less accurate than the main one. The reason is that the chaotic model has many more frequencies in its dynamics: there are 5 strong exact peaks for the MFIM, compared to only 2 for the TFIM. With only $t \le 20$ of training data, these are harder to pick out, and one of our 4 input frequencies (5.881) was more than 1.0 away from every exact energy. Still, the main peak is predicted accurately, which matches what the paper shows for the chaotic case.

<p align="center"> <img src="figures/MFIM_N3_c_exact_correlation.png" alt="Figure 5" width="600"><br> <em>Figure 5: Correlation function and spectrum for the 3-qubit chaotic MFIM trained on exact data.</em> </p>
4.4 8-Qubit TFIM: Exact Training Data

Next, we moved from 3 qubits to 8 qubits for the TFIM (Figure 6). With 8 qubits, the truncated basis has 36 Pauli strings, and we gave the FAN 7 input frequencies. The paper does not give the network size it used for 8 qubits, so we kept the same settings as for 3 qubits. Here the method only partly works. The FAN lowers the prediction error from 0.256 ($H_{tr}$ only) to 0.194, so it still helps, but the improvement is smaller than for 3 qubits. The predicted spectrum has eight peaks, and on average they are 0.10 away from the nearest exact excitation energy. Some peaks match well (1.501 vs 1.464, 6.159 vs 6.140), but others are off by about 0.2. The reason is that the 8-qubit system has 11 strong exact peaks between 1.46 and 7.66, and some of them are very close together (for example 2.780 and 2.878, or 4.051 and 4.193). With only $t \le 20$ of training data, the frequency resolution is about 0.31, so two peaks that are closer than this look like one peak in the training data, and the FAN cannot get both of them. Also, with more qubits, the truncated basis leaves out more of the full dynamics, so $H_{tr}$ is a rougher approximation: the truncation error of the correlation function is 0.155 for 8 qubits, compared to 0.127 for 3 qubits.

<p align="center"> <img src="figures/TFIM_N8_c_exact_correlation.png" alt="Figure 6" width="600"><br> <em>Figure 6: Correlation function and spectrum for the 8-qubit TFIM trained on exact data.</em> </p>
4.5 8-Qubit TFIM: Noisy Circuit Data

Lastly, we trained on simulated hardware data for 8 qubits, to see how the method works with data that looks like it came from a real quantum computer. We used the c_shots data from Section 3.3, with depolarizing, amplitude damping and phase damping noise and 8,192 shots per measurement. On our first try the prediction blew up (Figure 7, top), with an error of 4.163. The reason why this happened is the input frequencies. The noise makes the coefficients slowly decay over time, and when we take the spectrum of the short-time data, this decay shows up as peaks at very low frequencies. Because of this, the frequency selection picked $\omega = 0.125$, 0.453 and 0.769 as input frequencies, but none of these are real energy gaps (the lowest exact excitation energy is 1.464). When the FAN is given these slow frequencies, it creates slow oscillations that make the prediction drift further and further away over long times. When we ignored input frequencies below 1.0 (Figure 7, bottom), the prediction became stable and the error dropped to 0.201. This is almost the same as the 0.194 we got with exact data. Figure 8 shows the spectrum for this run. The peaks are on average 0.167 away from the exact excitation energies, and the best one is at 6.347 vs 6.357. So it is evident that the method can still work with noisy data, but the input frequencies need to be checked first. The cutoff of 1.0 was our own choice and is not part of the paper's method. We think it is reasonable, because the noise makes the signal decay, and this decay shows up as fake slow peaks.

<p align="center"> <img src="figures/TFIM_N8_c_shots_coefficients.png" alt="Figure 7, top" width="700"><br> <img src="figures/TFIM_N8_c_shots_minfreq1_coefficients.png" alt="Figure 7, bottom" width="700"><br> <em>Figure 7: Pauli coefficients for the 8-qubit TFIM trained on noisy circuit data (c_shots), before (top) and after (bottom) ignoring input frequencies below 1.0.</em> </p> <p align="center"> <img src="figures/TFIM_N8_c_shots_minfreq1_correlation.png" alt="Figure 8" width="600"><br> <em>Figure 8: Correlation function and spectrum for the 8-qubit TFIM trained on noisy circuit data, with input frequencies below 1.0 ignored.</em> </p>
4.6 Summary of Results
<p align="center"><em>Table 1: Prediction error and spectral peaks for all cases.</em></p>
Case	Training data	Prediction error (FAN)	Prediction error (H_tr only)	Spectral peaks: predicted vs exact
TFIM, N = 3	Exact	0.063	0.277	3.379, 6.096 vs 3.384, 6.098
TFIM, N = 3	Circuit, no noise (c_clean)	0.273	0.277	3.329, 6.050 vs 3.384, 6.098
MFIM, N = 3	Exact	0.181	0.206	Main peak 2.358 vs 2.346
TFIM, N = 8	Exact	0.194	0.256	Mean distance to exact lines 0.10
TFIM, N = 8	Circuit, noise + shots (c_shots)	4.163	0.256	Mean distance 0.076 (not meaningful, prediction drifts)
TFIM, N = 8	c_shots, input frequencies below 1.0 ignored	0.201	0.256	Mean distance 0.167; best 6.347 vs 6.357
5 Comparison with the Paper

To see how close we got to the paper, we compared our results with what the paper reports for each figure. The paper does not give numbers for its prediction errors, it only shows the plots and describes them, so for most points we compare against the statements in the paper. Table 2 shows the comparison.

<p align="center"><em>Table 2: Comparison between the paper's reported results and ours.</em></p>
What we compared	Paper	Ours	Same?
Pauli strings, 3-qubit transverse-field model	11	11 (the symmetry rule gives 13, two XX strings are always zero)	Yes
Pauli strings, 8-qubit transverse-field model	36	36	Yes
Pauli strings without symmetry (3 qubits)	27	27 (used for the mixed-field model)	Yes
Network settings, 3 qubits	L = 3, d_h = 10, 5,579 parameters	L = 3, d_h = 10, 5,568 parameters	Almost (differ by 11)
Network settings, 8 qubits	Only the total given: 199,909 parameters	Same settings as 3 qubits: 199,873 parameters	Almost (differ by 36)
Fig. 3(a): coefficients Y₀Y₁ and Z₁Z₂	Prediction matches exact, H_tr only drifts off	Same, error 0.063 vs 0.277	Yes
Fig. 3(b): spectrum, transverse-field model	Peaks consistent with exact	3.379 and 6.096 vs exact 3.384 and 6.098	Yes
Fig. 3(b): relative errors of C(t)	Both below 0.1 for t ≤ 100	Average 0.127 (truncation) and 0.082 (prediction), highest 0.284 and 0.370	No, ours are larger
Fig. 3(c): errors, mixed-field model	Truncation error much larger than prediction error	Prediction 0.232 is larger than truncation 0.178 (averages)	No
Fig. 3(c): spectrum, mixed-field model	Consistent with exact	Main peak 2.358 vs 2.346, smaller peaks off	Partly
Fig. 4: 8 qubits, hardware data	Real IBM data, peaks agree with exact within the 0.063 uncertainty	Simulated noise, peaks on average 0.167 away (best 6.347 vs 6.357), only after ignoring frequencies below 1.0	Partly

The biggest difference is in the relative errors of the correlation function. For the TFIM, the paper says both relative errors stay below 0.1 up to $t = 100$, but ours go above 0.1 at some times. The truncation error does not depend on our network at all, since it only compares the exact truncated and full correlation functions. So the difference most likely comes from how the relative error is defined. The paper does not give the formula for this panel, and we divided by the largest value of the imaginary part of the full correlation function, which may not be what they did. As a check, dividing $|C_{tr}(t) - C(t)|$ by $|C(t)|$ at each time instead, using the full complex correlation function, gives an average truncation error of about 0.04 for the 3-qubit TFIM, which is below the paper's 0.1.

For the MFIM, the paper says the truncation error is much larger than the prediction error, but for us it is the other way around. We think the reason is the input frequencies. The paper does not say how many it used, we used 4, and one of them (5.881) does not match any real energy, which most likely made our prediction worse.

For 8 qubits the comparison is only rough, because the paper used real data from IBM's ibm_phoenix quantum computer. Since we do not have access to quantum hardware, we simulated the noise instead to replicate that. The paper reports peaks that agree with exact diagonalization within the uncertainty of 0.063, but only some of our peaks are that close, and we only got a stable prediction after ignoring input frequencies below 1.0, which the paper does not mention.

We also noticed that predicting longer made our peaks sharper, but not always closer to the exact energies. For the 3-qubit TFIM the short-data peaks were already 0.002 away on average and the predicted ones were 0.004 away, and for 8 qubits it was 0.064 and 0.099. So, for us the main benefit was sharper peaks, which helps the most when two energies are close together.

6 Challenges

The authors combined aspects from quantum mechanics, quantum computing, mathematics, and machine learning into one framework. This meant that much underlying theory needed to be learned and understood to design the architecture for our framework.

Determining how we would simulate noise was another matter we had to sort out to verify if our implementation functioned in a noisy environment. The authors used IBM's ibm_phoenix hardware for their implementation; however, we decided to use PennyLane as our quantum library for Python code. Ultimately, we thought our familiarity with it would be useful and that its noise channels would make simulating hardware noise straightforward.

Simulating the circuits was also slow. Density matrix simulation gets much more expensive with every qubit added, which is part of why we replaced the Bell pairs with a depolarizing channel (9 qubits instead of 17 for the 8-qubit case). Even then, each noisy 8-qubit circuit took about 63 seconds, and with 36 Pauli strings at 101 time points, one data set took about 11 hours spread over 16 cores. We had to make the data generation run in parallel and resume after interruptions to finish it.

Some details were not given in the paper, such as the number of input frequencies and the network size for 8 qubits, so we had to infer them. Matching the paper's Pauli string counts and parameter counts helped confirm our choices. Finally, each training run took 30 to 60 minutes, which limited how many settings we could try.

7 Conclusion

We implemented the framework from Learning Quantum Operator Dynamics from Short-Time Data end to end, from preparing the initial states and running the Trotterized circuits in PennyLane to training the FAN in PyTorch. For the 3-qubit TFIM trained on exact data, the model followed the exact coefficients all the way to $t = 100$ and reduced the prediction error by more than four times compared to $H_{tr}$ alone, with both spectral peaks within 0.005 of the exact values. With simulated noisy data for 8 qubits, the method worked almost as well as with exact data once fake low-frequency inputs were removed.

We also found some limits. Predicting longer made the peaks sharper, but not more accurate than the peaks from the short training data, and Trotter error in the training data carried straight through to the prediction. Next steps would be to test on real hardware or a more realistic noise model, repeat the Trotterized case with two input frequencies, and try a larger network for bigger systems.

References

[1] J. Li, S. Iso, S. Matsuura, L. Wang, and X. Wang, "Learning Quantum Operator Dynamics from Short-Time Data," Oct. 14, 2026, arXiv: arXiv:2603.14699. doi: 10.48550/arXiv.2603.14699.

[2] "Ising model," Wikipedia. Nov. 23, 2026. Accessed: Nov. 29, 2026. [Online]. Available: https://en.wikipedia.org/w/index.php?title=Ising_model&oldid=1387301398

[3] "Transverse-field Ising model," Wikipedia. Apr. 25, 2026. Accessed: Nov. 29, 2026. [Online]. Available: https://en.wikipedia.org/w/index.php?title=Transverse-field_Ising_model&oldid=1351006029

[4] "Heisenberg picture," Wikipedia. Jul. 20, 2026. Accessed: Nov. 29, 2026. [Online]. Available: https://en.wikipedia.org/w/index.php?title=Heisenberg_picture&oldid=1365136501

[5] J. Ostmeyer, "Suzuki-Trotter Decompositions and other Methods for Quantum Time Evolution," Oct. 30, 2026, arXiv: arXiv:2609.19184. doi: 10.48550/arXiv.2609.19184.

[6] M. A. Nielsen and I. L. Chuang, Quantum Computation and Quantum Information, 10th anniversary ed. Cambridge, U.K.: Cambridge University Press, 2010, ch. 8.
