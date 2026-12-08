"""
Neural ODE and FAN training
"""
import numpy as np
import torch
from torchdiffeq import odeint

from fan import FAN
from pauli_basis import local_pauli_basis
from operator_inputs import build_Htr, build_h0, extract_w_raw
from data_generator import N, model, dt, p


def ode_solve(fan: FAN, Htr, h0, t_eval, step_size=0.005):
    """
    Solve dh/dt = H_tr h(t) + G(t) h(0) from t = 0 with fixed-step RK4 (torchdiffeq) from paper

    Args:
        fan: FAN giving G(t)
        Htr: truncated Hamiltonian
        h0: initial state at t = 0
        t_eval: times at which to return h
        step_size: RK4 step size, 0.005 from paper (0.02 is ~3x faster, changes h by ~1e-4)

    Returns:
        h(t)
    """
    t_eval = torch.as_tensor(t_eval, dtype=torch.float32)

    # float32 to match FAN
    Htr = torch.as_tensor(Htr, dtype=torch.float32)
    h0 = torch.as_tensor(h0, dtype=torch.float32)

    def ode(t, h): 
        dh = Htr @ h + fan(t) @ h0
        return dh

    h = odeint(ode, h0, t_eval, method="rk4", options={"step_size": step_size})
    return h 


def sample_times(n_data, rng):
    """
    Pick the training time indices for one iteration. It will at most have half the times
    Described in Appendix F of paper

    Returns:
        Sorted array of indices of the selected time points
    """
    n_max = n_data // 2
    start = rng.integers(n_data) 

    # take all the remaining points
    if start >= n_data - n_max:
        return np.arange(start, n_data)

    # take n_max points
    picked = rng.choice(np.arange(start + 1, n_data), size=n_max - 1, replace=False) # subset of n_max time points from [start, end]
    return np.concatenate([[start], np.sort(picked)])


def train(fan, Htr, h0, times, c, iters=1000, seed=0, step_size=0.005):
    """
    Fit the FAN so the ODE solution matches the data c_i(t) 

    Returns:
        List of the loss at every iteration.
    """
    rng = np.random.default_rng(seed)
    times = torch.as_tensor(times, dtype=torch.float32)
    c = torch.as_tensor(c, dtype=torch.float32)
    optimizer = torch.optim.Adam(fan.parameters(), lr=1e-3)

    losses = []
    for it in range(iters):
        idx = torch.as_tensor(sample_times(len(times), rng))
        h = ode_solve(fan, Htr, h0, times[:idx[-1] + 1], step_size)
        pred = h[idx]

        loss = ((pred - c[idx]) ** 2).mean()  # Loss function from paper

        optimizer.zero_grad()
        loss.backward() # backpropagation, computes new grad
        optimizer.step() # uses grad to step 

        losses.append(loss.item())
        if it % 50 == 0 or it == iters - 1:
            print(f"iter {it:4d}  loss {loss.item():.3e}  batch t in [{times[idx[0]]:.1f}, {times[idx[-1]]:.1f}]")
    return losses


if __name__ == "__main__":
    data_file = f"data_{model}_N{N}.npz"
    data_type = "c_clean"   
    n_freqs = 3            
    iters = 1000

    labels = local_pauli_basis(N, model=model)
    Htr = build_Htr(p, labels)
    h0 = build_h0(labels)
    data = np.load(data_file)
    times, c = data["times"], data[data_type]
    w_raw = extract_w_raw(p, labels, c, dt, n_freqs)

    print(f"{model} N={N}: {p}, dt={dt}, {len(labels)} Pauli strings, {len(times)} data points, data={data_type}")
    print("w_raw:", np.round(w_raw, 4))

    fan = FAN(len(labels), w_raw=w_raw)
    print("FAN parameters:", sum(q.numel() for q in fan.parameters()))

    losses = train(fan, Htr, h0, times, c, iters=iters)

    out = f"fan_{model}_N{N}_{data_type}.pt"
    torch.save({"state_dict": fan.state_dict(), "w_raw": w_raw, "labels": labels,
                "params": p, "dt": dt, "data_type": data_type, "losses": losses}, out)
    print("saved", out)