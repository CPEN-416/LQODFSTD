"""
Frequency-aware network (FAN) implementation
 
G_ij(t) = sum_m [C_ijm(t) cos(w_hat_m t) + S_ijm(t) sin(w_hat_m t) ]

"""
import torch
import torch.nn as nn
 
 
class FAN(nn.Module):
    # hidden dimension = 10 and layers = 3 for 3-qubit Ising spin system from Appendix F
    def __init__(self, n, w_raw, hidden=10, layers=3):
        """
        Creates the architectue of the Neural Network, inherits torch.nn.Module

        Args:
            n: Number of kept Pauli strings
            w_raw: Raw frequencies of training data
            hidden: hidden dimension (width of each layer)
            layers: number of layers in network
        """
        super().__init__()
        w_raw = torch.as_tensor(w_raw, dtype=torch.float32) # data type conversion

        self.n = n
        self.Nf = len(w_raw) # number of freqs
        self.w_raw = w_raw
        self.Wf = nn.Parameter(torch.eye(self.Nf)) # will change over training, starts as I
 
        # set up network
        dims = [1] + [hidden] * layers # network dimensions at each layer default = [1, 10, 10, 10]
        body = []
        for a, b in zip(dims[:-1], dims[1:]):
            # Wl @ xl + bl
            body += [nn.Linear(a, b)]
            # apply tanh to above
            body += [nn.Tanh()]

        self.body = nn.Sequential(*body)
        self.out = nn.Linear(dims[-1], 2 * n * n * self.Nf)
 
    def forward(self, t):
        """
        Gives G(t) matrix at a certain point in time

        Args:
            t: Time

        Returns:
            G(t) with shape (n, n).
        """
        t = torch.as_tensor(t, dtype=torch.float32).reshape(1) # data type conversion

        # feed t into NN
        hidden_features = self.body(t)
        output = self.out(hidden_features)
        output = output.reshape(2, self.n, self.n, self.Nf) # reshape into envelope functions C and S

        C = output[0]
        S = output[1]
        w_hat = self.Wf @ self.w_raw # compute the adjusted frequencies using Wf

        return (C * torch.cos(w_hat * t) + S * torch.sin(w_hat * t)).sum(-1)