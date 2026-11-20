"""
Truncated local Pauli basis P_N^tr for the Ising spin chain.

What this module does:
----------------------
Builds the list of Pauli strings whose coefficients c_i(t) we record and
feed to the FAN (paper: Appendix A of the Supplemental Material).

Each Pauli string is a str of length N, e.g. "YZI".
Character k acts on qubit (wire) k, and "I" means identity on that qubit.

Rules applied (in order):
  1. Start from every string in {I, X, Y, Z}^N (4^N strings).
  2. Local truncation (weight w <= 2): keep strings with exactly one
     non-identity letter, or exactly two on neighbouring qubits.
  3. TFIM only - bit-flip symmetry (paper Eqs. S11-S12): keep strings that
     commute with S = X_1 X_2 ... X_N, i.e. with an even number of Y/Z.
  4. TFIM only - drop X_i X_{i+1}. These coefficients are identically zero
     for O = sum_i X_i in the TFIM (checked numerically in check_nonzero
     below), but the paper does not state this rule. Steps 1-3 alone give
     13 strings for N=3; adding step 4 gives the paper's 11 (and 36 for N=8).

Expected sizes:  TFIM N=3 -> 11,  TFIM N=8 -> 36,  MFIM N=3 -> 27.
"""

import itertools

MODELS = ("TFIM", "MFIM")


def is_local(s: str) -> bool:
    """Return True if the Pauli string has weight 1, or weight 2 on neighbouring qubits."""
    support = [k for k, c in enumerate(s) if c != "I"]  # qubits with a non-identity letter
    if len(support) == 1:
        return True
    return len(support) == 2 and support[1] - support[0] == 1  # two letters, side by side


def commutes_with_bitflip(s: str) -> bool:
    """Return True if the string commutes with S = prod_i X_i.

    Y and Z each anticommute with X, so the string commutes with S
    exactly when it contains an even number of Y/Z letters.
    """
    return sum(c in "YZ" for c in s) % 2 == 0


def is_neighbour_xx(s: str) -> bool:
    """Return True for strings of the form X_i X_{i+1} (e.g. "XXI")."""
    return s.replace("I", "") == "XX"  # is_local() already ensures the two X's are neighbours


def local_pauli_basis(N: int, model: str = "TFIM") -> list:
    """Build the truncated local Pauli basis for an N-qubit Ising chain.

    Args:
        N: number of qubits.
        model: "TFIM" (integrable, h=1, m=0) applies the symmetry reduction;
               "MFIM" (chaotic, h=-1.05, m=0.5) has no bit-flip symmetry,
               so only the local truncation is applied.

    Returns:
        Sorted list of Pauli strings, e.g. ["IIX", "IXI", ...].
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")

    basis = []
    for letters in itertools.product("IXYZ", repeat=N):  # rule 1: all 4^N strings
        s = "".join(letters)                              # ('Y','Z','I') -> "YZI"
        if not is_local(s):                               # rule 2: local truncation
            continue
        if model == "TFIM":
            if not commutes_with_bitflip(s):              # rule 3: bit-flip symmetry
                continue
            if is_neighbour_xx(s):                        # rule 4: XX coefficients vanish
                continue
        basis.append(s)
    return sorted(basis)


def to_pennylane(s: str):
    """Convert a Pauli string like "YZI" into a PennyLane operator on wires 0..N-1."""
    import pennylane as qp
    return qp.pauli.string_to_pauli_word(s)  # character k -> wire k


def check_nonzero(N: int = 3, h: float = 1.0, m: float = 0.0, times=(0.7, 2.3, 5.1)) -> list:
    """Numerically list which local strings have a nonzero coefficient c_i(t).

    Computes O(t) = e^{iHt} O e^{-iHt} exactly for O = sum_i X_i and
    c_i(t) = Tr[O(t) sigma_i] / 2^N, for a few sample times.
    Used to confirm rule 4 (the XX coefficients stay zero in the TFIM).
    Only practical for small N (dense 2^N x 2^N matrices).
    """
    import numpy as np
    from scipy.linalg import expm

    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
              "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}

    def mat(s):  # Pauli string -> 2^N x 2^N matrix (qubit 0 is the leftmost factor)
        out = np.array([[1.0]])
        for c in s:
            out = np.kron(out, paulis[c])
        return out

    def single(letter, k):  # e.g. single("X", 1) -> "IXI" for N=3
        return "I" * k + letter + "I" * (N - k - 1)

    # Hamiltonian H = -sum Z_i Z_{i+1} - h sum X_i - m sum Z_i (paper Eq. S9)
    H = -sum(mat("I" * i + "ZZ" + "I" * (N - i - 2)) for i in range(N - 1))
    H = H - h * sum(mat(single("X", k)) for k in range(N))
    H = H - m * sum(mat(single("Z", k)) for k in range(N))
    O = sum(mat(single("X", k)) for k in range(N))  # observable O_X

    candidates = [ "".join(p) for p in itertools.product("IXYZ", repeat=N)
                   if is_local("".join(p)) ]
    nonzero = set()
    for t in times:
        U = expm(-1j * H * t)
        Ot = U.conj().T @ O @ U                     # Heisenberg picture O(t)
        for s in candidates:
            if abs(np.trace(Ot @ mat(s)).real) / 2**N > 1e-9:
                nonzero.add(s)
    return sorted(nonzero)


if __name__ == "__main__":
    # Sizes should match the paper: 11 (N=3 TFIM), 36 (N=8 TFIM), 27 (N=3, no symmetry)
    for N, model in [(3, "TFIM"), (8, "TFIM"), (3, "MFIM")]:
        print(f"{model} N={N}: {len(local_pauli_basis(N, model))} strings")
    print("TFIM N=3 basis:", local_pauli_basis(3, "TFIM"))

    # Check the rules against exact evolution: the basis should equal the nonzero set
    print("TFIM N=3 matches exact nonzero coefficients:",
          local_pauli_basis(3, "TFIM") == check_nonzero(3, h=1.0, m=0.0))
    print("MFIM N=3 matches exact nonzero coefficients:",
          local_pauli_basis(3, "MFIM") == check_nonzero(3, h=-1.05, m=0.5))
