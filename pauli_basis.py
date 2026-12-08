#Truncated local Pauli basis P_N^tr for the Ising spin chain (Appendix A of the paper)
#
#Each Pauli string is a str of length N, e.g. "YZI", where character k acts on qubit k.
#Steps 1-3 alone give 13 strings for N = 3. Step 4 (dropping X_i X_{i+1}, which are always zero)
#is not stated in the paper, but gives its 11 strings for N = 3 and 36 for N = 8. MFIM N = 3 gives 27.

import itertools

MODELS = ("TFIM", "MFIM")


def is_local(s: str) -> bool: #checks if a Pauli string is local: weight 1, or weight 2 on neighbouring qubits
    support = [k for k, c in enumerate(s) if c != "I"] #qubits with a non-identity letter
    if len(support) == 1:
        return True
    return len(support) == 2 and support[1] - support[0] == 1 #two letters next to each other


#Checks if a Pauli string commutes with S = prod_i X_i (eq S11-S12)
#Y and Z anticommute with X, so the string commutes if it has an even number of Y/Z
def commutes_with_bitflip(s: str) -> bool:
    return sum(c in "YZ" for c in s) % 2 == 0


def is_neighbour_xx(s: str) -> bool: #checks if a Pauli string is X_i X_{i+1}, e.g. "XXI"
    return s.replace("I", "") == "XX" #is_local() already makes sure the X's are neighbours


#Builds the truncated local Pauli basis for an N-qubit Ising chain
def local_pauli_basis(N: int, model: str = "TFIM") -> list:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")

    basis = []
    for letters in itertools.product("IXYZ", repeat=N): #step 1: all 4^N strings
        s = "".join(letters) #('Y','Z','I') -> "YZI"
        if not is_local(s): #step 2: local truncation
            continue
        if model == "TFIM":
            if not commutes_with_bitflip(s): #step 3: bit-flip symmetry
                continue
            if is_neighbour_xx(s): #step 4: XX coefficients are always zero
                continue
        basis.append(s)
    return sorted(basis)


def to_pennylane(s: str): #converts a Pauli string like "YZI" into a PennyLane operator
    import pennylane as qp
    return qp.pauli.string_to_pauli_word(s) #character k -> wire k


#Finds which local strings have a nonzero c_i(t) using exact evolution
#Used to check step 4 (XX coefficients stay zero in the TFIM), only works for small N
def check_nonzero(N: int = 3, h: float = 1.0, m: float = 0.0, times=(0.7, 2.3, 5.1)) -> list:
    import numpy as np
    from scipy.linalg import expm

    paulis = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
              "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}

    def mat(s): #pauli string -> 2^N x 2^N matrix
        out = np.array([[1.0]])
        for c in s:
            out = np.kron(out, paulis[c])
        return out

    def single(letter, k): #e.g. single("X", 1) -> "IXI" for N = 3
        return "I" * k + letter + "I" * (N - k - 1)

    #H = -sum Z_i Z_{i+1} - h sum X_i - m sum Z_i (eq S9)
    H = -sum(mat("I" * i + "ZZ" + "I" * (N - i - 2)) for i in range(N - 1))
    H = H - h * sum(mat(single("X", k)) for k in range(N))
    H = H - m * sum(mat(single("Z", k)) for k in range(N))
    O = sum(mat(single("X", k)) for k in range(N)) #O_X

    candidates = [ "".join(p) for p in itertools.product("IXYZ", repeat=N)
                   if is_local("".join(p)) ]
    nonzero = set()
    for t in times:
        U = expm(-1j * H * t)
        Ot = U.conj().T @ O @ U #Heisenberg picture O(t)
        for s in candidates:
            if abs(np.trace(Ot @ mat(s)).real) / 2**N > 1e-9:
                nonzero.add(s)
    return sorted(nonzero)


if __name__ == "__main__":
    #sizes should match the paper: 11 (N=3 TFIM), 36 (N=8 TFIM), 27 (N=3 MFIM)
    for N, model in [(3, "TFIM"), (8, "TFIM"), (3, "MFIM")]:
        print(f"{model} N={N}: {len(local_pauli_basis(N, model))} strings")
    print("TFIM N=3 basis:", local_pauli_basis(3, "TFIM"))

    #basis should be the same as the strings that are actually nonzero
    print("TFIM N=3 matches exact nonzero coefficients:",
          local_pauli_basis(3, "TFIM") == check_nonzero(3, h=1.0, m=0.0))
    print("MFIM N=3 matches exact nonzero coefficients:",
          local_pauli_basis(3, "MFIM") == check_nonzero(3, h=-1.05, m=0.5))
