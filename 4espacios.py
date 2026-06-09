import numpy as np
from fractions import Fraction

def simplify_vector(v, tol=1e-10, max_den=20):
    v = np.array(v, dtype=float).ravel()
    v[np.abs(v) < tol] = 0.0
    if not np.any(v):
        return np.zeros_like(v, dtype=int)
    v = v / np.max(np.abs(v))
    fr = [Fraction(x).limit_denominator(max_den) for x in v]
    den = int(np.lcm.reduce([f.denominator for f in fr])) if fr else 1
    ints = np.array([int(f * den) for f in fr], dtype=int)
    nz = np.flatnonzero(ints)
    if nz.size and ints[nz[0]] < 0:
        ints = -ints
    g = int(np.gcd.reduce(np.abs(ints))) if ints.size else 1
    if g > 1:
        ints //= g
    return ints

def pretty_four_spaces(A, max_den=20):
    A = np.array(A, dtype=float)
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    tol = max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    r = int(np.sum(s > tol))

    # Pivotes por crecimiento de rango (conciso)
    col_piv, C = [], np.empty((m, 0))
    for j in range(n):
        Cn = np.c_[C, A[:, j]]
        if np.linalg.matrix_rank(Cn, tol) > np.linalg.matrix_rank(C, tol):
            col_piv.append(j); C = Cn
    row_piv, R = [], np.empty((0, n))
    for i in range(m):
        Rn = np.r_[R, A[i:i+1, :]]
        if np.linalg.matrix_rank(Rn, tol) > np.linalg.matrix_rank(R, tol):
            row_piv.append(i); R = Rn

    # Bases
    col_basis = [A[:, j] for j in col_piv]
    row_basis = [A[i, :] for i in row_piv]
    null_basis = Vt[r:, :].T          # N(A)
    leftnull_basis = U[:, r:]         # N(A^T)

    return {
        "rank": r,
        "Col(A)_idx": col_piv,
        "Row(A)_idx": row_piv,
        "Col(A)":   [simplify_vector(v, tol, max_den) for v in col_basis],
        "Row(A)":   [simplify_vector(v, tol, max_den) for v in row_basis],
        "Null(A)":  [simplify_vector(v, tol, max_den) for v in null_basis.T],
        "Null(A^T)":[simplify_vector(v, tol, max_den) for v in leftnull_basis.T],
    }

# ---- Ejemplo con tu matriz ----
if __name__ == "__main__":
    A = np.array([[2,-1,3],
                  [1, 0,2],
                  [4,-2,6]], float)

    S = pretty_four_spaces(A)
    print("rango(A):", S["rank"])
    print("pivotes columna:", S["Col(A)_idx"])
    print("pivotes fila:", S["Row(A)_idx"])
    for k in ["Col(A)", "Row(A)", "Null(A)", "Null(A^T)"]:
        print(f"\n{k}:")
        for v in S[k]:
            print(v)
