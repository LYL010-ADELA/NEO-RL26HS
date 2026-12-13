# Numerical check of the counterexample to Theorem 3.3 (report, Section 3; poster, Fig. 1).
#
# Theorem 3.3 as published: for an eigenpair (lambda, f) of L = I + Gamma - P and a start node v0 with
# zeta(v0) > lambda, there is a path v0 -> ... -> vk with strictly increasing |f| and zeta(vk) <= lambda.
# The proof needs f(v0) != 0, which the statement omits. On this 6-node graph the second eigenvector is 0
# at v0 = 0 and at all its neighbours, so no such path starts at v0 although zeta(v0) = 4 > lambda = 1.
#
# python theory/counterexample_thm33.py      (needs only numpy)
import numpy as np

EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5)]  # undirected
N = np.array([4, 2, 1, 0, 0, 0], float)  # visit counts; we use zeta = N, as the published statement does
V0 = 0
TOL = 1e-9

n = len(N)
A = np.zeros((n, n))
for i, j in EDGES:
    A[i, j] = A[j, i] = 1
P = A / A.sum(1, keepdims=True)  # random-walk transition matrix D^-1 A
L = np.eye(n) + np.diag(N) - P   # source Laplacian L_zeta

# L is similar to a symmetric matrix, so its eigenvalues are real; take real parts of the solver output
lam, F = np.linalg.eig(L)
order = np.argsort(lam.real)
lam, F = lam.real[order], F.real[:, order]


def increasing_paths(f, lam_k):
    """All nodes reachable from V0 along strictly increasing |f| that end with zeta <= lambda (DFS)."""
    ends, stack = set(), [V0]
    while stack:
        v = stack.pop()
        if N[v] <= lam_k + TOL and v != V0:
            ends.add(int(v))
            continue
        stack += [w for w in np.flatnonzero(A[v]) if abs(f[w]) > abs(f[v]) + TOL]
    return sorted(ends)


print(f'graph: {n} nodes, edges {EDGES}; visit counts N = {N.astype(int).tolist()}; start v0 = {V0}\n')
for k in range(n):
    f = F[:, k] / np.max(np.abs(F[:, k]))  # scale so that max |f| = 1
    if f[np.argmax(np.abs(f))] < 0:
        f = -f
    hyp = N[V0] > lam[k]
    ends = increasing_paths(f, lam[k]) if hyp else None
    print(f'eigenvector {k + 1}: lambda = {lam[k]:.4f}, f = {(np.round(f, 3) + 0.0).tolist()}')
    if hyp:
        print(f'   zeta(v0) = {N[V0]:.0f} > lambda; f(v0) = {f[V0]:.3f}; '
              f'increasing paths from v0 end at {ends if ends else "no node (theorem fails)"}')

# The two eigenvectors shown in the report and on the poster
f2 = F[:, 1] / np.max(np.abs(F[:, 1]))
assert abs(lam[1] - 1) < 1e-9, lam[1]
assert np.allclose(np.abs(f2), [0, 0, 0, 1, 1, 0], atol=1e-9)  # f = (0, 0, 0, 1, -1, 0) up to sign
assert N[V0] > lam[1] and increasing_paths(f2, lam[1]) == []
assert increasing_paths(F[:, 0], lam[0])  # the first eigenvector does give a path (0 -> 2 -> 3)
print('\nchecked: for the 2nd eigenvector (lambda = 1) the hypothesis zeta(v0) > lambda holds, f(v0) = 0, '
      'and no path of strictly increasing |f| starts at v0.')
