"""Single vs. multiple shooting on the simplest unstable system (Unit 9,
slide "Discussion on conditioning"):

    x_{k+1} = a x_k + u_k,  a = 1.5,  x_0 = 1,
    minimize  sum_{k<h} (x_k^2 + u_k^2) + x_h^2.

The problem is linear-quadratic, so one Gauss-Newton step solves it exactly
and the exact answer is available from the Riccati recursion of Unit 5.
Any error in the computed inputs is therefore purely numerical.

- single shooting: states eliminated, x = G u + g x_0 with G_{kj} = a^{k-1-j};
  normal equations (I + G^T G) u = -G^T g x_0.
- multiple shooting: segments of m steps, segment start states z_i as extra
  unknowns, continuity (defect) constraints imposed exactly (KKT system).

Numpy only.  Run:  python shooting_linear_unstable.py
"""
import numpy as np


def riccati_inputs(a, h, x0=1.0):
    """Exact optimal inputs from the Riccati recursion (Unit 5)."""
    P, K = 1.0, []
    for _ in range(h):
        K.append(-a*P/(1 + P)); P = 1 + a*a*P - (a*P)**2/(1 + P)
    x, u = x0, []
    for Kk in K[::-1]:
        u.append(Kk*x); x = a*x + u[-1]
    return np.array(u)


def single_shooting(a, h, x0=1.0):
    G = np.zeros((h + 1, h))
    for k in range(1, h + 1):
        for j in range(k):
            G[k, j] = a**(k - 1 - j)
    g = a**np.arange(h + 1)*x0
    u = np.linalg.solve(np.eye(h) + G.T @ G, -G.T @ g)
    return u, np.linalg.cond(G[1:])


def multiple_shooting(a, h, m, x0=1.0):
    S = h//m; n = h + S - 1
    zc = lambda i: h + i - 1                       # column of z_i, i >= 1
    R, r0, C, c0 = [], [], [], []
    for i in range(S):                             # states inside segment i, from z_i
        for l in range(m + (1 if i == S - 1 else 0)):
            r = np.zeros(n); c = 0.0
            if i == 0:
                c = a**l*x0
            else:
                r[zc(i)] = a**l
            for j in range(l):
                r[i*m + j] = a**(l - 1 - j)
            R.append(r); r0.append(c)
    for k in range(h):                             # inputs
        r = np.zeros(n); r[k] = 1.0; R.append(r); r0.append(0.0)
    for i in range(S - 1):                         # defects: end of segment i = z_{i+1}
        r = np.zeros(n); c = 0.0
        if i == 0:
            c = a**m*x0
        else:
            r[zc(i)] = a**m
        for j in range(m):
            r[i*m + j] = a**(m - 1 - j)
        r[zc(i + 1)] -= 1.0
        C.append(r); c0.append(c)
    R, r0 = np.array(R), np.array(r0)
    if S == 1:
        Kmat = R.T @ R
        return np.linalg.solve(Kmat, -R.T @ r0), np.linalg.cond(Kmat)
    C, c0 = np.array(C), np.array(c0)
    Kmat = np.block([[R.T @ R, C.T], [C, np.zeros((S - 1, S - 1))]])
    sol = np.linalg.solve(Kmat, np.r_[-R.T @ r0, -c0])
    return sol[:h], np.linalg.cond(Kmat)


if __name__ == "__main__":
    a, m = 1.5, 10
    print("a = %.1f, multiple shooting with segments of %d steps" % (a, m))
    for h in (10, 20, 40, 60, 80):
        us = riccati_inputs(a, h)
        u1, c1 = single_shooting(a, h)
        u2, c2 = multiple_shooting(a, h, m)
        print("h=%3d  single: cond(dx/du)=%8.1e  max|u-u*|=%8.1e   multiple: cond=%8.1e  max|u-u*|=%8.1e"
              % (h, c1, np.abs(u1 - us).max(), c2, np.abs(u2 - us).max()))
