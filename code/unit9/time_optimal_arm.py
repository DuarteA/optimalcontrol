"""Functions of A_9_TimeOptimalPathSpeed.ipynb (Assignment 1, 2022-2023: time-optimal
trajectories along a path and for a two-link robot arm), collected in a module so
that make_arm_exercise_figures.py can produce the figures of the Unit 9 slides."""
import numpy as np, time

# ------------------------------------------------------------------ path
def path_points(omegai, si, xi0, s):
    """x(s), y(s), theta(s), omega(s) of the path made of lines (omega=0) and arcs."""
    x0, y0, th0 = xi0
    s = np.atleast_1d(s).astype(float)
    starts = np.r_[0.0, si[:-1]]
    # state at the start of each piece
    P = [(x0, y0, th0)]
    for w, a, b in zip(omegai, starts, si):
        x, y, th = P[-1]; d = b - a
        if w == 0:
            P.append((x + np.cos(th)*d, y + np.sin(th)*d, th))
        else:
            P.append((x + (np.sin(th + w*d) - np.sin(th))/w, y - (np.cos(th + w*d) - np.cos(th))/w, th + w*d))
    idx = np.clip(np.searchsorted(si, s, side="right"), 0, len(si) - 1)
    out = np.zeros((len(s), 4))
    for n, (sv, i) in enumerate(zip(s, idx)):
        x, y, th = P[i]; w = omegai[i]; d = sv - starts[i]
        if w == 0:
            out[n] = (x + np.cos(th)*d, y + np.sin(th)*d, th, 0.0)
        else:
            out[n] = (x + (np.sin(th + w*d) - np.sin(th))/w, y - (np.cos(th + w*d) - np.cos(th))/w, th + w*d, w)
    return out

# ------------------------------------------------------------------ coefficients of a(t) on one interval
def coefficients(s, v, s1, v1, tau, dv):
    """c1, c2 such that a(t)=c1+c2(t-k tau) moves (s,v) -> (s1,v1) in one step (grid units)."""
    ds = dv*tau
    Dv = (v1 - v)*dv; Ds = (s1 - s - v)*ds        # = c1 tau^2/2 + c2 tau^3/6
    c1 = (tau**3/6*Dv - tau**2/2*Ds)/(-tau**4/12)
    c2 = (-tau**2/2*Dv + tau*Ds)/(-tau**4/12)
    return c1, c2

# ------------------------------------------------------------------ dynamic programming (minimum number of steps)
def min_time_dp(n_states, successors, start, target):
    """Minimum-time DP: stage cost 1 per step, J = 0 at the target.  J_k(x) = 1 + min_{x'} J_{k+1}(x').
    Iterated backwards until nothing changes (a shortest path with unit weights, as in Unit 3).
    successors[i] is an array of the states reachable from i in one step."""
    pred = [[] for _ in range(n_states)]
    for i, succ in enumerate(successors):
        for j in succ:
            pred[j].append(i)
    J = np.full(n_states, np.inf); J[target] = 0
    frontier = [target]; k = 0
    while frontier and np.isinf(J[start]):        # one DP stage per pass
        k += 1; new = []
        for j in frontier:
            for i in pred[j]:
                if np.isinf(J[i]):
                    J[i] = k; new.append(i)
        frontier = new
    if np.isinf(J[start]):
        raise RuntimeError("no feasible trajectory: refine the grid or relax the constraints")
    # optimal policy: from x, go to a successor with J one smaller
    path = [start]
    while path[-1] != target:
        i = path[-1]
        path.append(next(j for j in successors[i] if J[j] == J[i] - 1))
    return path

# ------------------------------------------------------------------ Assignment 1.1
def _grid(si, tau, deltav, Mv):
    ds = deltav*tau
    Ms = int(round(si[-1]/ds))
    assert abs(Ms*ds - si[-1]) < 1e-9, "s_L must be a multiple of delta_s = delta_v*tau"
    return ds, Ms

def timeoptimalpathspeed(omegai, si, tau, deltav, L2, Na, Mv, return_all=False):
    omegai = np.asarray(omegai, float); si = np.asarray(si, float)
    ds, Ms = _grid(si, tau, deltav, Mv)
    L1, L3 = Na*deltav/tau, Mv*deltav
    nv = Mv + 1; n = (Ms + 1)*nv
    idx = lambda s, v: s*nv + v
    # largest |omega| met between two grid points (the path is a few pieces of constant curvature)
    piece = np.clip(np.searchsorted(si, np.arange(Ms + 1)*ds, side="right"), 0, len(si) - 1)
    absw = np.abs(omegai)
    Wmax = np.array([[absw[min(i, j):max(i, j) + 1].max() for j in range(len(si))] for i in range(len(si))])
    dV = np.arange(-Na, Na + 1); w = Na//2 + 1; dS = np.arange(-w, w + 1)
    DV, DS = np.meshgrid(dV, dS, indexing="ij"); DV = DV.ravel(); DS = DS.ravel()
    succ = []
    for s in range(Ms + 1):
        for v in range(nv):
            v1 = v + DV; s1 = s + v + DS
            ok = (v1 >= 0) & (v1 <= Mv) & (s1 >= 0) & (s1 <= Ms)
            v1, s1 = v1[ok], s1[ok]
            c1, c2 = coefficients(s, v, s1, v1, tau, deltav)
            # largest speed inside the interval: an end point, or the vertex of the parabola v(t)
            tstar = np.where(c2 < 0, -c1/np.where(c2 < 0, c2, -1.0), -1.0)
            vertex = np.where((tstar > 0) & (tstar < tau), v*deltav + c1*tstar + c2*tstar**2/2, 0.0)
            vint = np.maximum(np.maximum(v, v1)*deltav, vertex)
            wint = Wmax[piece[s], piece[s1]]
            ok = (np.abs(c1) <= L1 + 1e-9) & (np.abs(c1 + c2*tau) <= L1 + 1e-9)
            ok &= (wint*vint**2 <= L2 + 1e-9) & (vint <= L3 + 1e-9)
            succ.append(idx(s1[ok], v1[ok]))
    path = min_time_dp(n, succ, idx(0, 0), idx(Ms, 0))
    S = np.array([p//nv for p in path]); V = np.array([p % nv for p in path])
    c = np.array([coefficients(S[k], V[k], S[k+1], V[k+1], tau, deltav) for k in range(len(path) - 1)]).T
    if return_all:
        return c, dict(S=S*ds, V=V*deltav, h=len(path) - 1, T=(len(path) - 1)*tau, L1=L1, L3=L3)
    return c

# ------------------------------------------------------------------ robot arm
ARM = dict(L1=0.7, L2=0.7, r1=0.35, r2=0.35, m1=0.2, m2=0.2, I1=0.033, I2=0.033)

def inverse_kinematics(x, y, p=ARM):
    th2 = np.arccos((x**2 + y**2 - (p["L1"]**2 + p["L2"]**2))/(2*p["L1"]*p["L2"]))
    th1 = np.arctan(y/x) - np.arcsin(p["L2"]/np.sqrt(x**2 + y**2)*np.sin(th2))
    return th1, th2

def torques(th2, dth1, dth2, ddth1, ddth2, p=ARM):
    """Dynamics of the assignment: M(theta2) theta_dd + C(theta2, theta_d) theta_d."""
    m11 = p["m1"]*p["r1"]**2 + p["I1"] + p["m2"]*(p["L1"]**2 + p["r2"]**2 + 2*p["L1"]*p["r2"]*np.cos(th2)) + p["I2"]
    m12 = p["m2"]*(p["L1"]*p["r2"]*np.cos(th2) + p["r2"]**2) + p["I1"]      # as written in the assignment
    m22 = p["m2"]*p["r2"]**2 + p["I2"]
    c121 = -p["m2"]*p["L1"]*p["r2"]*np.sin(th2)
    tau1 = m11*ddth1 + m12*ddth2 + c121*dth2*dth1 + (c121*dth1 + c121*dth2)*dth2
    tau2 = m12*ddth1 + m22*ddth2 - c121*dth1*dth1
    return tau1, tau2

def joint_path(omegai, si, xi0, s_grid):
    """theta(s), theta'(s), theta''(s) along the path (derivatives w.r.t. arc length, finite differences)."""
    h = 1e-5
    def q(s):
        P = path_points(omegai, si, xi0, s); return np.stack(inverse_kinematics(P[:, 0], P[:, 1]), 1)
    s_in = np.clip(s_grid, h, si[-1] - h)
    q0, qp, qm = q(s_grid), q(s_in + h), q(s_in - h)
    return q0, (qp - qm)/(2*h), (qp - 2*q(s_in) + qm)/h**2

def timeoptimalarmspeed(omegai, si, tau, deltav, taubar, Mv, xi0, return_all=False):
    omegai = np.asarray(omegai, float); si = np.asarray(si, float)
    ds, Ms = _grid(si, tau, deltav, Mv)
    nv = Mv + 1; n = (Ms + 1)*nv
    idx = lambda s, v: s*nv + v
    sg = np.arange(Ms + 1)*ds
    Q, Qp, Qpp = joint_path(omegai, si, xi0, sg)
    def tau_at(sidx, sd, sdd):          # joint torques at path point sidx, path speed sd, path acceleration sdd
        th2 = Q[sidx, 1]
        dth = Qp[sidx]*sd[..., None]; ddth = Qp[sidx]*sdd[..., None] + Qpp[sidx]*sd[..., None]**2
        return torques(th2, dth[..., 0], dth[..., 1], ddth[..., 0], ddth[..., 1])
    # a generous bound on the path acceleration, to limit the candidate successors
    t1, t2 = torques(Q[:, 1], 0*Q[:, 0], 0*Q[:, 0], Qp[:, 0], Qp[:, 1])
    A = 1.5*taubar/np.min(np.maximum(np.abs(t1), np.abs(t2)))
    nV = int(np.ceil(A*tau/deltav)); nS = int(np.ceil(A*tau**2/2/ds)) + 1
    DV, DS = np.meshgrid(np.arange(-nV, nV + 1), np.arange(-nS, nS + 1), indexing="ij"); DV = DV.ravel(); DS = DS.ravel()
    succ = []
    for s in range(Ms + 1):
        for v in range(nv):
            v1 = v + DV; s1 = s + v + DS
            ok = (v1 >= 0) & (v1 <= Mv) & (s1 >= 0) & (s1 <= Ms)
            v1, s1 = v1[ok], s1[ok]
            c1, c2 = coefficients(s, v, s1, v1, tau, deltav)
            # torque test at t = k tau, from both sides: start of this interval and end of it
            a0 = tau_at(np.full(len(s1), s), np.full(len(s1), v*deltav), c1)
            a1 = tau_at(s1, v1*deltav, c1 + c2*tau)
            ok = (np.maximum(np.abs(a0[0]), np.abs(a0[1])) <= taubar) & (np.maximum(np.abs(a1[0]), np.abs(a1[1])) <= taubar)
            succ.append(idx(s1[ok], v1[ok]))
    path = min_time_dp(n, succ, idx(0, 0), idx(Ms, 0))
    S = np.array([p//nv for p in path]); V = np.array([p % nv for p in path])
    c = np.array([coefficients(S[k], V[k], S[k+1], V[k+1], tau, deltav) for k in range(len(path) - 1)]).T
    if return_all:
        return c, dict(S=S*ds, V=V*deltav, h=len(path) - 1, T=(len(path) - 1)*tau, A=A, nV=nV, nS=nS)
    return c

def evaluate(c, tau, n=50):
    """s(t), v(t), a(t) on a fine time grid from the coefficients c (2 x h)."""
    t, s, v, a = [0.0], [0.0], [0.0], [c[0, 0]]
    for k in range(c.shape[1]):
        c1, c2 = c[:, k]; s0, v0 = s[-1], v[-1]
        tt = np.linspace(0, tau, n + 1)[1:]
        t += list(k*tau + tt); a += list(c1 + c2*tt)
        v += list(v0 + c1*tt + c2*tt**2/2); s += list(s0 + v0*tt + c1*tt**2/2 + c2*tt**3/6)
    return np.array(t), np.array(s), np.array(v), np.array(a)
