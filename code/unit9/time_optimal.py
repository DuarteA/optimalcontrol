"""Time-optimal control: the methods of the Unit 9 section "Time-optimal control".

Running example for methods 1-4: the double integrator  y'' = u, |u| <= 1,
from x0 = (y, v) = (1, 0) to the origin in minimum time.  Its exact solution
(Pontryagin, bang-bang) is u = -1 on [0, 1), u = +1 on [1, 2], T* = 2.

    time_scaling(N)        method 1: T as a decision variable, trapezoidal
                           collocation in sigma = t/T, SLSQP
    switching_times()      method 2: bang-bang structure assumed, the two
                           arc durations are the unknowns
    lp_min_steps(tau)      method 3: discrete-time model, LP feasibility for
                           fixed N + bisection on N
    dp_min_time(...)       method 4: minimum-time function by value
                           iteration on a grid (stage cost tau)
    path_following(...)    method 5: time-optimal speed along a fixed path,
                           convex in b(s) = sdot^2 (Verscheure et al., 2009)
    unicycle_example(), zandvoort_example()

Needs numpy, scipy and cvxpy (pip install cvxpy).  Figures and every number on
the slides: make_time_optimal_figures.py.
"""
import warnings
import numpy as np
from scipy.optimize import minimize, linprog, brentq
from scipy.interpolate import RegularGridInterpolator, splprep, splev

X0 = np.array([1.0, 0.0])
T_STAR = 2.0


# ---------------------------------------------------------------- method 1
def time_scaling(N=20, history=False):
    """Trapezoidal collocation on sigma in [0,1]; unknowns y_k, v_k, u_k, T.
    With history=True, also returns the iterates of the SQP solver."""
    def unpack(z):
        return z[:N+1], z[N+1:2*N+2], z[2*N+2:3*N+3], z[-1]

    def defects(z):
        y, v, u, T = unpack(z)
        h = T / N
        dy = y[1:] - y[:-1] - h/2*(v[1:] + v[:-1])
        dv = v[1:] - v[:-1] - h/2*(u[1:] + u[:-1])
        return np.concatenate([dy, dv, [y[0]-X0[0], v[0]-X0[1], y[-1], v[-1]]])

    s = np.linspace(0, 1, N+1)
    z0 = np.concatenate([1 - s, -np.sin(np.pi*s), -np.cos(np.pi*s), [3.0]])
    bounds = [(None, None)]*(2*N+2) + [(-1, 1)]*(N+1) + [(0.1, 10)]
    hist = [z0.copy()]
    r = minimize(lambda z: z[-1], z0, jac=lambda z: np.r_[np.zeros(3*N+3), 1.0],
                 constraints=[dict(type="eq", fun=defects)], bounds=bounds,
                 method="SLSQP", options=dict(maxiter=500, ftol=1e-12),
                 callback=lambda z: hist.append(np.array(z, copy=True)))
    y, v, u, T = unpack(r.x)
    out = dict(T=T, t=s*T, y=y, v=v, u=u, success=r.success)
    if history:
        out["iterates"] = [dict(zip(("y", "v", "u", "T"), unpack(z))) for z in hist]
    return out


# ---------------------------------------------------------------- method 2
def switching_times():
    """u = -1 for t1, then u = +1 for t2: two unknowns, two end conditions."""
    def end_state(d):
        t1, t2 = d
        y1, v1 = X0[0] + X0[1]*t1 - t1**2/2, X0[1] - t1
        return np.array([y1 + v1*t2 + t2**2/2, v1 + t2])
    r = minimize(lambda d: d.sum(), np.array([0.5, 0.5]), method="SLSQP",
                 bounds=[(0, None)]*2,
                 constraints=[dict(type="eq", fun=end_state)],
                 options=dict(ftol=1e-14))
    return dict(t1=r.x[0], t2=r.x[1], T=r.x.sum())


# ---------------------------------------------------------------- method 3
def di_discrete(tau):
    return np.array([[1, tau], [0, 1]]), np.array([tau**2/2, tau])


def lp_feasible(N, tau, umax=1.0):
    """Is there u_0..u_{N-1}, |u_k| <= umax, with x_N = 0 ?  (an LP)"""
    A, B = di_discrete(tau)
    G = np.column_stack([np.linalg.matrix_power(A, N-1-k) @ B for k in range(N)])
    rhs = -np.linalg.matrix_power(A, N) @ X0
    r = linprog(np.zeros(N), A_eq=G, b_eq=rhs, bounds=[(-umax, umax)]*N,
                method="highs")
    return r.status == 0, (r.x if r.status == 0 else None)


def lp_min_steps(tau=0.1, Nmax=200):
    """Smallest N with a feasible LP, by bisection (feasibility is monotone in N
    because the target is an equilibrium that u = 0 keeps)."""
    log = []
    lo, hi = 0, Nmax                      # lo infeasible, hi feasible
    assert lp_feasible(hi, tau)[0]
    while hi - lo > 1:
        mid = (lo + hi)//2
        ok = lp_feasible(mid, tau)[0]
        log.append((mid, ok))
        if ok:
            hi = mid
        else:
            lo = mid
    _, u = lp_feasible(hi, tau)
    # among the feasible inputs, the LP returns one vertex; report it as is
    A, B = di_discrete(tau)
    x = [X0]
    for uk in u:
        x.append(A @ x[-1] + B*uk)
    return dict(N=hi, T=hi*tau, u=u, x=np.array(x), log=log)


# ---------------------------------------------------------------- method 4
def t_star(y, v):
    """Minimum time to the origin for y''=u, |u|<=1 (Pontryagin, closed form)."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    above = y + v*np.abs(v)/2 > 0
    return np.where(above, v + 2*np.sqrt(np.maximum(y + v**2/2, 0)),
                    -v + 2*np.sqrt(np.maximum(-y + v**2/2, 0)))


def dp_min_time(n=201, L=2.0, tau=0.02, eps=0.05, iters=2000):
    """Value iteration  T(x) = min_u  tau + T(x + tau f(x,u)),  T = 0 on the
    target ball |x| <= eps, on an n x n grid of [-L, L]^2 (semi-Lagrangian,
    with bilinear interpolation)."""
    g = np.linspace(-L, L, n)
    Y, Vv = np.meshgrid(g, g, indexing="ij")
    T = np.full((n, n), 50.0)
    target = np.hypot(Y, Vv) <= eps
    T[target] = 0.0
    for it in range(iters):
        interp = RegularGridInterpolator((g, g), T, bounds_error=False, fill_value=50.0)
        best = np.full_like(T, np.inf)
        for u in (-1.0, 1.0):                  # bang-bang suffices (u = 0 is never better here)
            yn = Y + tau*Vv + tau**2/2*u
            vn = Vv + tau*u
            best = np.minimum(best, tau + interp(np.stack([yn, vn], -1)))
        best[target] = 0.0
        best = np.minimum(best, 50.0)
        if np.max(np.abs(best - T)) < 1e-9:
            T = best
            break
        T = best
    return dict(g=g, T=T, iters=it+1)


# ---------------------------------------------------------------- method 5
def resample_path(x, y, n, closed, smooth=0.0):
    """Arc-length resampling with curvature, from points (x, y)."""
    tck, _ = splprep([x, y], s=smooth, per=closed, k=3)
    uu = np.linspace(0, 1, 20*n)
    px, py = splev(uu, tck)
    seg = np.hypot(np.diff(px), np.diff(py))
    sfine = np.r_[0, np.cumsum(seg)]
    s = np.linspace(0, sfine[-1], n + (0 if closed else 1), endpoint=not closed)
    ui = np.interp(s, sfine, uu)
    px, py = splev(ui, tck)
    dx, dy = splev(ui, tck, der=1)
    ddx, ddy = splev(ui, tck, der=2)
    kappa = (dx*ddy - dy*ddx)/np.power(dx**2 + dy**2, 1.5)
    return dict(s=s, x=np.asarray(px), y=np.asarray(py), kappa=kappa, length=sfine[-1])


def path_following(path, closed, constraints, b_end=None):
    """min  sum 2 ds / (sqrt b_i + sqrt b_{i+1})  over b_i = sdot(s_i)^2 >= 0,
    with a_i = (b_{i+1} - b_i)/(2 ds) the path acceleration.  `constraints(b, a, kappa)`
    returns a list of cvxpy constraints, convex in (b, a)."""
    import cvxpy as cp
    s, kappa = path["s"], path["kappa"]
    n = len(s)
    ds = (path["length"]/n) if closed else s[1] - s[0]
    b = cp.Variable(n, nonneg=True)
    if closed:
        bn = cp.hstack([b[1:], b[:1]])
    else:
        bn = b[1:]
        b_ = b[:-1]
    bb = b if closed else b_
    a = (bn - bb)/(2*ds)
    k = kappa if closed else kappa[:-1]
    cons = constraints(bb, a, k)
    if not closed and b_end is not None:
        cons += [b[0] == b_end[0], b[-1] == b_end[1]]
    obj = cp.sum(cp.multiply(2*ds, cp.inv_pos(cp.sqrt(bb) + cp.sqrt(bn))))
    prob = cp.Problem(cp.Minimize(obj), cons)
    with warnings.catch_warnings():
        # with b = 0 imposed at both ends Clarabel sometimes reports
        # "optimal_inaccurate"; max_speed_profile() confirms the answer to 1e-6
        warnings.simplefilter("ignore")
        prob.solve(solver=cp.CLARABEL)
    bv = np.maximum(b.value, 0)
    v = np.sqrt(bv)
    # time stamps along the path
    vb = v if not closed else np.r_[v, v[:1]]
    dt = 2*ds/(vb[:-1] + vb[1:])
    t = np.r_[0, np.cumsum(dt)]
    return dict(T=float(prob.value), v=v, t=t, a=np.asarray(a.value), status=prob.status, ds=ds)


def max_speed_profile(kappa, ds, vmax, wmax, amax):
    """Check for the unicycle: with limits that do not couple a and b, the
    time-optimal b(s) is the largest feasible one, found by one forward and
    one backward pass (the classic numerical-integration method)."""
    b = np.minimum(vmax**2, wmax**2/np.maximum(kappa**2, 1e-12))
    b[0] = b[-1] = 0.0
    for i in range(len(b)-1):
        b[i+1] = min(b[i+1], b[i] + 2*amax*ds)
    for i in range(len(b)-2, -1, -1):
        b[i] = min(b[i], b[i+1] + 2*amax*ds)
    v = np.sqrt(b)
    return v, float(np.sum(2*ds/(v[:-1] + v[1:])))


def unicycle_path(n=600, straight=4.0, ramp=0.6, arc=1.2):
    """A hairpin defined by its curvature: straight, curvature rising smoothly
    over `ramp` metres, constant over `arc` metres, falling back, straight.
    The constant level is chosen so the heading turns by exactly pi."""
    L = 2*straight + 2*ramp + arc
    s = np.linspace(0, L, n + 1)
    shape = np.zeros_like(s)
    r1 = (s >= straight) & (s < straight + ramp)
    shape[r1] = 0.5 - 0.5*np.cos(np.pi*(s[r1] - straight)/ramp)
    shape[(s >= straight + ramp) & (s <= straight + ramp + arc)] = 1.0
    r2 = (s > straight + ramp + arc) & (s <= straight + 2*ramp + arc)
    shape[r2] = 0.5 + 0.5*np.cos(np.pi*(s[r2] - straight - ramp - arc)/ramp)
    kappa = shape*np.pi/(ramp + arc)               # integral of kappa = pi
    ds = s[1] - s[0]
    th = np.r_[0, np.cumsum((kappa[1:] + kappa[:-1])/2*ds)]
    x = np.r_[0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1]))/2*ds)]
    y = np.r_[0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1]))/2*ds)]
    return dict(s=s, x=x, y=y, kappa=kappa, length=L)


VMAX, WMAX, AMAX = 1.0, 1.0, 0.5            # m/s, rad/s, m/s^2


def unicycle_example(n=600):
    import cvxpy as cp
    P = unicycle_path(n)
    def cons(b, a, k):
        return [b <= VMAX**2, cp.multiply(k**2, b) <= WMAX**2, cp.abs(a) <= AMAX]
    r = path_following(P, closed=False, constraints=cons, b_end=(0.0, 0.0))
    r["path"] = P
    # check: drive the unicycle with v(t), omega(t) = kappa v and compare to the path
    tt = np.arange(0, r["t"][-1], 1e-3)
    v_t = np.interp(tt, r["t"], r["v"])
    k_t = np.interp(tt, r["t"], P["kappa"])
    th0 = np.arctan2(P["y"][1]-P["y"][0], P["x"][1]-P["x"][0])
    x, y, th = P["x"][0], P["y"][0], th0
    X = [(x, y)]
    for vk, kk in zip(v_t, k_t):
        x += 1e-3*vk*np.cos(th); y += 1e-3*vk*np.sin(th); th += 1e-3*kk*vk
        X.append((x, y))
    X = np.array(X)
    r["sim_end_error"] = float(np.hypot(X[-1, 0]-P["x"][-1], X[-1, 1]-P["y"][-1]))
    r["sim"] = X
    r["omega"] = P["kappa"]*r["v"]
    r["v_check"], r["T_check"] = max_speed_profile(P["kappa"], P["s"][1]-P["s"][0], VMAX, WMAX, AMAX)
    return r


G = 9.81
F1 = dict(mu0=1.8*G, k=3.2*G/83.3**2, a0=1.3*G, vtop=95.0)
# grip: 1.8 g mechanical + aerodynamic downforce growing with v^2 (5 g at 300 km/h);
# traction 1.3 g at low speed, falling linearly in v^2 to zero at 95 m/s (342 km/h)


def zandvoort_example(n=1500, csv="zandvoort_raceline.csv"):
    """Racing line from the TUM racetrack database (TUMFTM/racetrack-database,
    LGPL-3.0), Zandvoort, 4.24 km."""
    import cvxpy as cp
    import os
    d = np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), csv), delimiter=",", comments="#")
    P = resample_path(d[:, 0], d[:, 1], n, closed=True, smooth=len(d)*0.5)
    # the GPS-based line has curvature ripple of a few metres; smooth kappa(s)
    # with a periodic Gaussian of 10 m standard deviation
    ds = P["length"]/n
    w = np.exp(-0.5*(np.arange(-60, 61)*ds/10.0)**2); w /= w.sum()
    P["kappa"] = np.convolve(np.r_[P["kappa"][-60:], P["kappa"], P["kappa"][:60]], w, "valid")
    p = F1
    cd = p["a0"]/p["vtop"]**2
    def cons(b, a, k):
        return [cp.norm(cp.vstack([cp.multiply(k, b), a]), axis=0) <= p["mu0"] + p["k"]*b,
                a <= p["a0"] - cd*b]
    r = path_following(P, closed=True, constraints=cons)
    r["path"] = P
    r["glat"] = P["kappa"]*r["v"]**2/G
    r["glong"] = r["a"]/G
    return r


# ---------------------------------------------------------------- quadcopter
# Linearized planar quadcopter (the slides on continuous-time optimal control
# on Canvas): x = [y, ydot, theta, thetadot], ydd = g theta, thetadd = u =
# tau_theta / I_theta, |u| <= L, hover at y = 0 to hover at y = ybar.
# A chain of four integrators: all eigenvalues real (zero), so at most three
# switches.
GQ = 9.81
AQ = np.array([[0, 1, 0, 0], [0, 0, GQ, 0], [0, 0, 0, 1], [0, 0, 0, 0.0]])
BQ = np.array([0, 0, 0, 1.0])


def _expm_affine(A, b, d):
    from scipy.linalg import expm
    n = len(b)
    M = np.zeros((n + 1, n + 1)); M[:n, :n] = A; M[:n, n] = b
    E = expm(M*d)
    return E[:n, :n], E[:n, n]


def quad_switching_times(L=50.0, ybar=1.0, signs=(1, -1, 1, -1)):
    """Method 2: four bang-bang arcs u = +L, -L, +L, -L; the four durations
    solve the four end conditions x(T) = [ybar, 0, 0, 0]."""
    from scipy.optimize import fsolve
    xt = np.array([ybar, 0, 0, 0.0])
    def end(d):
        x = np.zeros(4)
        for s, di in zip(signs, np.abs(d)):
            Ad, bd = _expm_affine(AQ, BQ*s*L, di); x = Ad @ x + bd
        return x - xt
    d = np.abs(fsolve(end, [0.15, 0.3, 0.3, 0.15], xtol=1e-14))
    return dict(durations=d, switches=np.cumsum(d)[:-1], T=float(d.sum()),
                residual=float(np.abs(end(d)).max()))


def quad_time_scaling(N=40, L=50.0, ybar=1.0):
    """Method 1 on the quadcopter: trapezoidal collocation in sigma = t/T."""
    n = 4; x0 = np.zeros(4); xt = np.array([ybar, 0, 0, 0.0])
    def unpack(z):
        return z[:n*(N+1)].reshape(N+1, n), z[n*(N+1):n*(N+1)+N+1], z[-1]
    def defects(z):
        X, U, T = unpack(z); h = T/N
        F = X @ AQ.T + np.outer(U, BQ)
        return np.concatenate([(X[1:] - X[:-1] - h/2*(F[1:] + F[:-1])).ravel(), X[0] - x0, X[-1] - xt])
    s = np.linspace(0, 1, N+1)
    z0 = np.concatenate([np.outer(s, xt).ravel(), np.zeros(N+1), [1.5]])
    jac = np.zeros_like(z0); jac[-1] = 1.0
    r = minimize(lambda z: z[-1], z0, jac=lambda z: jac, method="SLSQP",
                 constraints=[dict(type="eq", fun=defects)],
                 bounds=[(None, None)]*(n*(N+1)) + [(-L, L)]*(N+1) + [(0.05, 10)],
                 options=dict(maxiter=1000, ftol=1e-12))
    X, U, T = unpack(r.x)
    return dict(T=float(T), t=s*T, X=X, u=U, success=r.success)


def quad_lp_min_steps(tau=0.01, L=50.0, ybar=1.0, Nmax=1024):
    """Method 3 on the quadcopter: exact discretization with step tau, LP
    feasibility for fixed N, bisection on N."""
    Ad, Bd = _expm_affine(AQ, BQ, tau)
    x0 = np.zeros(4); xt = np.array([ybar, 0, 0, 0.0])
    def feasible(N):
        Gm = np.column_stack([np.linalg.matrix_power(Ad, N-1-k) @ Bd for k in range(N)])
        r = linprog(np.zeros(N), A_eq=Gm, b_eq=xt - np.linalg.matrix_power(Ad, N) @ x0,
                    bounds=[(-L, L)]*N, method="highs")
        return r.status == 0, r.x
    lo, hi, nlp = 0, Nmax, 0
    while hi - lo > 1:
        mid = (lo + hi)//2; nlp += 1
        if feasible(mid)[0]:
            hi = mid
        else:
            lo = mid
    u = feasible(hi)[1]
    X = [x0]
    for uk in u:
        X.append(Ad @ X[-1] + Bd*uk)
    return dict(N=hi, T=hi*tau, u=u, X=np.array(X), n_lp=nlp, tau=tau)


if __name__ == "__main__":
    for N in (10, 20, 40):
        r = time_scaling(N); print("time scaling N=%d: T=%.4f (%s)" % (N, r["T"], r["success"]))
    print("switching times:", switching_times())
    r = lp_min_steps(0.1); print("LP: N*=%d T=%.2f log=%s" % (r["N"], r["T"], r["log"]))
    print("LP N=19 feasible?", lp_feasible(19, 0.1)[0], " N=20?", lp_feasible(20, 0.1)[0])
    u = unicycle_example(); print("unicycle: T=%.4f s (check %.4f), L=%.2f m, sim end err %.3f m, status %s"
                                  % (u["T"], u["T_check"], u["path"]["length"], u["sim_end_error"], u["status"]))
    z = zandvoort_example(); print("zandvoort: lap %.2f s, L=%.0f m, vmax %.0f km/h, vmin %.0f km/h, status %s"
                                   % (z["T"], z["path"]["length"], 3.6*z["v"].max(), 3.6*z["v"].min(), z["status"]))
