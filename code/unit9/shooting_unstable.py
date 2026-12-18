"""Where single shooting struggles: the pendulum must swing up AND STAY UP.

Same pendulum and integrator as shooting.py, but the cost now also penalizes
the distance to the upright position at every stage,

    sum_k  tau*( u_k^2 + ||x_{k+1} - x_up||^2 )  +  rho*||x_h - x_up||^2,

so the optimal trajectory swings up early and then balances at the unstable
equilibrium for the rest of the horizon.  Near the top the linearized
dynamics are  phi'' = phi  (phi = theta - pi), so a perturbation grows like
e^t: the sensitivity of late states to early controls, and with it the
condition number of the single-shooting Jacobian, grows exponentially with
the horizon.  Multiple shooting restarts the simulation at every segment
and is not affected.

Both solvers are penalized least squares solved by the same
Levenberg-Marquardt loop (as in shooting.py), here with the objective
recorded at every iteration.  Numpy only.
"""
import numpy as np
from shooting import rk4_step, step_jacobians

X_UP = np.array([np.pi, 0.0])


def trajectory_sensitivities(z, u, tau):
    """States x_0..x_m from z under u, with dx_k/du (m+1, 2, m) and dx_k/dz (m+1, 2, 2)."""
    m = len(u)
    xs = np.zeros((m + 1, 2)); xs[0] = z
    Su = np.zeros((m + 1, 2, m)); Sz = np.zeros((m + 1, 2, 2)); Sz[0] = np.eye(2)
    for k in range(m):
        A, B = step_jacobians(xs[k], u[k], tau)
        Su[k + 1] = A @ Su[k]; Su[k + 1][:, k] += B
        Sz[k + 1] = A @ Sz[k]
        xs[k + 1] = rk4_step(xs[k], u[k], tau)
    return xs, Su, Sz


def levenberg_marquardt(residual_fn, v0, iters=100, lam0=1e-2):
    """Same damped Gauss-Newton loop as shooting.py, returning the history of
    the objective ||R||^2 after every iteration."""
    v = np.array(v0, float)
    R, J = residual_fn(v); cost = R @ R; lam = lam0; hist = [cost]
    for _ in range(iters):
        JTJ, JTR = J.T @ J, J.T @ R
        for _ in range(30):
            v_new = v - np.linalg.solve(JTJ + lam*np.eye(len(v)), JTR)
            R_new, J_new = residual_fn(v_new); c_new = R_new @ R_new
            if c_new < cost:
                v, R, J, cost = v_new, R_new, J_new, c_new
                lam = max(lam*0.5, 1e-8)
                break
            lam *= 2.0
        hist.append(cost)
    return v, np.array(hist)


def single_shooting_hold(x0, h, tau, rho=300.0, iters=100):
    def residual(u):
        xs, Su, _ = trajectory_sensitivities(x0, u, tau)
        R = np.concatenate([np.sqrt(tau)*u, (np.sqrt(tau)*(xs[1:] - X_UP)).ravel(),
                            np.sqrt(rho)*(xs[-1] - X_UP)])
        J = np.vstack([np.sqrt(tau)*np.eye(h), np.sqrt(tau)*Su[1:].reshape(-1, h),
                       np.sqrt(rho)*Su[-1]])
        return R, J
    u, hist = levenberg_marquardt(residual, np.zeros(h), iters=iters)
    xs, Su, _ = trajectory_sensitivities(x0, u, tau)
    sv = np.linalg.svd(Su[-1], compute_uv=False)
    return dict(u=u, xs=xs, hist=hist, cond=sv[0]/sv[-1], max_sens=np.abs(Su[-1]).max(),
                cost=tau*np.sum(u**2) + tau*np.sum((xs[1:] - X_UP)**2))


def multiple_shooting_hold(x0, h, S, tau, rho=300.0, iters=100):
    """Segments of m = h/S steps; the segment start states z_1..z_{S-1} are
    initialized on a straight line to the upright position, reached after a
    third of the horizon, and held there."""
    m = h // S; nu, nz = h, 2*(S - 1); n = nu + nz

    def unpack(v):
        return v[:nu], [np.asarray(x0, float)] + list(v[nu:].reshape(S - 1, 2))

    def residual(v):
        u, zs = unpack(v)
        R = [np.sqrt(tau)*u]; J = [np.hstack([np.sqrt(tau)*np.eye(nu), np.zeros((nu, nz))])]
        for i in range(S):
            xs, Su, Sz = trajectory_sensitivities(zs[i], u[i*m:(i + 1)*m], tau)
            Jr = np.zeros((2*m, n))
            Jr[:, i*m:(i + 1)*m] = np.sqrt(tau)*Su[1:].reshape(-1, m)
            if i > 0:
                Jr[:, nu + 2*(i - 1):nu + 2*i] = np.sqrt(tau)*Sz[1:].reshape(-1, 2)
            R.append((np.sqrt(tau)*(xs[1:] - X_UP)).ravel()); J.append(Jr)
            target = zs[i + 1] if i < S - 1 else X_UP          # defect, or terminal condition
            Jd = np.zeros((2, n)); Jd[:, i*m:(i + 1)*m] = np.sqrt(rho)*Su[-1]
            if i > 0:
                Jd[:, nu + 2*(i - 1):nu + 2*i] = np.sqrt(rho)*Sz[-1]
            if i < S - 1:
                Jd[:, nu + 2*i:nu + 2*i + 2] -= np.sqrt(rho)*np.eye(2)
            R.append(np.sqrt(rho)*(xs[-1] - target)); J.append(Jd)
        return np.concatenate(R), np.vstack(J)

    v0 = np.zeros(n)
    for i in range(S - 1):
        v0[nu + 2*i:nu + 2*i + 2] = X_UP*min(1.0, 3*(i + 1)/S)
    v, hist = levenberg_marquardt(residual, v0, iters=iters)
    u, zs = unpack(v)
    xs, defects, conds = [zs[0]], [], []
    for i in range(S):
        xseg, Su, _ = trajectory_sensitivities(zs[i], u[i*m:(i + 1)*m], tau)
        xs += list(xseg[1:])
        if i < S - 1:
            defects.append(np.linalg.norm(xseg[-1] - zs[i + 1]))
        sv = np.linalg.svd(Su[-1], compute_uv=False); conds.append(sv[0]/sv[-1])
    xs = np.array(xs)
    return dict(u=u, xs=xs, zs=np.array(zs), hist=hist, max_defect=max(defects),
                cond=max(conds), cost=tau*np.sum(u**2) + tau*np.sum((xs[1:] - X_UP)**2))


if __name__ == "__main__":
    for T in (6, 10, 14):
        h = int(10*T)
        a = single_shooting_hold(np.zeros(2), h, 0.1)
        b = multiple_shooting_hold(np.zeros(2), h, int(T), 0.1)
        print(f"T={T:2d}: single cost {a['cost']:.3f} cond {a['cond']:.3g} | "
              f"multiple cost {b['cost']:.3f} cond {b['cond']:.3g} max defect {b['max_defect']:.1e}")
