"""Figure for the Unit 9 "Solvers" slide: a Newton-type method replaces a
nonconvex function by a local quadratic model, steps to the model's minimum,
and repeats -- and converges to the local minimum near where it started.
Left: 1D.  Right: 2D (with damping, Levenberg-Marquardt-style, should the
Hessian not be positive definite).  Writes
../../lectures/figures/lecture9/solver_quadratic_models.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ 1D
f   = lambda x: 0.25*x**4 - x**2 + 0.35*x + 1.6
df  = lambda x: x**3 - 2*x + 0.35
d2f = lambda x: 3*x**2 - 2

def newton_1d(x0, n):
    xs = [x0]
    for _ in range(n):
        x = xs[-1]; xs.append(x - df(x)/d2f(x))
    return np.array(xs)

xs1 = newton_1d(2.2, 4)
cols = ["tab:red", "tab:orange", "tab:green"]

# ------------------------------------------------------------------ 2D
def F(x, y):  return (x**2 - 1)**2 + 0.6*(y - 0.4*x)**2 + 0.25*x
def grad(p):
    x, y = p
    return np.array([4*x*(x**2 - 1) - 0.48*(y - 0.4*x) + 0.25, 1.2*(y - 0.4*x)])
def hess(p):
    x, y = p
    return np.array([[12*x**2 - 4 + 0.192, -0.48], [-0.48, 1.2]])

def damped_newton(p0, n, lam_min=0.0):
    ps, models = [np.array(p0, float)], []
    for _ in range(n):
        p = ps[-1]; g = grad(p); H = hess(p)
        lam = max(lam_min, 1e-3 - np.linalg.eigvalsh(H).min()) if np.linalg.eigvalsh(H).min() <= 0 else 0.0
        Hd = H + lam*np.eye(2)            # damped: makes the model have a minimum
        step = -np.linalg.solve(Hd, g)
        models.append((p.copy(), g, Hd))
        ps.append(p + step)
    return np.array(ps), models

ps, models = damped_newton([1.75, -1.2], 5)

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
X = np.linspace(-2.3, 2.6, 400)
ax[0].plot(X, f(X), "k", lw=2.2, label="cost $c(y)$ (nonconvex)")
for k, c in zip(range(2), cols):
    xk = xs1[k]
    m = f(xk) + df(xk)*(X - xk) + 0.5*d2f(xk)*(X - xk)**2
    ax[0].plot(X, m, color=c, lw=1.6, ls="--", label="quadratic model at $y_%d$" % k)
    ax[0].plot(xk, f(xk), "o", color=c, ms=8)
    xn = xs1[k+1]; mn = f(xk) + df(xk)*(xn - xk) + 0.5*d2f(xk)*(xn - xk)**2
    ax[0].plot(xn, mn, "v", color=c, ms=8)
    ax[0].plot([xn, xn], [mn, f(xn)], ":", color=c, lw=1.2)
ax[0].text(xs1[0] + 0.08, f(xs1[0]) - 0.05, "$y_0$", color=cols[0], fontsize=12)
ax[0].text(xs1[1] + 0.08, f(xs1[1]) - 0.3, "$y_1$", color=cols[1], fontsize=12)
xl = xs1[-1]; xg = -1.4947
ax[0].annotate("local minimum\n(where Newton converges)", xy=(xl, f(xl)), xytext=(0.15, -0.45),
               fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
ax[0].annotate("global minimum", xy=(xg, f(xg)), xytext=(-2.15, -0.45), fontsize=9,
               arrowprops=dict(arrowstyle="->", lw=0.8))
ax[0].set_ylim(-0.6, 4.2); ax[0].set_xlim(-2.3, 2.6)
ax[0].set_xlabel("$y$"); ax[0].set_ylabel("cost")
ax[0].set_title("next iterate = minimum of the model ($\\blacktriangledown$)", fontsize=11)
ax[0].legend(fontsize=9, loc="upper center"); ax[0].grid(alpha=0.3)

gx, gy = np.meshgrid(np.linspace(-2, 2.2, 300), np.linspace(-1.8, 1.8, 300))
ax[1].contour(gx, gy, F(gx, gy), levels=[-0.2, 0.05, 0.4, 0.9, 1.6, 2.5, 3.6, 5, 7, 9.5], colors="0.6", linewidths=0.8)
for k, c in zip(range(2), cols):
    p, g, H = models[k]
    d = np.stack([gx - p[0], gy - p[1]])
    M = F(*p) + g[0]*d[0] + g[1]*d[1] + 0.5*(H[0, 0]*d[0]**2 + 2*H[0, 1]*d[0]*d[1] + H[1, 1]*d[1]**2)
    pn = ps[k+1]
    mmin = F(*p) + g @ (pn - p) + 0.5*(pn - p) @ H @ (pn - p)
    ax[1].contour(gx, gy, M, levels=mmin + np.array([0.3, 1.2]), colors=c, linestyles="--", linewidths=1.2)
    ax[1].plot([], [], "--", color=c, label="quadratic model at $y_%d$" % k)
ax[1].plot(ps[:, 0], ps[:, 1], "o-", color="k", ms=5, lw=1.2, label="iterates $y_0, y_1, \\dots$")
ax[1].text(ps[0, 0] + 0.07, ps[0, 1] - 0.05, "$y_0$", fontsize=12)
ax[1].text(ps[1, 0] + 0.12, ps[1, 1] + 0.05, "$y_1$", fontsize=12)
ax[1].plot(-1.03, -0.412, "k*", ms=10); ax[1].text(-1.0, -0.68, "global min.", fontsize=9)
ax[1].set_xlabel("$y_1$"); ax[1].set_ylabel("$y_2$"); ax[1].set_aspect("equal")
ax[1].set_title("2D: contours of $c$ and of the local models", fontsize=11)
ax[1].legend(fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig("../../lectures/figures/lecture9/solver_quadratic_models.png", dpi=150)
print("1D iterates", xs1.round(4), " 2D iterates", ps.round(3).tolist())
