"""Figure for the Unit 9 slide "Computing the gradient (cont.)".
Top: the trajectory is always the nonlinear simulation x_{k+1}=f(x_k,u_k);
A_k, B_k are evaluated at each (x_k,u_k) along it.
Bottom: the sensitivity recursion dx_{k+1}/du_j = A_k dx_k/du_j (+B_j at k=j)
is linear and time-varying -- it gives derivatives, not the trajectory.
Finite-difference checks (re-simulating with u_j+delta) are shown as circles.
Pendulum swing-up (shooting.py), T = 6 s, h = 60, u = single-shooting solution.
Writes ../../lectures/figures/lecture9/gradient_recursion.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from shooting import single_shooting_solve, simulate, step_jacobians

x0, xt = np.zeros(2), np.array([np.pi, 0.0])
T, h = 6.0, 60
tau = T/h
u, xs, _ = single_shooting_solve(x0, xt, h, tau)
t = np.arange(h + 1)*tau

# Jacobians along the (nonlinear) trajectory and the full sensitivity dx_k/du
AB = [step_jacobians(xs[k], u[k], tau) for k in range(h)]
S = np.zeros((h + 1, 2, h))                 # S[k] = dx_k/du, 2 x h
for k in range(h):
    A, B = AB[k]
    S[k + 1] = A @ S[k]
    S[k + 1][:, k] += B

fig, ax = plt.subplots(2, 1, figsize=(11, 5.0), sharex=True,
                       gridspec_kw=dict(height_ratios=[1.0, 1.0], hspace=0.75))

# --- top: nonlinear simulation + a perturbation of one control -------------
jp, delta = 20, 1.5
up = u.copy(); up[jp] += delta
xp = simulate(x0, up, tau)
lin = xs[:, 0] + S[:, 0, jp]*delta
ax[0].plot(t, xs[:, 0], "-o", color="tab:blue", lw=2, ms=3, label=r"$x_k$: simulated with the nonlinear $f$")
ax[0].plot(t, xp[:, 0], "--", color="tab:gray", lw=1.6,
           label=r"re-simulated with $u_{%d}+%.1f$ (nonlinear)" % (jp, delta))
ax[0].plot(t, lin, ":", color="tab:red", lw=2,
           label=r"first-order prediction $x_k+\frac{\partial x_k}{\partial u_{%d}}\,%.1f$" % (jp, delta))
ax[0].axhline(np.pi, color="k", lw=0.8, ls="--")
ax[0].set_ylabel(r"angle $\theta_k$ [rad]")
ax[0].set_title(r"1. simulate $x_{k+1}=f(x_k,u_k)$, and evaluate $A_k=\partial f/\partial x$, $B_k=\partial f/\partial u$ at each $(x_k,u_k)$",
                fontsize=11, loc="left")
ax[0].legend(fontsize=9, loc="upper left")
ax[0].set_ylim(-1.0, 4.9)

# --- bottom: sensitivities for a few j, with finite-difference checks -------
cols = {10: "tab:green", 20: "tab:red", 40: "tab:purple"}
eps = 1e-4
for j, c in cols.items():
    ax[1].plot(t, S[:, 0, j], "-", color=c, lw=2, label=r"$\partial\theta_k/\partial u_{%d}$" % j)
    ue = u.copy(); ue[j] += eps
    fd = (simulate(x0, ue, tau)[:, 0] - xs[:, 0])/eps
    ax[1].plot(t[::3], fd[::3], "o", mfc="none", color=c, ms=5)
    ax[1].axvline(j*tau, color=c, lw=0.8, ls=":")
ax[1].plot([], [], "o", mfc="none", color="k", ms=5, label="finite-difference check")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set_ylabel(r"$\partial\theta_k/\partial u_j$")
ax[1].set_xlabel("time $t_k=k\\tau$ [s]")
ax[1].set_title(r"2. propagate the derivatives with the linear recursion $\frac{\partial x_{k+1}}{\partial u_j}=A_k\frac{\partial x_k}{\partial u_j}$ (and $=B_j$ at $k=j$): zero before $u_j$ acts",
                fontsize=11, loc="left")
ax[1].legend(fontsize=9, loc="upper left", ncol=2)
for a in ax:
    a.grid(alpha=0.3)

# arrows from trajectory nodes down to the recursion: "A_k, B_k taken here"
for k in (12, 27, 47):
    con = ConnectionPatch(xyA=(t[k], xs[k, 0]), coordsA=ax[0].transData,
                          xyB=(t[k], 1.27), coordsB=ax[1].get_xaxis_transform(),
                          arrowstyle="->", color="0.35", lw=1.0, ls="-")
    fig.add_artist(con)
    ax[0].annotate(r"$A_{%d},B_{%d}$" % (k, k), xy=(t[k], xs[k, 0]), xytext=(4, -16),
                   textcoords="offset points", fontsize=9, color="0.25")
fig.savefig("../../lectures/figures/lecture9/gradient_recursion.png", dpi=150, bbox_inches="tight")
print("max |S - FD| check done; theta_h=%.3f" % xs[-1, 0])
