"""Figure for the Unit 9 "Multiple shooting" slide: the pendulum swing-up cut
into S = 6 segments, each simulated from its own start state z_i.  At the
initial guess (z_i on a straight line from x0 to the target, u = 0) the
segments do not join up; the solver closes the gaps (defects) as it
converges.  Uses shooting.multiple_shooting_solve with an increasing
iteration budget.  Writes ../../lectures/figures/lecture9/multiple_shooting_concept.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shooting import multiple_shooting_solve, rk4_step

x0, xt = np.zeros(2), np.array([np.pi, 0.0])
T, h, S = 6.0, 60, 6
tau, m = T/h, h//S
panels = [(0, "initial guess"), (1, "after 1 iteration"), (80, "converged")]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a, (it, title) in zip(ax, panels):
    u, xs, zs, cost = multiple_shooting_solve(x0, xt, h, S, tau, iters=it)
    gaps = []
    for i in range(S):
        x = np.array(zs[i], float); seg = [x]
        for k in range(m):
            x = rk4_step(x, u[i*m + k], tau); seg.append(x)
        seg = np.array(seg); tt = (i*m + np.arange(m + 1))*tau
        a.plot(tt, seg[:, 0], color="tab:blue", lw=2)
        a.plot(tt[0], seg[0, 0], "o", color="k", ms=6, zorder=4)
        a.plot(tt[-1], seg[-1, 0], "o", mfc="white", mec="tab:blue", ms=6, zorder=4)
        target = zs[i + 1][0] if i < S - 1 else xt[0]
        gaps.append(abs(seg[-1, 0] - target))
        if abs(seg[-1, 0] - target) > 0.01:
            a.plot([tt[-1], tt[-1]], [seg[-1, 0], target], color="tab:red", lw=2)
    a.plot(T, np.pi, "*", color="k", ms=13, zorder=5)
    a.set_title("%s: largest gap %.3f rad" % (title, max(gaps)), fontsize=11)
    a.set_xlabel("time [s]"); a.grid(alpha=0.3)
    for i in range(1, S):
        a.axvline(i*m*tau, color="0.75", lw=0.8, ls=":")
ax[0].set_ylabel(r"angle $\theta$ [rad]")
ax[0].plot([], [], "o", color="k", label="segment start $z_i$ (decision variable)")
ax[0].plot([], [], "o", mfc="white", mec="tab:blue", label=r"segment end $F_m(z_i,u^{(i)})$")
ax[0].plot([], [], color="tab:red", lw=2, label="gap (defect)")
ax[0].legend(fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig("../../lectures/figures/lecture9/multiple_shooting_concept.png", dpi=150)
