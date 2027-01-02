"""Figure for the "Example: pendulum swing-up" slide of Unit 9: single
shooting only (shooting.py, single_shooting_solve), T = 6 s, h = 60."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shooting import single_shooting_solve

x0, xtarget = np.array([0.0, 0.0]), np.array([np.pi, 0.0])
T, h = 6.0, 60
tau = T/h
u, xs, cost = single_shooting_solve(x0, xtarget, h, tau)
t = np.arange(h + 1)*tau
print("theta_h = %.4f, thetadot_h = %.4f, effort = %.4f" % (xs[-1, 0], xs[-1, 1], cost))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(t, xs[:, 0], color="tab:blue", lw=2)
ax[0].axhline(np.pi, color="k", ls="--", lw=1); ax[0].text(0.1, np.pi - 0.35, r"$\pi$ (upright)")
ax[0].set_ylabel(r"angle $\theta$ [rad]"); ax[0].set_title("angle", fontsize=11)
ax[1].plot(t, xs[:, 1], color="tab:blue", lw=2)
ax[1].axhline(0, color="k", ls="--", lw=1)
ax[1].set_ylabel(r"angular velocity $\dot\theta$ [rad/s]"); ax[1].set_title("angular velocity", fontsize=11)
ax[2].step(t[:-1], u, where="post", color="tab:blue", lw=2)
ax[2].set_ylabel("torque $u$"); ax[2].set_title("input (effort cost %.2f)" % cost, fontsize=11)
for a in ax:
    a.set_xlabel("time [s]"); a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("../../lectures/figures/lecture9/single_shooting_swingup.png", dpi=150)
