"""Figure for the Unit 9 single-shooting "Setup" slide: given an input
sequence u, a forward simulation from x0 "shoots" a trajectory; with a
terminal constraint, u must be searched until the shot lands on the target.
Pendulum swing-up (shooting.py), T = 6 s, inputs alpha*u* for several alpha.
Writes ../../lectures/figures/lecture9/shooting_concept.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shooting import single_shooting_solve, simulate

x0, xt = np.zeros(2), np.array([np.pi, 0.0])
T, h = 6.0, 60
tau = T/h
u_star, _, _ = single_shooting_solve(x0, xt, h, tau)
t = np.arange(h + 1)*tau
alphas = [0.0, 0.7, 0.9, 1.0, 1.08]
cmap = plt.get_cmap("viridis")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
for i, a in enumerate(alphas):
    c = "tab:red" if a == 1.0 else cmap(0.15 + 0.7*i/(len(alphas) - 1))
    lw = 2.4 if a == 1.0 else 1.4
    u = a*u_star
    xs = simulate(x0, u, tau)
    lab = "$u^{(%d)}$" % i if a != 1.0 else "$u^{(%d)}$: hits the target" % i
    ax[0].step(t[:-1], u, where="post", color=c, lw=lw, label=lab)
    ax[1].plot(t, xs[:, 0], color=c, lw=lw)
    ax[1].plot(t[-1], xs[-1, 0], "o", color=c, ms=6)
ax[1].plot(T, np.pi, "*", color="k", ms=16, zorder=5)
ax[1].annotate("target $x_h=[\\pi,0]$", xy=(T, np.pi), xytext=(3.6, 3.75), fontsize=10,
               arrowprops=dict(arrowstyle="->", lw=0.8))
ax[1].plot(0, 0, "ks", ms=7); ax[1].annotate("$x_0$", xy=(0, 0), xytext=(0.2, 0.45), fontsize=11)
ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("torque $u$"); ax[0].set_title("guessed inputs", fontsize=11)
ax[0].legend(fontsize=9, loc="upper right")
ax[1].set_xlabel("time [s]"); ax[1].set_ylabel(r"angle $\theta$ [rad]")
ax[1].set_title("simulated trajectories (\"shots\") from $x_0$", fontsize=11)
ax[1].set_ylim(-1.0, 4.3)
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("../../lectures/figures/lecture9/shooting_concept.png", dpi=150)
