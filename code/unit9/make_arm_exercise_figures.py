"""Figures for the Unit 9 slides on the robot-arm exercise (the code is that
of A_9_TimeOptimalPathSpeed.ipynb, collected in time_optimal_arm.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from time_optimal_arm import *
tau, deltav, Mv = 0.1, 0.02, 50; deltas = deltav*tau
omegai = np.array([0.0, 2.0, 0.0]); si = np.cumsum([0.3, np.pi/4, 0.2]); si[-1] = np.round(si[-1]/deltas)*deltas
xi0 = (0.8, -0.4, np.pi/2)
# ---- figure 1: assignment 1.1
c, info = timeoptimalpathspeed(omegai, si, tau, deltav, L2=1.0, Na=10, Mv=Mv, return_all=True)
t, s, v, a = evaluate(c, tau)
ss = np.linspace(0, si[-1], 600); ww = np.abs(path_points(omegai, si, xi0, ss)[:, 3])
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5), gridspec_kw=dict(width_ratios=[0.7, 1.2, 1]))
P = path_points(omegai, si, xi0, ss)
ax[0].plot(P[:, 0], P[:, 1], color="tab:red", lw=3); ax[0].plot(*xi0[:2], "ko")
ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3); ax[0].set_title("path: line, arc ($\\omega=2$), line", fontsize=11)
ax[0].set_xlabel("$x$ [m]"); ax[0].set_ylabel("$y$ [m]")
ax[1].plot(ss, np.minimum(info["L3"], np.sqrt(1.0/np.maximum(ww, 1e-9))), color="0.6", lw=1.3, label="$\\min(L_3,\\sqrt{L_2/\\omega})$")
ax[1].plot(s, v, color="tab:blue", lw=1.5, label="$\\dot s$ between samples")
ax[1].plot(info["S"], info["V"], "o", color="k", ms=4, label="grid points $(s_k, v_k)$ chosen by DP")
ax[1].set_xlabel("$s$ [m]"); ax[1].set_ylabel("$\\dot s$ [m/s]"); ax[1].legend(fontsize=8.5, loc="lower center"); ax[1].grid(alpha=0.3)
ax[1].set_title("Assignment 1.1: $T=%d\\,\\tau=%.1f$ s" % (info["h"], info["T"]), fontsize=11)
ax[2].plot(t, a, color="tab:blue", lw=1.5)
for k in range(info["h"] + 1): ax[2].axvline(k*tau, color="0.85", lw=0.6, zorder=0)
ax[2].axhline(info["L1"], color="k", ls="--", lw=0.8); ax[2].axhline(-info["L1"], color="k", ls="--", lw=0.8)
ax[2].set_xlabel("time [s]"); ax[2].set_ylabel("$a(t)=\\ddot s$ [m/s$^2$]"); ax[2].grid(alpha=0.3)
ax[2].set_title("piecewise-affine acceleration, $\\tau=0.1$ s", fontsize=11)
fig.tight_layout(); fig.savefig("../../lectures/figures/lecture9/to_arm_exercise_path.png", dpi=150); plt.close(fig)
print("1.1:", info["h"], info["T"])
# ---- figure 2: assignment 1.2
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5), gridspec_kw=dict(width_ratios=[0.7, 1.15, 1.15]))
sg = np.linspace(0, si[-1], 7); Q, _, _ = joint_path(omegai, si, xi0, sg)
ax[0].plot(P[:, 0], P[:, 1], color="tab:red", lw=3)
for (q1, q2), al in zip(Q, np.linspace(0.3, 1, len(Q))):
    e = (ARM["L1"]*np.cos(q1), ARM["L1"]*np.sin(q1))
    ax[0].plot([0, e[0], e[0] + ARM["L2"]*np.cos(q1 + q2)], [0, e[1], e[1] + ARM["L2"]*np.sin(q1 + q2)], "o-", color="0.3", alpha=al, ms=4)
ax[0].plot(0, 0, "ks"); ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3); ax[0].set_title("two-link arm along the path", fontsize=11)
out = {}
for tb, col in ((1.0, "tab:blue"), (0.5, "tab:orange"), (0.2, "tab:green")):
    c2, inf2 = timeoptimalarmspeed(omegai, si, tau, deltav, tb, Mv, xi0, return_all=True)
    t, s, v, a = evaluate(c2, tau)
    Qs, Qp, Qpp = joint_path(omegai, si, xi0, np.clip(s, 0, si[-1]))
    T1, T2 = torques(Qs[:, 1], Qp[:, 0]*v, Qp[:, 1]*v, Qp[:, 0]*a + Qpp[:, 0]*v**2, Qp[:, 1]*a + Qpp[:, 1]*v**2)
    ax[1].plot(s, v, color=col, lw=1.6, label="$\\bar\\tau=%.1f$ N m: $T=%.1f$ s" % (tb, inf2["T"]))
    ax[2].plot(t, np.maximum(np.abs(T1), np.abs(T2))/tb, color=col, lw=1.2)
    out[tb] = inf2["T"]
ax[1].set_xlabel("$s$ [m]"); ax[1].set_ylabel("$\\dot s$ [m/s]"); ax[1].legend(fontsize=8.5, loc="lower center"); ax[1].grid(alpha=0.3)
ax[1].set_title("Assignment 1.2: torque bound $\\bar\\tau$", fontsize=11)
ax[2].axhline(1, color="k", ls="--", lw=0.8); ax[2].set_xlabel("time [s]"); ax[2].set_ylabel("$\\max_i|\\tau_i|/\\bar\\tau$")
ax[2].set_title("torques (bound tested at $t=k\\tau$)", fontsize=11); ax[2].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("../../lectures/figures/lecture9/to_arm_exercise_torque.png", dpi=150); plt.close(fig)
print("1.2:", out)
