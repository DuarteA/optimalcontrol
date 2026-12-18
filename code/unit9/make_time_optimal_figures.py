"""Figures and numbers for the Unit 9 section "Time-optimal control"."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import time_optimal as TO

OUT = {}
C1, C2, C3 = "tab:blue", "tab:green", "tab:red"

# ---------------------------------------------------------------- method 1, 2
OUT["time_scaling"] = {N: TO.time_scaling(N)["T"] for N in (10, 20, 40, 80)}
OUT["switching"] = TO.switching_times()

# ---------------------------------------------------------------- sigma vs T figure
r = TO.time_scaling(10, history=True)
its = r["iterates"]; N = 10; sig = np.linspace(0, 1, N + 1)
Tj = np.array([float(it["T"]) for it in its]); J = len(Tj)
show = [0, 1, 3, J - 1]
cmap = plt.get_cmap("viridis"); colj = lambda j: cmap(0.85*j/(J - 1))
fig = plt.figure(figsize=(14, 3.8))
gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 1.2, 1], height_ratios=[0.22, 1], hspace=0.08)
a0 = fig.add_subplot(gs[:, 0]); s_ax = fig.add_subplot(gs[0, 1]); t_ax = fig.add_subplot(gs[1, 1]); a2 = fig.add_subplot(gs[:, 2])
# left: T_j
a0.plot(range(J), Tj, "-", color="0.5", lw=1.2)
for j in range(J): a0.plot(j, Tj[j], "o", color=colj(j), ms=8 if j in show else 5)
a0.axhline(2, color="k", ls="--", lw=1); a0.text(0.3, 2.025, "$T^\\star=2$", fontsize=9)
a0.set_xlabel("SQP iteration $j$"); a0.set_ylabel("$T_j$"); a0.set_title("$T$ changes from iteration to iteration", fontsize=11); a0.grid(alpha=0.3)
# middle top: the fixed sigma grid
s_ax.plot(sig, np.zeros_like(sig), "o-", color="k", ms=6, lw=1)
s_ax.set_xlim(-0.05, Tj.max() + 0.1); s_ax.set_ylim(-0.5, 0.5); s_ax.set_yticks([])
s_ax.set_xticks([0, 0.5, 1]); s_ax.xaxis.tick_top(); s_ax.set_xlabel("$\\sigma$ (fixed grid, step $1/N$)"); s_ax.xaxis.set_label_position("top")
for sp in ("left", "right", "bottom"): s_ax.spines[sp].set_visible(False)
# middle bottom: the same nodes in time, one row per iteration
for j in range(J):
    pos = sig*Tj[j]
    t_ax.plot(pos, np.full_like(pos, j), "o-", color=colj(j), ms=4.5 if j in show else 3, lw=1 if j in show else 0.6)
t_ax.invert_yaxis(); t_ax.set_xlim(-0.05, Tj.max() + 0.1)
t_ax.set_xlabel("time $t_k=\\sigma_k T_j$ [s] (step $T_j/N$)"); t_ax.set_ylabel("SQP iteration $j$")
t_ax.axvline(2, color="k", ls="--", lw=0.8); t_ax.grid(alpha=0.3)
# right: states at the nodes
tt = np.linspace(0, 2, 300)
a2.plot(tt, np.where(tt < 1, 1 - tt**2/2, (tt - 2)**2/2), "k--", lw=1, label="exact optimum")
for j in show:
    a2.plot(sig*Tj[j], its[j]["y"], "o-", color=colj(j), ms=4, lw=1.2, label="iter. %d" % j)
a2.set_xlabel("time $t$ [s]"); a2.set_ylabel("position $y_k$"); a2.set_title("states at the nodes", fontsize=11)
a2.legend(fontsize=8.5); a2.grid(alpha=0.3)
fig.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.88, wspace=0.28)
fig.savefig("to_sigma_T.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 1 figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
tt = np.linspace(0, 2, 400)
ax[0].plot(tt, np.where(tt < 1, -1, 1), "k", lw=1.5, label="exact (bang-bang), $T^\\star=2$")
ax[1].plot(np.where(tt < 1, 1 - tt**2/2, (tt-2)**2/2), np.where(tt < 1, -tt, tt-2), "k", lw=1.5, label="exact")
for N, c in ((10, "tab:blue"), (40, "tab:green")):
    r = TO.time_scaling(N)
    ax[0].plot(r["t"], r["u"], "o-", color=c, ms=3.5, lw=1.2, label="$N=%d$: $T_N=%.4f$" % (N, r["T"]))
    ax[1].plot(r["y"], r["v"], "o-", color=c, ms=3.5, lw=1.2, label="$N=%d$" % N)
ax[0].set_xlabel("time $t=\\sigma T_N$ [s]"); ax[0].set_ylabel("$u$"); ax[0].set_title("input at the nodes", fontsize=11)
ax[0].legend(fontsize=9, loc="upper left")
ax[1].set_xlabel("position $y$"); ax[1].set_ylabel("velocity $v$"); ax[1].set_title("phase plane", fontsize=11)
ax[1].legend(fontsize=9, loc="lower right")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("to_time_scaling.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 2 figure
# switching-time search for the double integrator, from (1,0):
# u=-1 on [0,t1), then u=+1 for a duration t1 (which brings v back to 0); end position 1 - t1^2
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
t1 = np.linspace(0, 1.6, 400)
ax[0].plot(t1, 1 - t1**2, color="tab:blue", lw=2)
ax[0].axhline(0, color="k", lw=0.8); ax[0].plot(1, 0, "o", color="tab:red", ms=8)
ax[0].annotate("$t_1=1$: target reached,\n$T=2t_1=2$", xy=(1, 0), xytext=(1.05, 0.45), fontsize=10,
               arrowprops=dict(arrowstyle="->", lw=0.8))
ax[0].set_xlabel("switching time $t_1$ [s]"); ax[0].set_ylabel("final position $y(2t_1)$")
ax[0].set_title("one unknown: search over $t_1$", fontsize=11)
for t, c in ((0.6, "tab:green"), (1.0, "tab:red"), (1.4, "tab:purple")):
    s = np.linspace(0, t, 100)
    y1, v1 = 1 - s**2/2, -s
    ya, va = 1 - t**2/2, -t
    y2, v2 = ya + va*s + s**2/2, va + s
    ax[1].plot(np.r_[y1, y2], np.r_[v1, v2], color=c, lw=2 if t == 1.0 else 1.3, label="$t_1=%.2g$" % t)
    ax[1].plot(ya, va, "o", color=c, ms=5)
ax[1].plot(1, 0, "ks"); ax[1].plot(0, 0, "k*", ms=12)
ax[1].set_xlabel("position $y$"); ax[1].set_ylabel("velocity $v$")
ax[1].set_title("$u=-1$ until $t_1$, then $u=+1$ until $v=0$", fontsize=11)
ax[1].legend(fontsize=9, loc="lower left")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("to_switching_search.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 3
lp = TO.lp_min_steps(0.1)
OUT["lp"] = dict(N=lp["N"], T=lp["T"], log=lp["log"])
tt = np.linspace(0, 2, 400)
yc = np.where(tt < 1, 1 - tt**2/2, (tt-2)**2/2)
vc = np.where(tt < 1, -tt, tt - 2)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for i, (N, ok) in enumerate(lp["log"], 1):
    ax[0].plot(i, N, "o", color=C2 if ok else C3, ms=8)
    ax[0].annotate("%d" % N, (i, N), textcoords="offset points", xytext=(8, -3), fontsize=9)
ax[0].plot([], [], "o", color=C2, label="feasible"); ax[0].plot([], [], "o", color=C3, label="infeasible")
ax[0].set_xlabel("bisection step"); ax[0].set_ylabel("horizon $N$ tested")
ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("bisection on $N$ (one LP per step)", fontsize=11)
k = np.arange(lp["N"])
ax[1].step(k*0.1, lp["u"], where="post", color=C1, lw=1.8, label="LP solution, $N^*=%d$" % lp["N"])
ax[1].plot(tt, np.where(tt < 1, -1, 1), "k--", lw=1, label="continuous-time optimum")
ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("$u$"); ax[1].set_ylim(-1.3, 1.3); ax[1].legend(loc="upper left", fontsize=9)
ax[1].set_title("input", fontsize=11)
ax[2].plot(yc, vc, "k--", lw=1, label="continuous-time optimum")
ax[2].plot(lp["x"][:, 0], lp["x"][:, 1], "o-", color=C1, ms=3, lw=1.2, label="LP, $\\tau=0.1$")
ax[2].plot(*TO.X0, "ks"); ax[2].plot(0, 0, "k*", ms=10)
ax[2].set_xlabel("position $y$"); ax[2].set_ylabel("velocity $v$"); ax[2].legend(fontsize=9)
ax[2].set_title("phase plane", fontsize=11)
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("to_lp_bisection.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 4
dp = TO.dp_min_time(n=301, L=3.0, tau=0.02, eps=0.05)
g = dp["g"]; Y, V = np.meshgrid(g, g, indexing="ij"); Ts = TO.t_star(Y, V)
inner = (np.abs(Y) <= 2) & (np.abs(V) <= 2)
err = (dp["T"] - Ts)[inner & (Ts < 4)]
OUT["dp"] = dict(iters=dp["iters"], T_x0=float(dp["T"][np.argmin(abs(g-1)), np.argmin(abs(g))]),
                 err_median=float(np.median(np.abs(err))), err_p99=float(np.percentile(np.abs(err), 99)))
# greedy action from the computed T (sign of the better of u = -1, +1)
from scipy.interpolate import RegularGridInterpolator
I = RegularGridInterpolator((g, g), dp["T"], bounds_error=False, fill_value=50.0)
tau = 0.02
Tm = I(np.stack([Y + tau*V - tau**2/2, V - tau], -1)); Tp = I(np.stack([Y + tau*V + tau**2/2, V + tau], -1))
act = np.where(Tp < Tm, 1.0, -1.0)
vv = np.linspace(-2, 2, 200); ysw = -vv*np.abs(vv)/2

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
lev = [0.5, 1, 1.5, 2, 2.5, 3, 3.5]
cs = ax[0].contour(Y, V, np.where(inner, dp["T"], np.nan), levels=lev, colors=C1, linewidths=1.4)
ax[0].clabel(cs, fmt="%.1f", fontsize=8)
ax[0].contour(Y, V, np.where(inner, Ts, np.nan), levels=lev, colors="k", linestyles="--", linewidths=0.8)
ax[0].plot([], [], color=C1, label="value iteration on a grid"); ax[0].plot([], [], "k--", lw=0.8, label="exact $T^*(x)$")
ax[0].set_title("minimum time to the origin", fontsize=11)
ax[1].pcolormesh(Y, V, np.where(inner, act, np.nan), cmap=matplotlib.colors.ListedColormap(["#f4b6b6", "#b6d7f4"]), shading="auto")
ax[1].plot(ysw, vv, "k--", lw=1.2, label="switching curve $y=-v|v|/2$")
ax[1].text(1.0, 1.2, "$u=-1$", fontsize=12); ax[1].text(-1.6, -1.4, "$u=+1$", fontsize=12)
ax[1].set_title("action that minimizes $\\tau+T(x_{k+1})$", fontsize=11)
for a in ax:
    a.set_xlim(-2, 2); a.set_ylim(-2, 2); a.set_xlabel("position $y$"); a.set_ylabel("velocity $v$")
    a.legend(loc="lower left", fontsize=9); a.set_aspect("equal")
fig.tight_layout(); fig.savefig("to_dp_min_time.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 5: unicycle
u = TO.unicycle_example()
P = u["path"]
OUT["unicycle"] = dict(T=u["T"], T_check=u["T_check"], length=P["length"],
                       sim_end_error=u["sim_end_error"], vmax_reached=float(u["v"].max()),
                       kappa_max=float(np.abs(P["kappa"]).max()))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
pts = np.column_stack([P["x"], P["y"]]).reshape(-1, 1, 2)
lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="viridis", norm=plt.Normalize(0, TO.VMAX), lw=5)
lc.set_array(u["v"][:-1]); ax[0].add_collection(lc)
for ts in np.arange(1, u["t"][-1], 1.0):
    i = np.searchsorted(u["t"], ts); ax[0].plot(P["x"][i], P["y"][i], "o", color="k", ms=3.5)
ax[0].plot(u["sim"][::200, 0], u["sim"][::200, 1], ":", color=C3, lw=1.2, label="unicycle driven by $v(t)$, $\\omega(t)=\\kappa v$")
ax[0].set_aspect("equal"); ax[0].autoscale(); ax[0].set_xlabel("$p_1$ [m]"); ax[0].set_ylabel("$p_2$ [m]")
ax[0].set_title("path, coloured by speed (dots every 1 s)", fontsize=11); ax[0].legend(fontsize=9, loc="center")
cb = fig.colorbar(lc, ax=ax[0], fraction=0.03, pad=0.02); cb.set_label("$v$ [m/s]")
lim = np.minimum(TO.VMAX, TO.WMAX/np.maximum(np.abs(P["kappa"]), 1e-9))
ax[1].plot(P["s"], lim, color="0.6", lw=1.2, label="$\\min(v_{\\max},\\ \\omega_{\\max}/|\\kappa(s)|)$")
ax[1].plot(P["s"], u["v"], color=C1, lw=2, label="time-optimal $v(s)=\\sqrt{b(s)}$")
ax[1].set_xlabel("arc length $s$ [m]"); ax[1].set_ylabel("speed [m/s]"); ax[1].set_ylim(0, 1.15)
ax[1].legend(fontsize=9, loc="lower center"); ax[1].grid(alpha=0.3)
ax[1].set_title("speed along the path: T = %.2f s" % u["T"], fontsize=11)
fig.tight_layout(); fig.savefig("to_unicycle.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- method 5: Zandvoort
z = TO.zandvoort_example()
Z = z["path"]
OUT["zandvoort"] = dict(lap=z["T"], length=Z["length"], vmax_kmh=float(3.6*z["v"].max()),
                        vmin_kmh=float(3.6*z["v"].min()), glat_max=float(np.abs(z["glat"]).max()),
                        gbrake_max=float(-z["glong"].min()), gacc_max=float(z["glong"].max()),
                        status=z["status"], params=TO.F1)
fig = plt.figure(figsize=(13.5, 4.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.5, 0.85])
a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1]); a2 = fig.add_subplot(gs[2])
pts = np.column_stack([Z["x"], Z["y"]]); pts = np.vstack([pts, pts[:1]]).reshape(-1, 1, 2)
vk = 3.6*np.r_[z["v"], z["v"][:1]]
lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="plasma", norm=plt.Normalize(60, 340), lw=3.5)
lc.set_array(vk[:-1]); a0.add_collection(lc); a0.autoscale(); a0.set_aspect("equal"); a0.axis("off")
a0.plot(Z["x"][0], Z["y"][0], "ks", ms=5)
cb = fig.colorbar(lc, ax=a0, fraction=0.04, pad=0.0); cb.set_label("speed [km/h]")
a0.set_title("Zandvoort, lap %.1f s" % z["T"], fontsize=11)
a1.plot(Z["s"]/1000, 3.6*z["v"], color=C1, lw=1.6)
a1.set_xlabel("distance along the lap [km]"); a1.set_ylabel("speed [km/h]"); a1.grid(alpha=0.3)
a1.set_title("time-optimal speed along the fixed racing line", fontsize=11)
th = np.linspace(0, 2*np.pi, 200)
for vref, ls in ((70/3.6, ":"), (200/3.6, "--"), (300/3.6, "-")):
    rr = (TO.F1["mu0"] + TO.F1["k"]*vref**2)/TO.G
    a2.plot(rr*np.cos(th), rr*np.sin(th), color="0.55", ls=ls, lw=0.9, label="grip at %d km/h" % round(3.6*vref))
a2.scatter(z["glat"], z["glong"], s=3, c=3.6*z["v"], cmap="plasma", vmin=60, vmax=340)
a2.set_aspect("equal"); a2.set_xlabel("lateral [g]"); a2.set_ylabel("longitudinal [g]")
a2.legend(fontsize=7, loc="lower right"); a2.set_title("g-g diagram", fontsize=11); a2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("to_zandvoort.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- quadcopter
q = TO.quad_switching_times()
q100 = TO.quad_switching_times(L=100.0)
OUT["quad"] = dict(L50=dict(durations=list(q["durations"]), switches=list(q["switches"]), T=q["T"]),
                   L100=dict(switches=list(q100["switches"]), T=q100["T"]))
col = {N: TO.quad_time_scaling(N) for N in (20, 40, 80)}
OUT["quad"]["collocation"] = {N: c["T"] for N, c in col.items()}
lps = {tau: TO.quad_lp_min_steps(tau) for tau in (0.02, 0.01, 0.005, 0.001)}
OUT["quad"]["lp"] = {tau: dict(N=r["N"], T=r["T"], n_lp=r["n_lp"]) for tau, r in lps.items()}
# exact trajectory (piecewise, fine time grid)
L = 50.0; tt = np.linspace(0, q["T"], 2000); sw = np.r_[0, np.cumsum(q["durations"])]
uex = L*np.array([(1, -1, 1, -1)[min(np.searchsorted(sw, t, side="right") - 1, 3)] for t in tt])
Xex = [np.zeros(4)]
for k in range(len(tt) - 1):
    Ad, bd = TO._expm_affine(TO.AQ, TO.BQ*uex[k], tt[k+1] - tt[k]); Xex.append(Ad @ Xex[-1] + bd)
Xex = np.array(Xex)
c40, lp1 = col[40], lps[0.01]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(tt, uex, "k", lw=1.5, label="(2) switching times, exact")
ax[0].plot(c40["t"], c40["u"], "o-", color=C1, ms=3, lw=1, label="(1) collocation, $N=40$")
ax[0].step(np.arange(lp1["N"])*0.01, lp1["u"], where="post", color=C2, lw=1, label="(3) LP, $\\tau=0.01$")
ax[0].set_ylabel("$u=\\tau_\\theta/I_\\theta$"); ax[0].set_title("input", fontsize=11)
ax[1].plot(tt, Xex[:, 2], "k", lw=1.5); ax[1].plot(c40["t"], c40["X"][:, 2], "o", color=C1, ms=3)
ax[1].plot(np.arange(lp1["N"] + 1)*0.01, lp1["X"][:, 2], color=C2, lw=1)
ax[1].set_ylabel("pitch angle $\\theta$ [rad]"); ax[1].set_title("attitude", fontsize=11)
ax[2].plot(tt, Xex[:, 0], "k", lw=1.5); ax[2].plot(c40["t"], c40["X"][:, 0], "o", color=C1, ms=3)
ax[2].plot(np.arange(lp1["N"] + 1)*0.01, lp1["X"][:, 0], color=C2, lw=1)
ax[2].set_ylabel("position $y$ [m]"); ax[2].set_title("position", fontsize=11)
ax[2].legend(*ax[0].get_legend_handles_labels(), fontsize=9, loc="lower right")
for a in ax:
    a.set_xlabel("time [s]"); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("to_quadcopter.png", dpi=150); plt.close(fig)

json.dump(OUT, open("time_optimal_numbers.json", "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
