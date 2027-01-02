"""Figure for the Unit 9 slide "E. Time-optimal path following": the two steps.
Step 1: a geometric path for the tip of a planar two-link arm (links of 1 m).
Step 2: the timing along it, with joint-speed |qdot_i| <= 1 rad/s and
joint-acceleration |qddot_i| <= 2 rad/s^2 limits, which are linear in
(a, b) = (sddot, sdot^2): the time-optimal profile (convex, cvxpy) against a
fixed-shape rest-to-rest profile scaled to be feasible.
Writes ../../lectures/figures/lecture9/to_path_two_steps.png"""
import numpy as np, warnings, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import cvxpy as cp
L1 = L2 = 1.0
WMAX, AMAX = 1.0, 2.0          # joint speed [rad/s] and joint acceleration [rad/s^2] limits
def ik(p):
    x, y = p; c2 = (x*x + y*y - L1**2 - L2**2)/(2*L1*L2)
    q2 = np.arccos(np.clip(c2, -1, 1))
    q1 = np.arctan2(y, x) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    return np.array([q1, q2])
# tool path: a curved stroke for the tip (quarter of an ellipse plus a straight part)
n = 400
th = np.linspace(-0.35, 1.9, n + 1)
P = np.stack([1.15*np.cos(th) + 0.35, 1.05*np.sin(th) + 0.25], 1)
seg = np.linalg.norm(np.diff(P, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
ss = np.linspace(0, s[-1], n + 1); P = np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1); s = ss
Q = np.array([ik(p) for p in P]); Q[:, 0] = np.unwrap(Q[:, 0])
ds = s[1] - s[0]
dq = np.gradient(Q, ds, axis=0); ddq = np.gradient(dq, ds, axis=0)
# time-optimal timing: b = sdot^2, a = sddot;  qdot = q' sdot,  qddot = q' a + q'' b
b = cp.Variable(n + 1, nonneg=True)
a = (b[1:] - b[:-1])/(2*ds)
cons = [b[0] == 0, b[-1] == 0]
for i in range(2):
    cons += [cp.multiply(dq[:, i]**2, b) <= WMAX**2,
             cp.abs(cp.multiply(dq[:-1, i], a) + cp.multiply(ddq[:-1, i], b[:-1])) <= AMAX]
obj = cp.sum(cp.multiply(2*ds, cp.inv_pos(cp.sqrt(b[:-1]) + cp.sqrt(b[1:]))))
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.CLARABEL)
v_opt = np.sqrt(np.maximum(b.value, 0)); T_opt = float(np.sum(2*ds/(v_opt[:-1] + v_opt[1:])))
vlim = WMAX/np.max(np.abs(dq), axis=1)       # speed allowed by the joint-speed limits alone
# a simple alternative: a rest-to-rest profile of fixed shape, sdot = c*sqrt(sin(pi s/L)), scaled to be feasible
shape = np.sqrt(np.sin(np.pi*s/s[-1]))
def feasible(c):
    vv = c*shape; bb = vv**2; aa = (bb[1:] - bb[:-1])/(2*ds)
    qd = dq*vv[:, None]; qdd = dq[:-1]*aa[:, None] + ddq[:-1]*bb[:-1, None]
    return np.abs(qd).max() <= WMAX + 1e-9 and np.abs(qdd).max() <= AMAX + 1e-9
lo, hi = 0.0, 5.0
for _ in range(60):
    mid = (lo + hi)/2
    lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
v_simple = lo*shape
T_simple = float(np.sum(2*ds/np.maximum(v_simple[:-1] + v_simple[1:], 1e-12)))
print("path length %.2f m, T_opt %.2f s, T_simple %.2f s" % (s[-1], T_opt, T_simple))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[0.85, 1.25]))
ax[0].plot(P[:, 0], P[:, 1], color="tab:red", lw=3, label="tool path $p(s)$")
for k in np.linspace(0, n, 6).astype(int):
    q1, q2 = Q[k]; e = [L1*np.cos(q1), L1*np.sin(q1)]; t_ = [e[0] + L2*np.cos(q1 + q2), e[1] + L2*np.sin(q1 + q2)]
    ax[0].plot([0, e[0], t_[0]], [0, e[1], t_[1]], "o-", color="0.35", lw=2.5, ms=5, alpha=0.35 + 0.65*k/n)
ax[0].plot(0, 0, "ks", ms=10)
ax[0].annotate("$s=0$", P[0], xytext=(8, -14), textcoords="offset points", fontsize=10)
ax[0].annotate("$s=L$", P[-1], xytext=(-10, 8), textcoords="offset points", fontsize=10)
ax[0].set_aspect("equal"); ax[0].set_xlim(-0.9, 2.0); ax[0].set_ylim(-0.8, 1.9); ax[0].grid(alpha=0.3)
ax[0].set_title("step 1: the path (geometry only)", fontsize=11); ax[0].legend(fontsize=9, loc="lower left")
ax[1].plot(s, vlim, color="0.6", lw=1.3, label="joint-speed limit $\\min_i\\,\\omega_{\\max}/|q_i'(s)|$")
ax[1].plot(s, v_simple, color="tab:orange", lw=2, label="fixed-shape profile, scaled to be feasible: $T=%.2f$ s" % T_simple)
ax[1].plot(s, v_opt, color="tab:blue", lw=2.4, label="time-optimal profile (convex problem): $T=%.2f$ s" % T_opt)
ax[1].set_xlabel("arc length $s$ [m]"); ax[1].set_ylabel("path speed $\\dot s$ [m/s]")
ax[1].set_ylim(0, 1.25*max(vlim.max(), v_opt.max())); ax[1].legend(fontsize=8.5, loc="lower center"); ax[1].grid(alpha=0.3)
ax[1].set_title("step 2: the timing along the path", fontsize=11)
fig.tight_layout(); fig.savefig("../../lectures/figures/lecture9/to_path_two_steps.png", dpi=150); plt.close(fig)
