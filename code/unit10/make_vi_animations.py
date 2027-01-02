"""Animations of value iteration (and one of Q-learning) for the Unit 10 notes.

    python make_vi_animations.py            # all three
    python make_vi_animations.py inventory  # one of: inventory, maze, asset, still, qlearning, qlearning_fh

Writes, into ../../lectures/figures/lecture10/ (override with OUTDIR=...):
  vi_discounted_inventory.mp4  discounted value iteration, inventory control
  vi_shortest_path_maze.mp4    shortest-path value iteration, robot in a maze
  vi_asset_selling.mp4         value iteration for the asset selling problem
  vi_maze_k40.png              still of the maze after 40 iterations (Unit 10 slides)
  ql_discounted_inventory.mp4  Q-learning on the discounted inventory problem
  ql_finite_horizon_inventory.mp4  Q-learning on the finite-horizon (h = 7) inventory problem

Needs numpy, matplotlib and ffmpeg. Each video takes well under a minute.
Value iteration is started from J_0 = 0 in all three, so that the k-th
iterate J_k has a meaning: the optimal cost of a k-stage problem with zero
terminal cost.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, FancyArrow

plt.rcParams.update({"font.size": 12, "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False})
OUTDIR = os.environ.get("OUTDIR", "../../lectures/figures/lecture10")
FPS = 20
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def frame_plan(K, slow=10, n_slow=10, n_fast=4, hold_slow=8, hold_end=60):
    """List of (k, t) pairs: show iterate k morphing towards k+1 by t in [0,1)."""
    plan = []
    for k in range(K):
        n = n_slow if k < slow else n_fast
        plan += [(k, 0.0)] * (hold_slow if k < slow else 1)
        plan += [(k, (s + 1) / (n + 1)) for s in range(n)]
    plan += [(K, 0.0)] * hold_end
    return plan


def save(anim, name):
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, name)
    anim.save(path, writer=animation.FFMpegWriter(
        fps=FPS, bitrate=-1, extra_args=["-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow"]))
    print("wrote", path)


# =========================================================================
# 1. Discounted cost: inventory control
# =========================================================================
def inventory_model():
    """Stationary version of the Unit 2 inventory problem.

    Stock i in {0..N}; order u in {0..N-i}; demand d in {0,1,2,3} with
    probabilities pd, i.i.d.; next stock max(i+u-d, 0). Stage cost =
    storage + ordering - revenue (a negative cost is a profit), as in Unit 2.
    """
    N, price, c_item, c_tr, c_stor = 4, 10.0, 5.0, 0.5, 0.2
    pd = np.array([0.1, 0.4, 0.3, 0.2])
    d = np.arange(len(pd))
    acts = [list(range(N + 1 - i)) for i in range(N + 1)]
    g = {}; P = {}
    for i in range(N + 1):
        for u in acts[i]:
            sold = np.minimum(i + u, d)
            g[i, u] = c_stor * i + (c_item * u + (c_tr if u > 0 else 0)) - price * (pd @ sold)
            nxt = np.maximum(i + u - d, 0)
            P[i, u] = np.array([pd[nxt == j].sum() for j in range(N + 1)])   # P[i,u][j] = P_ji(u)
    return N, acts, g, P


def vi_discounted(N, acts, g, P, alpha, K):
    J = np.zeros(N + 1); Js = [J.copy()]; mus = [np.full(N + 1, -1)]
    for _ in range(K):
        Q = [[g[i, u] + alpha * P[i, u] @ J for u in acts[i]] for i in range(N + 1)]
        J = np.array([min(q) for q in Q]); Js.append(J.copy())
        mus.append(np.array([acts[i][int(np.argmin(Q[i]))] for i in range(N + 1)]))
    return np.array(Js), np.array(mus)


def anim_inventory():
    alpha, K = 0.8, 40
    N, acts, g, P = inventory_model()
    Js, mus = vi_discounted(N, acts, g, P, alpha, K)
    Jstar, mustar = vi_discounted(N, acts, g, P, alpha, 400)
    Jstar, mustar = Jstar[-1], mustar[-1]
    print("inventory: J* =", np.round(Jstar, 2), " mu* =", mustar,
          " |J_K - J*| =", np.abs(Js[-1] - Jstar).max())

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.955, "Value iteration, discounted cost: inventory control", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, r"stock $i\in\{0,\dots,4\}$, order $u$, random demand $d\in\{0,1,2,3\}$;"
             r"  $g$ = storage + ordering $-$ sales revenue (negative cost = profit);  $\alpha=0.8$",
             fontsize=12.5, color="0.25")
    axS = fig.add_axes([0.04, 0.70, 0.92, 0.15])
    axB = fig.add_axes([0.07, 0.215, 0.40, 0.40])
    axC = fig.add_axes([0.56, 0.215, 0.40, 0.40])
    txt_k = fig.text(0.04, 0.865, "", fontsize=14)
    fig.text(0.04, 0.03,
             r"$J_{k+1}(i)=\min_{u}\left[\,g(i,u)+\alpha\,\Sigma_j\, P_{ji}(u)\,J_k(j)\right]$:"
             r"  each iteration adds one stage at the front; the $k$ stages already counted move one"
             "\n" r"stage later and are multiplied by $\alpha$, so they matter less and less --"
             r" this is why $J_k$ converges to $J^\star$.", fontsize=13)

    # horizon strip
    nbox, w = 40, 1.0
    axS.set_xlim(-0.5, nbox + 0.5); axS.set_ylim(-0.9, 1.25); axS.axis("off")
    boxes = [Rectangle((0, 0), 0.86 * w, 0.9, color=COLORS[0]) for _ in range(nbox + 1)]
    for b in boxes:
        axS.add_patch(b)
    wtxt = [axS.text(0, 0.45, "", ha="center", va="center", fontsize=10, color="white") for _ in range(6)]
    axS.text(-0.45, 1.08, r"the $k$ stages counted in $J_k$ (darker = larger weight $\alpha^\ell$ in the cost)",
             fontsize=11.5, color="0.3")
    lab0 = axS.text(0.43, -0.45, r"stage 0", ha="center", fontsize=10.5, color="0.3")

    # bar chart
    xb = np.arange(N + 1)
    bars = axB.bar(xb, np.zeros(N + 1), width=0.6, color=COLORS[:N + 1])
    for i in range(N + 1):
        axB.plot([i - 0.38, i + 0.38], [Jstar[i]] * 2, "k--", lw=1.3)
    axB.plot([], [], "k--", lw=1.3, label=r"$J^\star(i)$ (converged)")
    axB.legend(loc="lower left", fontsize=10.5, frameon=False)
    axB.set_xticks(xb); axB.set_xlabel("stock $i$")
    lo = 1.15 * Jstar.min()
    axB.set_ylim(lo, 2); axB.axhline(0, color="k", lw=0.8)
    axB.set_title(r"$J_k(i)$ = optimal expected discounted cost of $k$ stages from stock $i$", fontsize=12.5)
    utxt = [axB.text(i, -1.2, "", ha="center", va="top", fontsize=10.5, color="white", weight="bold") for i in range(N + 1)]
    axB.text(0.99, 0.03, r"in the bars: first decision $\mu_k(i)$", transform=axB.transAxes, ha="right", fontsize=10.5, color="0.3")

    # convergence plot
    axC.set_xlim(0, K); axC.set_ylim(lo, 2); axC.axhline(0, color="k", lw=0.8)
    axC.set_xlabel("iteration $k$ (= number of stages)"); axC.set_ylabel("$J_k(i)$")
    axC.set_title(r"$J_k(i)$ converges to $J^\star(i)$ as $k$ grows", fontsize=12.5)
    lines = [axC.plot([], [], "o-", color=COLORS[i], ms=3.5, lw=1.6, label=f"$i={i}$")[0] for i in range(N + 1)]
    for i in range(N + 1):
        axC.axhline(Jstar[i], color=COLORS[i], ls="--", lw=0.9, alpha=0.7)
    axC.legend(loc="upper right", ncol=5, fontsize=10, frameon=False, handlelength=1.2, columnspacing=0.8)

    plan = frame_plan(K)

    def draw(fr):
        k, t = plan[fr]
        Jk = Js[k] + t * (Js[min(k + 1, K)] - Js[k])
        for i, b in enumerate(bars):
            b.set_height(Jk[i])
        mu = mus[k] if k > 0 else None
        for i in range(N + 1):
            utxt[i].set_text("" if mu is None else f"order {mu[i]}")
        txt_k.set_text(f"iteration $k={k}$" + ("" if t == 0 else f"$\\ \\to\\ {k+1}$"))
        # stages: existing k stages sit at positions l+t, the new one fades in at 0
        for l, b in enumerate(boxes):
            if l < k:
                pos, a = l + t, alpha ** (l + t)
            elif l == k and t > 0:
                pos, a = t - 1.0, t      # new stage sliding in at the front
            else:
                b.set_visible(False); continue
            b.set_xy((pos, 0)); b.set_visible(pos < nbox)
            b.set_alpha(min(1.0, a) if l == k else 0.12 + 0.88 * a)
        for l, tx in enumerate(wtxt):
            if l < k + (1 if t > 0 else 0):
                tx.set_position((l + 0.43, 0.45))
                tx.set_text("1" if l == 0 else (r"$\alpha$" if l == 1 else rf"$\alpha^{l}$"))
            else:
                tx.set_text("")
        lab0.set_visible(k > 0 or t > 0)
        n = k + 1
        for i in range(N + 1):
            lines[i].set_data(np.arange(n), Js[:n, i])
        return []

    if os.environ.get("PREVIEW"):
        for fr in [int(x) for x in os.environ["PREVIEW"].split(",")]:
            draw(fr); fig.savefig(f"prev_inv_{fr}.png")
        return
    anim = animation.FuncAnimation(fig, draw, frames=len(plan), blit=False)
    save(anim, "vi_discounted_inventory.mp4")
    plt.close(fig)




# =========================================================================
# 2. Shortest path: a robot in a maze
# =========================================================================
MAZE = [
    "#############",
    "#...#.....#G#",
    "#...#.###.#.#",
    "#...#...#...#",
    "#.###.#.###.#",
    "#.....#.....#",
    "#.#####.###.#",
    "#.......#...#",
    "#############",
]
P_INTENDED = 0.8            # the commanded move happens; otherwise a slip to either side (0.1 each)


def maze_model():
    grid = np.array([list(r) for r in MAZE])
    cells = [(r, c) for r in range(grid.shape[0]) for c in range(grid.shape[1]) if grid[r, c] != "#"]
    idx = {rc: n for n, rc in enumerate(cells)}
    goal = idx[tuple(np.argwhere(grid == "G")[0])]
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]           # N E S W
    def step(rc, m):
        r, c = rc[0] + moves[m][0], rc[1] + moves[m][1]
        return idx.get((r, c), idx[rc])                  # blocked move: stay put
    n = len(cells)
    P = np.zeros((n, 4, n))                               # P[i, u, j] = P_ji(u)
    for i, rc in enumerate(cells):
        if i == goal:
            P[i, :, i] = 1; continue
        for u in range(4):
            P[i, u, step(rc, u)] += P_INTENDED
            for s in ((u + 1) % 4, (u + 3) % 4):
                P[i, u, step(rc, s)] += (1 - P_INTENDED) / 2
    g = np.ones(n); g[goal] = 0.0
    return grid, cells, goal, P, g


def vi_ssp(P, g, goal, K):
    n = len(g); J = np.zeros(n); Js = [J.copy()]; mus = [np.full(n, -1)]
    for _ in range(K):
        Q = g[:, None] + P @ J                            # Q[i,u] = g(i) + sum_j P_ji(u) J(j)
        Q[goal] = 0.0
        J = Q.min(1); Js.append(J.copy())
        mu = Q.argmin(1); mu[np.ptp(Q, 1) < 1e-9] = -1    # -1: all moves equally good (no arrow)
        mus.append(mu)
    return np.array(Js), np.array(mus)


def anim_maze():
    grid, cells, goal, P, g = maze_model()
    K = 70
    Js, mus = vi_ssp(P, g, goal, K)
    Jl, ml = vi_ssp(P, g, goal, 2000)
    Jstar = Jl[-1]
    print("maze: %d cells, max J* = %.2f, |J_K - J*| = %.3g" % (len(cells), Jstar.max(), np.abs(Js[-1] - Jstar).max()))
    H, W = grid.shape
    A = cells.index((7, 1)); B = cells.index((5, 5)); C = cells.index((3, 11))
    marks = {"A": A, "B": B, "C": C}

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.955, "Value iteration, shortest path: a robot in a maze", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, r"moves N, E, S, W; with probability 0.2 the robot slips sideways instead;"
             r"  cost 1 per move;  goal G absorbing and free", fontsize=12.5, color="0.25")
    txt_k = fig.text(0.04, 0.865, "", fontsize=14)
    axM = fig.add_axes([0.03, 0.19, 0.56, 0.64])
    axC = fig.add_axes([0.68, 0.24, 0.29, 0.55])
    fig.text(0.04, 0.03,
             r"$J_{k+1}(i)=\min_{u}\left[\,1+\Sigma_j\,P_{ji}(u)\,J_k(j)\right]$, $J_0=0$:  $J_k(i)$ is the minimal expected number"
             r" of moves to reach G, counting at most $k$ moves." "\n"
             r"Cells that cannot reach G in $k$ moves have $J_k(i)=k$: the correct values spread out from G one cell"
             r" per iteration, then slips make them creep up to $J^\star$.", fontsize=12.5)

    cmap = plt.get_cmap("viridis_r")
    vmax = np.ceil(Jstar.max())
    axM.set_xlim(0, W); axM.set_ylim(H, 0); axM.set_aspect("equal"); axM.axis("off")
    rects, vals, arrs = {}, {}, {}
    for r in range(H):
        for c in range(W):
            if grid[r, c] == "#":
                axM.add_patch(Rectangle((c, r), 1, 1, color="0.25"))
    for n, (r, c) in enumerate(cells):
        rects[n] = Rectangle((c, r), 1, 1, facecolor="white", edgecolor="0.6", lw=0.6)
        axM.add_patch(rects[n])
        vals[n] = axM.text(c + 0.5, r + 0.72, "", ha="center", va="center", fontsize=8.5)
    axM.text(cells[goal][1] + 0.5, cells[goal][0] + 0.5, "G", ha="center", va="center", fontsize=15, weight="bold", color="white")
    for name, n in marks.items():
        axM.text(cells[n][1] + 0.05, cells[n][0] + 0.05, name, fontsize=10, weight="bold", color="crimson", va="top", ha="left",
                 bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="crimson", lw=0.8), zorder=5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axM, fraction=0.03, pad=0.01); cb.ax.set_title("$J_k(i)$", fontsize=12)
    DIR = [(0, -1), (1, 0), (0, 1), (-1, 0)]              # (dx, dy) on screen for N E S W

    axC.set_xlim(0, K); axC.set_ylim(0, vmax * 1.08)
    axC.set_xlabel("iteration $k$"); axC.set_ylabel("$J_k(i)$")
    axC.set_title(r"$J_k$ at the marked cells; dashed: $J^\star$", fontsize=12.5)
    axC.plot([0, vmax], [0, vmax], ":", color="0.5", lw=1)
    axC.text(vmax * 0.18, vmax * 0.80, "dotted: $J_k=k$", color="0.4", fontsize=11)
    mcol = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c"}
    lines = {}
    for name, n in marks.items():
        axC.axhline(Jstar[n], color=mcol[name], ls="--", lw=1)
        lines[name] = axC.plot([], [], "-", color=mcol[name], lw={"A": 4.5, "B": 2.5, "C": 2}[name], label=f"cell {name}")[0]
    axC.legend(loc="lower right", fontsize=11, frameon=False)

    plan = frame_plan(K, slow=22, n_slow=5, n_fast=2, hold_slow=6, hold_end=60)
    arrow_artists = []

    def draw(fr):
        k, t = plan[fr]
        Jk = Js[k] + t * (Js[min(k + 1, K)] - Js[k])
        for n in range(len(cells)):
            if n == goal:
                rects[n].set_facecolor("#444466"); continue
            rects[n].set_facecolor(cmap(min(Jk[n] / vmax, 1.0)))
            vals[n].set_text(f"{Jk[n]:.1f}")
            vals[n].set_color("white" if Jk[n] / vmax > 0.55 else "black")
        for a in arrow_artists:
            a.remove()
        arrow_artists.clear()
        if k > 0:
            for n, (r, c) in enumerate(cells):
                m = mus[k][n]
                if n == goal or m < 0:
                    continue
                dx, dy = DIR[m]
                arrow_artists.append(axM.add_patch(FancyArrow(c + 0.5 - 0.17 * dx, r + 0.36 - 0.17 * dy, 0.34 * dx, 0.34 * dy,
                                                               width=0.04, head_width=0.16, head_length=0.12,
                                                               length_includes_head=True, color="black" if Jk[n] / vmax <= 0.55 else "white")))
        txt_k.set_text(f"iteration $k={k}$" + ("" if t == 0 else f"$\\ \\to\\ {k+1}$")
                       + "      arrows: minimiser $\\mu_k(i)$ (none where all moves are equally good)")
        for name, n in marks.items():
            lines[name].set_data(np.arange(k + 1), Js[:k + 1, n])
        return []

    if os.environ.get("PREVIEW"):
        for fr in [int(x) for x in os.environ["PREVIEW"].split(",")]:
            draw(fr); fig.savefig(f"prev_maze_{fr}.png")
        return
    anim = animation.FuncAnimation(fig, draw, frames=len(plan), blit=False)
    save(anim, "vi_shortest_path_maze.mp4")
    plt.close(fig)


# =========================================================================
# 3. Asset selling (Unit 10 notes; A_10_AssetSellingValueIteration.ipynb)
# =========================================================================
def anim_asset():
    C, alpha = 101, 0.99
    c = 10000 + np.arange(C) * 100.0
    p = np.exp(-(c - c[C // 2]) ** 2 / (2 * 2000.0 ** 2)); p /= p.sum()
    J = np.zeros(C); Js = [J.copy()]; waits = [np.nan]; thr = [np.nan]
    while True:
        wait = alpha * (p @ J)
        Jn = np.maximum(c, wait)
        if np.max(np.abs(Jn - J)) < 1e-3:       # same stopping rule as the notebook: 63 iterates
            break
        J = Jn; Js.append(J.copy()); waits.append(wait); thr.append(c[np.argmax(c >= wait)])
    Js, waits, thr = np.array(Js), np.array(waits), np.array(thr)
    K = len(Js) - 1
    wstar = alpha * (p @ Js[-1]); tstar = c[np.argmax(c >= wstar)]
    print("asset: %d iterations, wait value %.1f, threshold %.0f" % (K, wstar, tstar))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.955, "Value iteration: when to sell an asset", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, r"scaled offers $i\in\{10\,000,\dots,20\,000\}$ euros (distribution on the right);"
             r"  sell now ($u=1$) or wait ($u=0$);  $\alpha=0.99$;  revenue is maximised", fontsize=12.5, color="0.25")
    txt_k = fig.text(0.04, 0.865, "", fontsize=14)
    axJ = fig.add_axes([0.07, 0.20, 0.52, 0.60])
    axP = fig.add_axes([0.68, 0.61, 0.29, 0.19])
    axT = fig.add_axes([0.68, 0.20, 0.29, 0.30])
    fig.text(0.04, 0.03,
             r"$J_{k+1}(i)=\max\{\,i,\ \alpha\,\Sigma_\ell\, p_\ell\, J_k(c_\ell)\}$, $J_0=0$:  $J_k(i)$ is the best expected"
             r" discounted revenue with offer $i$ on the table if the car must be sold" "\n"
             r"within $k$ offers (an unsold car is worth nothing). More offers to wait for make waiting more valuable;"
             r" the threshold rises and settles.", fontsize=12.5)

    k1 = 1e-3
    axJ.set_xlim(c[0] * k1, c[-1] * k1); axJ.set_ylim(9.5, 20.5)
    axJ.set_xlabel("current scaled offer $i$ [k euro]"); axJ.set_ylabel("$J_k(i)$ [k euro]")
    axJ.plot(c * k1, c * k1, ":", color="0.5", lw=1)
    axJ.text(10.3, 10.9, "sell now: $J=i$", color="0.4", fontsize=11, rotation=0)
    axJ.plot(c * k1, Js[-1] * k1, "k--", lw=1.2, label=r"$J^\star$ (converged)")
    ghosts = [axJ.plot([], [], color="0.75", lw=0.8)[0] for _ in range(K + 1)]
    cur, = axJ.plot([], [], color=COLORS[0], lw=3, label="$J_k$")
    wline = axJ.axhline(np.nan, color=COLORS[1], lw=1.5, label=r"value of waiting $\alpha\,\Sigma_\ell\, p_\ell J_k(c_\ell)$")
    tline = axJ.axvline(np.nan, color=COLORS[3], lw=1.5)
    ttxt = axJ.text(0, 19.9, "", color=COLORS[3], fontsize=11.5, ha="left")
    axJ.legend(loc="upper left", fontsize=11, frameon=False)
    wtxt = axJ.text(19.9, 0, "", color=COLORS[1], fontsize=11, ha="right", va="bottom")

    axP.bar(c * k1, p, width=0.08, color="0.55")
    axP.set_title(r"offer distribution $p_\ell$", fontsize=12); axP.set_yticks([])
    axP.set_xlim(c[0] * k1, c[-1] * k1)
    axP.axvline(15, color="0.3", lw=0.8, ls=":")

    axT.set_xlim(0, K); axT.set_ylim(9.8, 17.5)
    axT.axhline(tstar * k1, color=COLORS[3], ls="--", lw=1); axT.axhline(wstar * k1, color=COLORS[1], ls="--", lw=1)
    lt, = axT.plot([], [], color=COLORS[3], lw=2, label="threshold")
    lw_, = axT.plot([], [], color=COLORS[1], lw=2, label="value of waiting")
    axT.set_xlabel("iteration $k$"); axT.set_ylabel("[k euro]")
    axT.legend(loc="lower right", fontsize=10.5, frameon=False)

    plan = frame_plan(K, slow=12, n_slow=8, n_fast=3, hold_slow=8, hold_end=60)

    def draw(fr):
        k, t = plan[fr]
        Jk = Js[k] + t * (Js[min(k + 1, K)] - Js[k])
        for j, gl in enumerate(ghosts):
            gl.set_data(c * k1, Js[j] * k1) if 0 < j < k else gl.set_data([], [])
        cur.set_data(c * k1, Jk * k1)
        if k >= 1:
            w = waits[k]; th = thr[k]
            wline.set_ydata([w * k1] * 2); tline.set_xdata([th * k1] * 2)
            ttxt.set_position((th * k1 + 0.1, 19.6)); ttxt.set_text(f"sell if $i\\geq$ {th:,.0f}".replace(",", "\u2009"))
            wtxt.set_position((19.9, w * k1 + 0.1)); wtxt.set_text(f"{w:,.0f}".replace(",", "\u2009"))
        else:
            wline.set_ydata([np.nan] * 2); tline.set_xdata([np.nan] * 2); ttxt.set_text(""); wtxt.set_text("")
        txt_k.set_text(f"iteration $k={k}$" + ("" if t == 0 else f"$\\ \\to\\ {k+1}$")
                       + ("     $J_0=0$: nothing has been sold yet" if k == 0 else ""))
        ks = np.arange(1, k + 1)
        lt.set_data(ks, thr[1:k + 1] * k1); lw_.set_data(ks, waits[1:k + 1] * k1)
        return []

    if os.environ.get("PREVIEW"):
        for fr in [int(x) for x in os.environ["PREVIEW"].split(",")]:
            draw(fr); fig.savefig(f"prev_asset_{fr}.png")
        return
    anim = animation.FuncAnimation(fig, draw, frames=len(plan), blit=False)
    save(anim, "vi_asset_selling.mp4")
    plt.close(fig)


def still_maze(k=40, name="vi_maze_k40.png"):
    """Still for the slides: the maze after k iterations (values and arrows)."""
    grid, cells, goal, P, g = maze_model()
    Js, mus = vi_ssp(P, g, goal, k)
    Jk, mu = Js[k], mus[k]
    Jstar = vi_ssp(P, g, goal, 2000)[0][-1]
    H, W = grid.shape
    cmap = plt.get_cmap("viridis_r"); vmax = np.ceil(Jstar.max())
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=150)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.axis("off")
    for r in range(H):
        for c in range(W):
            if grid[r, c] == "#":
                ax.add_patch(Rectangle((c, r), 1, 1, color="0.25"))
    DIR = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for n, (r, c) in enumerate(cells):
        if n == goal:
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#444466", edgecolor="0.6", lw=0.6))
            ax.text(c + 0.5, r + 0.5, "G", ha="center", va="center", fontsize=15, weight="bold", color="white")
            continue
        dark = Jk[n] / vmax > 0.55
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=cmap(min(Jk[n] / vmax, 1)), edgecolor="0.6", lw=0.6))
        ax.text(c + 0.5, r + 0.74, f"{Jk[n]:.1f}", ha="center", va="center", fontsize=9, color="white" if dark else "black")
        if mu[n] >= 0:
            dx, dy = DIR[mu[n]]
            ax.add_patch(FancyArrow(c + 0.5 - 0.17 * dx, r + 0.36 - 0.17 * dy, 0.34 * dx, 0.34 * dy, width=0.04,
                                    head_width=0.16, head_length=0.12, length_includes_head=True,
                                    color="white" if dark else "black"))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01); cb.set_label(f"$J_{{{k}}}(i)$", fontsize=12)
    ax.set_title(f"After $k={k}$ iterations: $J_{{{k}}}(i)$ in each cell, arrows $\\mu_{{{k}}}(i)$;"
                 f"  $\\max_i|J_{{{k}}}(i)-J^\\star(i)|={np.abs(Jk - Jstar).max():.3f}$", fontsize=13)
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(os.path.join(OUTDIR, name), bbox_inches="tight"); plt.close(fig)
    print("wrote", os.path.join(OUTDIR, name))


# =========================================================================
# 4. Q-learning on the discounted inventory problem (same model as 1.)
# =========================================================================
QL = dict(alpha=0.8, eps=0.3, T=60, x0=0, seed=0, window=8)


def qlearning_inventory(T, alpha=0.8, eps=0.3, x0=0, seed=3):
    """One long simulation, epsilon-greedy exploration, step size 1/n(i,u)^0.6.

    Returns the trajectory and, for every time t, the Q-factors *before* the
    update made at time t (Qs[t]) -- Qs[T] is the final table."""
    N, acts, g, P = inventory_model()
    pd = np.array([0.1, 0.4, 0.3, 0.2])
    rng = np.random.default_rng(seed)
    Q = np.full((N + 1, N + 1), np.nan)
    for i in range(N + 1):
        Q[i, acts[i]] = 0.0
    cnt = np.zeros_like(Q)
    Qs, steps = [Q.copy()], []
    x = x0
    for t in range(T):
        best = np.flatnonzero(Q[x] == np.nanmin(Q[x]))
        greedy = int(rng.choice(best))           # ties broken at random
        explore = rng.random() < eps
        u = int(rng.choice(acts[x])) if explore else greedy
        d = int(rng.choice(4, p=pd)); xn = max(x + u - d, 0)
        cost = 0.2 * x + (5 * u + (0.5 if u > 0 else 0)) - 10 * min(x + u, d)
        cnt[x, u] += 1; gam = 1 / cnt[x, u] ** 0.6
        old = Q[x, u]
        Q[x, u] = (1 - gam) * old + gam * (cost + alpha * np.nanmin(Q[xn]))
        steps.append(dict(x=x, u=u, d=d, xn=xn, cost=cost, gam=gam, old=old, new=Q[x, u],
                          explore=explore and u != greedy))
        Qs.append(Q.copy()); x = xn
    return Qs, steps, acts


def anim_qlearning():
    T, Wn = QL["T"], QL["window"]
    Qs, steps, acts = qlearning_inventory(T, QL["alpha"], QL["eps"], QL["x0"], QL["seed"])
    N = 4
    Jt = [np.nanmin(Q, 1) for Q in Qs]
    Mt = [np.array([int(np.nanargmin(Q[i])) for i in range(N + 1)]) for Q in Qs]
    traj = [QL["x0"]] + [s_["xn"] for s_ in steps]
    Qlong, _, _ = qlearning_inventory(200_000, QL["alpha"], QL["eps"], QL["x0"], QL["seed"])
    Jlong = np.nanmin(Qlong[-1], 1)
    _, acts_, g_, P_ = inventory_model()
    Jstar, mu_star = [a[-1] for a in vi_discounted(N, acts_, g_, P_, QL["alpha"], 400)]
    print("Q-learning: J after %d steps" % T, np.round(Jt[-1], 1), " after 200000", np.round(Jlong, 1), " J*", np.round(Jstar, 1))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.955, "Q-learning, discounted cost: inventory control", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, r"same model and $\alpha=0.8$ as the value-iteration example;  one long simulation from stock $0$,"
             r" $\epsilon$-greedy ($\epsilon=0.3$),  $Q_0=0$,  step size $\gamma=1/n(i,u)^{0.6}$", fontsize=12.5, color="0.25")
    ax = fig.add_axes([0.03, 0.27, 0.94, 0.60])
    info = fig.text(0.04, 0.165, "", fontsize=13.5)
    fig.text(0.04, 0.035,
             r"Above each circle: $J_t(i)=\min_u Q_t(i,u)$ (grey: latest estimate, stage not reached yet).  Grey numbers and arrows:"
             r" greedy order $\mu_t(i)$" "\n"
             r"and the stocks it can lead to.  Red: the simulated trajectory -- only $Q(x_t,u_t)$ is updated, so only the value"
             r" at the visited stock changes.", fontsize=12)
    pd = np.array([0.1, 0.4, 0.3, 0.2])

    # frame plan: (t, phase, s) -- phase 0 = draw arrow to x_{t+1}, 1 = update value, 2 = slide window
    plan = [(0, -1, 0.0)] * 40                                   # initial estimates
    for t in range(T):
        slow = t < 6
        na, nu, ns = (8, 8, 8) if slow else (3, 3, 4)
        plan += [(t, 0, (j + 1) / na) for j in range(na)]
        plan += [(t, 1, (j + 1) / nu) for j in range(nu)] + [(t, 1, 1.0)] * (6 if slow else 2)
        if t + 1 > Wn // 2:
            plan += [(t, 2, (j + 1) / ns) for j in range(ns)]
    plan += [(T, -1, 0.0)] * 70
    # fast-forward: the same simulation continued, shown at a few checkpoints
    CK = [T, 1_000, 10_000, 200_000]
    for c_ in range(1, len(CK)):
        plan += [(T, -2, c_ - 1 + (j + 1) / 10) for j in range(10)] + [(T, -2, float(c_))] * 32
    plan += [(T, -2, float(len(CK) - 1))] * 30

    def start_of(t):                       # left end of the window when the trajectory is at t
        return max(0, t - Wn // 2)

    def draw_ff(pos):
        """Fast-forward frame: estimates after CK[pos] steps (interpolated between checkpoints)."""
        ax.cla(); ax.axis("off")
        a_, b_ = int(np.floor(pos)), min(int(np.floor(pos)) + 1, len(CK) - 1)
        f_ = pos - a_
        J = np.nanmin(Qlong[CK[a_]], 1) * (1 - f_) + np.nanmin(Qlong[CK[b_]], 1) * f_
        Q_ = Qlong[CK[a_] if f_ < 0.5 else CK[b_]]
        M = np.array([int(np.nanargmin(Q_[i])) for i in range(N + 1)])
        s0 = start_of(T)
        ax.set_xlim(s0 - 0.75, s0 + Wn + 0.75); ax.set_ylim(-0.95, N + 0.75)
        for k in range(s0, s0 + Wn + 1):
            for i in range(N + 1):
                if k < s0 + Wn:
                    for j in sorted({max(i + M[i] - d, 0) for d in range(4)}):
                        ax.annotate("", xy=(k + 1 - 0.13, j), xytext=(k + 0.13, i),
                                    arrowprops=dict(arrowstyle="-|>", color="0.72", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
                    ax.text(k + 0.17, i + 0.17, f"{M[i]}", fontsize=9.5, color="0.5")
                ax.scatter([k], [i], s=520, facecolor="white", edgecolor="black", lw=1.2, zorder=3)
                ax.text(k, i, f"{i}", ha="center", va="center", fontsize=11.5, zorder=4)
                ax.text(k - 0.05, i + 0.30, f"{J[i]:.1f}", ha="center", va="bottom", fontsize=10, zorder=5)
        n_ = CK[a_] if f_ < 0.5 else CK[b_]
        ax.text(s0 + Wn / 2, -0.62, "fast-forward, same simulation: after " + f"{n_:,}".replace(",", "\u2009") + " steps",
                ha="center", fontsize=13, color="#d62728", weight="bold")
        fmt = lambda v, d=1: "(" + ",\\ ".join(f"{x:.{d}f}" for x in v) + ")"
        info.set_text(f"after {n_:,} steps:".replace(",", "\u2009") + f"  $J={fmt(np.nanmin(Qlong[n_], 1))}$,  greedy orders ${fmt(M, 0)}$\n"
                      + f"value iteration:  $J^\\star={fmt(Jstar)}$,  optimal orders ${fmt(mu_star, 0)}$")
        return []

    def draw(fr):
        t, ph, sfrac = plan[fr]
        if ph == -2:
            return draw_ff(sfrac)
        ax.cla(); ax.axis("off")
        # which time is "current", and how far the window has slid
        if ph == -1:
            cur, s0 = t, start_of(t)
        else:
            cur = t + 1 if ph == 2 else t
            s0 = start_of(t) + (sfrac if ph == 2 and t + 1 > Wn // 2 else 0)
        ax.set_xlim(s0 - 0.75, s0 + Wn + 0.75); ax.set_ylim(-0.95, N + 0.75)
        lo, hi = int(np.floor(s0)), int(np.ceil(s0)) + Wn
        updated = ph >= 1 or (ph == -1 and t > 0)              # has the update at time t been applied?
        def J_at(k):                        # values shown in column k
            if k < t or (k == t and ph >= 1):
                return Jt[k + 1] if k < t or ph >= 1 else Jt[k]
            return Jt[t + 1] if (ph >= 1 and k > t) else Jt[min(t, T)]
        def M_at(k):
            if k < t:
                return Mt[k + 1]
            return Mt[t + 1] if ph >= 1 and t < T else Mt[min(t, T)]
        for k in range(lo, hi + 1):
            Jk, Mk = J_at(k), M_at(k)
            past = k < t or (k == t and ph >= 1 and t < T)
            for i in range(N + 1):
                if k < hi:                  # policy arrows to the next column
                    nxt = sorted({max(i + Mk[i] - d, 0) for d in range(4)})
                    for j in nxt:
                        ax.annotate("", xy=(k + 1 - 0.13, j), xytext=(k + 0.13, i),
                                    arrowprops=dict(arrowstyle="-|>", color="0.72", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
                    ax.text(k + 0.17, i + 0.17, f"{Mk[i]}", fontsize=9.5, color="0.5")
                on_traj = k <= t and i == traj[k]
                fc = "#fde0dd" if (k == t and i == traj[k] and t < T) else "white"
                ax.scatter([k], [i], s=520, facecolor=fc, edgecolor="#d62728" if on_traj else "black",
                           lw=2.2 if on_traj else 1.2, zorder=3)
                ax.text(k, i, f"{i}", ha="center", va="center", fontsize=11.5, zorder=4)
                val = Jk[i]
                col = "black" if past or k <= t else "0.55"
                if k == t and t < T and i == steps[t]["x"] and ph == 1:
                    val = Jt[t][i] + sfrac * (Jt[t + 1][i] - Jt[t][i]); col = "#d62728"
                weight = "bold" if (k == t and t < T and i == steps[t]["x"] and ph >= 1) else "normal"
                if weight == "bold":
                    col = "#d62728"
                ax.text(k - 0.05, i + 0.30, f"{val:.1f}", ha="center", va="bottom", fontsize=10, color=col, weight=weight, zorder=5)
            ax.text(k, -0.62, f"$k={k}$", ha="center", fontsize=11, color="0.3")
        # trajectory
        for k in range(max(lo, 0), min(t, T)):
            ax.annotate("", xy=(k + 1 - 0.16, traj[k + 1]), xytext=(k + 0.16, traj[k]),
                        arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.6, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=6)
        if t < T and ph >= 0:
            f_ = sfrac if ph == 0 else 1.0
            x0_, y0_ = t + 0.16, traj[t]; x1_, y1_ = t + 1 - 0.16, traj[t + 1]
            ax.annotate("", xy=(x0_ + f_ * (x1_ - x0_), y0_ + f_ * (y1_ - y0_)), xytext=(x0_, y0_),
                        arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.6, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=6)
        # info line
        if ph == -1 and t == 0:
            info.set_text(r"$t=0$: initial estimates $Q_0(i,u)=0$, so $J_0(i)=0$ for every stock $i$")
        elif ph == -1:
            fmt = lambda v: "(" + ",\\ ".join(f"{x:.1f}" for x in v) + ")"
            info.set_text(f"after {T} steps: $J_{{{T}}}={fmt(Jt[T])}$, on its way from $0$ to $J^\\star={fmt(Jstar)}$\n"
                          f"(a longer simulation of 200 000 steps gives ${fmt(Jlong)}$)")
        else:
            st = steps[t]
            how = "explore" if st["explore"] else "greedy"
            txt = (f"$t={t}$:  stock $x_t={st['x']}$, order $u_t={st['u']}$ ({how}), demand $d_t={st['d']}$"
                   f"  $\\to\\ x_{{t+1}}={st['xn']}$,  cost $g={st['cost']:.1f}$")
            if ph >= 1:
                txt += (f"\n$Q({st['x']},{st['u']})\\leftarrow(1-\\gamma)\\,Q+\\gamma\\,(g+\\alpha\\min_v Q({st['xn']},v))$"
                        f"$:\\ {st['old']:.1f}\\to {st['new']:.1f}$  ($\\gamma={st['gam']:.2f}$),"
                        f"  so $J({st['x']})$: {Jt[t][st['x']]:.1f} $\\to$ {Jt[t+1][st['x']]:.1f}")
            info.set_text(txt)
        return []

    if os.environ.get("PREVIEW"):
        for fr in [int(x) for x in os.environ["PREVIEW"].split(",")]:
            draw(fr); fig.savefig(f"prev_ql_{fr}.png")
        print(len(plan), "frames")
        return
    anim = animation.FuncAnimation(fig, draw, frames=len(plan), blit=False)
    save(anim, "ql_discounted_inventory.mp4")
    plt.close(fig)


# =========================================================================
# 5. Q-learning on the finite-horizon inventory problem (h = 7)
# =========================================================================
QLF = dict(h=7, eps=0.3, seed=0, E_show=5, checkpoints=(5, 50, 500, 5_000, 50_000, 500_000))

def qlearning_inventory_fh(E, h=7, eps=0.3, seed=0, record_steps=0, checkpoints=()):
    """Finite-horizon Q-learning, E episodes of h stages, initial stock uniform."""
    N, acts, g, P = inventory_model()
    pd = np.array([0.1, 0.4, 0.3, 0.2]); gh = -4.8 * np.arange(N + 1)
    rng = np.random.default_rng(seed)
    Q = np.full((h, N + 1, N + 1), np.nan)
    for i in range(N + 1):
        Q[:, i, acts[i]] = 0.0
    cnt = np.zeros_like(Q)
    steps, snaps, Qs = [], {}, [Q.copy()]
    t = 0
    for e in range(E):
        x = int(rng.integers(N + 1))
        for k in range(h):
            best = np.flatnonzero(Q[k, x] == np.nanmin(Q[k, x])); greedy = int(rng.choice(best))
            explore = rng.random() < eps
            u = int(rng.choice(acts[x])) if explore else greedy
            d = int(rng.choice(4, p=pd)); xn = max(x + u - d, 0)
            cost = 0.2 * x + (5 * u + (0.5 if u > 0 else 0)) - 10 * min(x + u, d)
            cnt[k, x, u] += 1; gam = 1 / cnt[k, x, u] ** 0.6
            nxt = gh[xn] if k == h - 1 else np.nanmin(Q[k + 1, xn])
            old = Q[k, x, u]; Q[k, x, u] = (1 - gam) * old + gam * (cost + nxt)
            if t < record_steps:
                steps.append(dict(e=e, k=k, x=x, u=u, d=d, xn=xn, cost=cost, gam=gam, old=old, new=Q[k, x, u],
                                  explore=explore and u != greedy))
                Qs.append(Q.copy())
            t += 1; x = xn
        if e + 1 in checkpoints:
            snaps[e + 1] = Q.copy()
    return Qs, steps, snaps, acts, gh



def inventory_fh_exact(h):
    N, acts, g, P = inventory_model(); gh = -4.8 * np.arange(N + 1)
    J = np.zeros((h + 1, N + 1)); J[h] = gh
    ties = [[None] * (N + 1) for _ in range(h)]
    for k in range(h - 1, -1, -1):
        for i in range(N + 1):
            q = np.array([g[i, u] + P[i, u] @ J[k + 1] for u in acts[i]])
            J[k, i] = q.min(); ties[k][i] = [acts[i][j] for j in np.flatnonzero(q < q.min() + 1e-6)]
    return J, ties


def anim_qlearning_fh():
    h, Es, CK = QLF["h"], QLF["E_show"], QLF["checkpoints"]
    T = Es * h
    Qs, steps, snaps, acts, gh = qlearning_inventory_fh(CK[-1], h, QLF["eps"], QLF["seed"], record_steps=T, checkpoints=CK)
    N = 4
    Jex, ties = inventory_fh_exact(h)
    def JM(Q):
        return np.nanmin(Q, 2), np.nanargmin(np.where(np.isnan(Q), np.inf, Q), 2)
    _, _, g_, P_ = inventory_model()
    Qx = np.full((h, N + 1, N + 1), np.nan)            # exact Q-factors
    for k in range(h):
        for i in range(N + 1):
            for u in acts[i]:
                Qx[k, i, u] = g_[i, u] + P_[i, u] @ Jex[k + 1]
    def loss(M):                                      # how much worse the greedy order is than the best, worst node
        return max(Qx[k, i, M[k, i]] - Jex[k, i] for k in range(h) for i in range(N + 1))
    for e, Q in snaps.items():
        J_, M_ = JM(Q)
        print("finite horizon: after %6d episodes max|J-J*| = %.2f, greedy-order loss %.2f" % (e, np.abs(J_ - Jex[:h]).max(), loss(M_)))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.955, "Q-learning, finite horizon: inventory control", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, r"same model, $h=7$ stages, no discount, terminal cost $g_7(i)=-4.8\,i$ (salvage);  each episode starts"
             r" from a random stock;  $\epsilon=0.3$,  $Q_0=0$,  $\gamma=1/n(k,i,u)^{0.6}$", fontsize=12, color="0.25")
    ax = fig.add_axes([0.03, 0.27, 0.94, 0.60])
    info = fig.text(0.04, 0.165, "", fontsize=13.5)
    fig.text(0.04, 0.035,
             r"Above each circle: $J(k,i)=\min_u Q(k,i,u)$ (last column: the known terminal cost).  Grey numbers and arrows:"
             r" greedy order $\mu_k(i)$ and the stocks" "\n"
             r"it can lead to.  Red: the current episode (pink: the previous one) -- only $Q(k,x_k,u_k)$ is updated,"
             r" so only the value at the visited node changes.", fontsize=12)

    # plan entries: ("init",), ("step", t, phase, frac), ("reset", e, frac), ("hold", t), ("ff", pos)
    plan = [("hold", 0)] * 40
    for t in range(T):
        e, k = divmod(t, h)
        if k == 0 and e > 0:
            plan += [("reset", t, (j + 1) / 10) for j in range(10)] + [("hold", t)] * 6
        slow = e == 0
        na, nu = (8, 8) if slow else (3, 3)
        plan += [("step", t, 0, (j + 1) / na) for j in range(na)]
        plan += [("step", t, 1, (j + 1) / nu) for j in range(nu)] + [("step", t, 1, 1.0)] * (6 if slow else 2)
    plan += [("hold", T)] * 50
    for c_ in range(1, len(CK)):
        plan += [("ff", c_ - 1 + (j + 1) / 10) for j in range(10)] + [("ff", float(c_))] * 34
    plan += [("ff", float(len(CK) - 1))] * 30

    def arrows_and_nodes(J, M, highlight=None, show_exact=False, traj=None, traj_old=None, partial=None):
        ax.cla(); ax.axis("off")
        ax.set_xlim(-0.75, h + 0.75); ax.set_ylim(-1.05, N + 0.75)
        for k in range(h + 1):
            for i in range(N + 1):
                if k < h:
                    for j in sorted({max(i + M[k, i] - d, 0) for d in range(4)}):
                        ax.annotate("", xy=(k + 1 - 0.13, j), xytext=(k + 0.13, i),
                                    arrowprops=dict(arrowstyle="-|>", color="0.72", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=8))
                    ax.text(k + 0.17, i + 0.17, f"{M[k, i]}", fontsize=9.5, color="0.5")
                on = traj is not None and k < len(traj) and traj[k] == i
                ax.scatter([k], [i], s=520, facecolor="#fde0dd" if (highlight and highlight[:2] == (k, i)) else "white",
                           edgecolor="#d62728" if on else "black", lw=2.2 if on else 1.2, zorder=3)
                ax.text(k, i, f"{i}", ha="center", va="center", fontsize=11.5, zorder=4)
                v = (gh[i] if k == h else J[k, i]) + 0.0
                col, wt = ("#1f4e9e" if k == h else "black"), "normal"
                if highlight and highlight[:2] == (k, i):
                    v, col, wt = highlight[2], "#d62728", "bold"
                xv = k - 0.17 if (show_exact and k < h) else k - 0.05
                ax.text(xv, i + 0.30, f"{v + 0.0:.1f}", ha="center", va="bottom", fontsize=10, color=col, weight=wt, zorder=5)
                if show_exact and k < h:
                    ax.text(k + 0.06, i + 0.30, f"({Jex[k, i]:.1f})", ha="left", va="bottom", fontsize=9, color="#2ca02c", zorder=5)
            ax.text(k, -0.72, f"$k={k}$", ha="center", fontsize=11, color="0.3")
        for tr, colr, lw in ((traj_old, "#f4a6a0", 2.0), (traj, "#d62728", 2.6)):
            if tr is None:
                continue
            for k in range(len(tr) - 1):
                ax.annotate("", xy=(k + 1 - 0.16, tr[k + 1]), xytext=(k + 0.16, tr[k]),
                            arrowprops=dict(arrowstyle="-|>", color=colr, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=6)
        if partial is not None:
            (k0, i0, i1, f_) = partial
            x0_, y0_, x1_, y1_ = k0 + 0.16, i0, k0 + 1 - 0.16, i1
            ax.annotate("", xy=(x0_ + f_ * (x1_ - x0_), y0_ + f_ * (y1_ - y0_)), xytext=(x0_, y0_),
                        arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=2.6, shrinkA=0, shrinkB=0, mutation_scale=14), zorder=6)

    def episode_traj(e, upto_k):           # stocks x_0..x_upto_k of episode e
        st = steps[e * h:(e + 1) * h]
        return [st[0]["x"]] + [s_["xn"] for s_ in st[:upto_k]]

    def draw(fr):
        item = plan[fr]
        if item[0] == "ff":
            pos = item[1]; a_ = int(np.floor(pos)); b_ = min(a_ + 1, len(CK) - 1); f_ = pos - a_
            Ja, _ = JM(snaps[CK[a_]]); Jb, _ = JM(snaps[CK[b_]])
            n_ = CK[a_] if f_ < 0.5 else CK[b_]
            Jn, Mn = JM(snaps[n_])
            arrows_and_nodes(Ja * (1 - f_) + Jb * f_, Mn, show_exact=True)
            ax.text(h / 2, -1.02, "fast-forward: after " + f"{n_:,}".replace(",", "\u2009") + " episodes   (green: exact values from dynamic programming)",
                    ha="center", fontsize=12.5, color="#d62728", weight="bold")
            info.set_text(f"after {n_:,} episodes:".replace(",", "\u2009")
                          + f"  $\\max_{{k,i}}|J(k,i)-J^\\star_k(i)|={np.abs(Jn - Jex[:h]).max():.2f}$;"
                          + f"  the greedy order is at most {loss(Mn):.2f} worse than the best one at any node\n"
                          + "(at stocks 0, 1, 2 two orders are almost equally good, so the greedy order settles last)")
            return []
        if item[0] == "hold":
            t = item[1]
            Q = Qs[t]; J, M = JM(Q)
            if t == 0:
                arrows_and_nodes(J, M, traj=[steps[0]["x"]])
                info.set_text(f"$Q_0=0$, so $J(k,i)=0$ at every stage $k<7$.  Episode 1 starts from stock $x_0={steps[0]['x']}$")
            else:
                e = (t - 1) // h
                arrows_and_nodes(J, M, traj=episode_traj(e, h))
                info.set_text(f"after {Es} episodes ({T} updates) only a handful of the $7\\times5$ values have moved;"
                              " the fast-forward below shows the rest")
            return []
        if item[0] == "reset":
            t, f_ = item[1], item[2]; e = t // h
            J, M = JM(Qs[t])
            arrows_and_nodes(J, M, traj=[steps[t]["x"]] if f_ > 0.5 else None, traj_old=episode_traj(e - 1, h))
            info.set_text(f"episode {e} ends at $k=7$;  episode {e + 1} starts at $k=0$ from a random stock $x_0={steps[t]['x']}$")
            return []
        _, t, ph, f_ = item
        st = steps[t]; e, k = divmod(t, h)
        J, M = JM(Qs[t])
        J1, M1 = JM(Qs[t + 1])
        tr = episode_traj(e, k)
        old_tr = episode_traj(e - 1, h) if e > 0 else None
        if ph == 0:
            arrows_and_nodes(J, M, traj=tr, traj_old=old_tr, highlight=None, partial=(k, st["x"], st["xn"], f_))
        else:
            v = J[k, st["x"]] + f_ * (J1[k, st["x"]] - J[k, st["x"]])
            arrows_and_nodes(J1, M1, traj=tr + [st["xn"]], traj_old=old_tr, highlight=(k, st["x"], v))
        how = "explore" if st["explore"] else "greedy"
        nxt = (r"g_7(%d)" % st["xn"]) if k == h - 1 else (r"\min_v Q(%d,%d,v)" % (k + 1, st["xn"]))
        txt = (f"episode {e + 1}, stage $k={k}$:  stock {st['x']}, order {st['u']} ({how}), demand {st['d']}"
               f"  $\\to$  stock {st['xn']},  cost $g={st['cost']:.1f}$")
        if ph == 1:
            txt += (f"\n$Q({k},{st['x']},{st['u']})\\leftarrow(1-\\gamma)\\,Q+\\gamma\\,(g+{nxt})$"
                    f"$:\\ {st['old']:.1f}\\to {st['new']:.1f}$  ($\\gamma={st['gam']:.2f}$),"
                    f"  so $J({k},{st['x']})$: {J[k, st['x']]:.1f} $\\to$ {J1[k, st['x']]:.1f}")
        info.set_text(txt)
        return []

    if os.environ.get("PREVIEW"):
        for fr in [int(x) for x in os.environ["PREVIEW"].split(",")]:
            draw(fr); fig.savefig(f"prev_qlf_{fr}.png")
        print(len(plan), "frames")
        return
    anim = animation.FuncAnimation(fig, draw, frames=len(plan), blit=False)
    save(anim, "ql_finite_horizon_inventory.mp4")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["inventory", "maze", "asset", "still", "qlearning", "qlearning_fh"]
    for w in which:
        {"inventory": anim_inventory, "maze": anim_maze, "asset": lambda: anim_asset(), "still": still_maze, "qlearning": anim_qlearning, "qlearning_fh": anim_qlearning_fh}.get(w, lambda: print("skip", w))()
