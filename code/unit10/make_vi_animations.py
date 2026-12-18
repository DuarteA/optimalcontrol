"""Animations of value iteration for the Unit 10 notes.

    python make_vi_animations.py            # all three
    python make_vi_animations.py inventory  # one of: inventory, maze, asset

Writes, into ../../lectures/figures/lecture10/ (override with OUTDIR=...):
  vi_discounted_inventory.mp4  discounted value iteration, inventory control
  vi_shortest_path_maze.mp4    shortest-path value iteration, robot in a maze
  vi_asset_selling.mp4         value iteration for the asset selling problem
  vi_maze_k40.png              still of the maze after 40 iterations (Unit 10 slides)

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


if __name__ == "__main__":
    which = sys.argv[1:] or ["inventory", "maze", "asset", "still"]
    for w in which:
        {"inventory": anim_inventory, "maze": anim_maze, "asset": lambda: anim_asset(), "still": still_maze}.get(w, lambda: print("skip", w))()
