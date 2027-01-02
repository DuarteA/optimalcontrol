"""Figure and numbers for the Unit 9 slide "Example: swing up and stay up".
Writes ../../lectures/figures/lecture9/shooting_unstable.png and hold_numbers.json."""
import json, time, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import shooting_unstable as SU
tau=0.1; OUT={}
res={}
for T in (6,8,10,12,14):
    h=int(10*T); t=time.time()
    a=SU.single_shooting_hold(np.zeros(2),h,tau); b=SU.multiple_shooting_hold(np.zeros(2),h,int(T),tau)
    res[T]=(a,b)
    OUT[T]=dict(ss_cost=a["cost"],ss_cond=a["cond"],ss_maxsens=a["max_sens"],ms_cost=b["cost"],ms_cond=b["cond"],ms_maxdef=b["max_defect"],ss_xh=list(a["xs"][-1]))
    print(T, OUT[T], "%.0fs"%(time.time()-t), flush=True)
json.dump(OUT,open("hold_numbers.json","w"),indent=1,default=float)
a,b=res[14]; t=np.arange(141)*tau
fig,ax=plt.subplots(1,3,figsize=(13,3.6))
ax[0].plot(t,a["xs"][:,0],color="tab:red",lw=2,label="single shooting")
ax[0].plot(t,b["xs"][:,0],color="tab:blue",lw=2,label="multiple shooting, $S=14$")
ax[0].axhline(np.pi,color="k",ls="--",lw=1); ax[0].set_xlabel("time [s]"); ax[0].set_ylabel(r"angle $\theta$ [rad]")
ax[0].set_title(r"swing up and stay up, $T=14$ s",fontsize=11); ax[0].legend(fontsize=9,loc="lower right")
ax[1].semilogy(a["hist"],color="tab:red",lw=2,label="single shooting"); ax[1].semilogy(b["hist"],color="tab:blue",lw=2,label="multiple shooting")
ax[1].set_xlabel("Levenberg-Marquardt iteration"); ax[1].set_ylabel("objective"); ax[1].set_title(r"convergence, $T=14$ s",fontsize=11); ax[1].legend(fontsize=9)
Ts=sorted(res); ax[2].semilogy(Ts,[res[T][0]["cond"] for T in Ts],"o-",color="tab:red",lw=2,label=r"single shooting, $\partial x_h/\partial u$")
ax[2].semilogy(Ts,[res[T][1]["cond"] for T in Ts],"s-",color="tab:blue",lw=2,label="multiple shooting, worst segment")
ax[2].set_xlabel("horizon $T$ [s]"); ax[2].set_ylabel("condition number"); ax[2].set_title("conditioning at the solution",fontsize=11); ax[2].legend(fontsize=9)
for x in ax: x.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("../../lectures/figures/lecture9/shooting_unstable.png",dpi=150)
