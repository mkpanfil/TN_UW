import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import rcParams
from matplotlib.pyplot import figure
import matplotlib.patches as mpatches
fontsize_all=14
matplotlib.use("pgf")
matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    'font.family': 'serif',
    'text.usetex': True,
    'pgf.rcfonts': False,
})
font = {'size'   : fontsize_all}
rcParams['text.usetex'] = True
plt.rc('text', usetex=True)
prop_cycle = plt.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']
matplotlib.rc('font', **font)

colors = [
    "#00004f",  # dark blue
    "#2060ff",  # blue
    "#20c0ff",  # cyan
    "#a0ff80",  # green
    "#ffff00",  # yellow
    "#ff8000",  # orange
    "#800000"   # dark red
]

cmap = ListedColormap(colors)
cmap= "viridis"

#DeltaR=0.8
DeltaL=0.5
DeltaR_list=[0.5]
N=48

for DeltaR in DeltaR_list:
    # load CSV
    data = np.loadtxt("Entanglement_entropy_ent_N_"+str(N)+"_DeltaL0_"+str(DeltaL)+"_DeltaR0_"+str(DeltaR)+"_OBC_stot.csv", delimiter=",")

    t = data[:, 0]
    rho = data[:, 1:]

    #t=t[0:400]
    #rho=


    # avoid division by zero
    eps = 1e-14
    rho0 = rho[0, :] + eps

    # normalize
    rho_norm = rho / rho0

    # plot
    plt.imshow(
        rho_norm,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        extent=[0, rho.shape[1] - 1, t.min(), t.max()]
       
    )
    #        
#vmin=0.8, vmax=2
    #plt.xlim(47, 95)
    plt.xlabel("site")
    plt.ylabel(r"$t$")
    plt.colorbar(label=r"$S_{vN}(t)/S_{vN}(t_0)$")
    plt.title(r'$\Delta_L=$'+str(DeltaL)+r"$\quad\Delta_R=$"+str(DeltaR))

    def velocity(delta2):
        return (np.pi/2)*(1-delta2**2)**0.5/np.arccos(delta2)

    plt.plot(velocity(DeltaR)*t+N//2-1,t,color="red",lw=1,label=r'$\Delta_R=$'+str(DeltaR),ls="dashed")
    plt.plot(-velocity(DeltaL)*t+N//2-1,t,color="orange",lw=1,label=r'$\Delta_L=$'+str(DeltaL),ls="dashed")

    plt.legend(loc='lower right')
    plt.xlim(0,rho.shape[1]-1)
    plt.tight_layout()
    plt.savefig("Density_plot_DeltaL0_"+str(DeltaL)+"_DeltaR0_"+str(DeltaR)+".pdf")
    plt.savefig("Density_plot_DeltaL0_"+str(DeltaL)+"_DeltaR0_"+str(DeltaR)+".png", dpi=200)
    
    plt.close("all")
