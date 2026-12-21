import sys,os,glob,types
sys.path.insert(0,'tools'); sys.dont_write_bytecode=True
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import plot_final as pf
O=sys.argv[1]
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.titlesize':8,'axes.linewidth':.6,'mathtext.fontset':'stix','text.color':'k','axes.labelcolor':'k','xtick.color':'k','ytick.color':'k','axes.edgecolor':'#888'})
BL,OR,GR,RD='#257de0','#f2a100','#8f98a6','#d8232a'
ev=pf.read_eval('figures/eval_all_models.csv'); ev.update(pf.read_eval('figures/eval_random.csv'))
# Fig 1: architecture
fig,ax=plt.subplots(figsize=(3.38,1.75)); ax.set(xlim=(-.6,100.6),ylim=(1,51)); ax.axis('off')
def box(x,y,w,h,t,c,tc='k'):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.5',fc=c,ec='#444',lw=.6)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7,color=tc,linespacing=1.15)
def ar(a,b): ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',lw=.8,color='#222',shrinkA=0,shrinkB=0,mutation_scale=7))
lb='#dce9fb'
box(0,29,25,20,'Game state\nfrom RAM\n48 values',lb); box(0,3,25,20,'Last 8 own\nactions\n208 values',lb)
box(31,15,17,22,'Last 4\ndecisions\nstacked:\n1,024',lb)
box(54,29,20,20,'Policy\n256 + 256\ntanh units',BL,'w'); box(54,3,20,20,'Value\n256 + 256\ntanh units',BL,'w')
box(80,29,20,20,'1 of 26\nactions','#ffe48a'); box(80,3,20,20,'Expected\nreturn\n(training)','#e6e9f0')
ar((25,39),(31,30)); ar((25,13),(31,22)); ar((48,30),(54,39)); ar((48,22),(54,13)); ar((74,39),(80,39)); ar((74,13),(80,13))
fig.subplots_adjust(0,0,1,1); fig.savefig(O+'/fig1_network.png',dpi=400); plt.close(fig)
# Fig 2: per opponent
runs=[('final_prio',BL,'Final + prio'),('final',OR,'Final'),('ppo_mlp',GR,'PPO-MLP (start model)')]
sets=pf.TRAIN+pf.HELD
order=sorted(sets,key=lambda o:-pf.per_seed(ev,'final_prio',[o]).mean())+['hard_guile']
fig,ax=plt.subplots(figsize=(3.38,3.7)); h=.27
for j,(r,c,l) in enumerate(runs):
    for i,o in enumerate(order):
        v=pf.per_seed(ev,r,[o]); y=i+(j-1)*h
        ax.barh(y,v.mean(),h*.9,color=c,label=l if i==0 else None)
        if len(v)>1: ax.scatter(v,[y]*len(v),s=3.5,color='k',lw=0,zorder=3)
for i,o in enumerate(order):
    x=pf.per_seed(ev,'random',[o]).mean(); ax.plot([x,x],[i-.42,i+.42],color=RD,lw=1.6,label='Random actions' if i==0 else None,zorder=4)
ax.axhline(len(order)-1.5,color='#888',lw=.6,ls=':')
ax.set_yticks(range(len(order)),[pf.NAMES.get(o,o.capitalize())+('*' if o in pf.HELD else '') for o in order]); ax.invert_yaxis(); ax.set_ylim(len(order)-.45,-.55)
ax.set(xlim=(0,1.02),xlabel='Win rate (share of rounds won)'); ax.grid(axis='x',color='#ddd',lw=.5); ax.set_axisbelow(True); ax.tick_params(length=0)
fig.legend(*ax.get_legend_handles_labels(),frameon=False,fontsize=7.5,ncols=2,loc='lower center',handlelength=1.4,columnspacing=1.5)
fig.subplots_adjust(.2,.2,.985,.99); fig.savefig(O+'/fig2_opponents.png',dpi=400); plt.close(fig)
# Fig 3: curves
fig,ax=plt.subplots(figsize=(3.38,1.95))
for r,c,l,ls in [('final_prio',BL,'Final + prio','-'),('final',OR,'Final','-'),('ppo_mlp_20M_lw','#444','PPO-MLP, 20M (basic inputs)','--')]:
    cs=[pf.curve(p) for d in('runs_final','runs_small') for p in sorted(glob.glob(f'{d}/{r}/seed*/progress.csv'))]
    g=np.linspace(max(c_[0][0] for c_ in cs),min(c_[0][-1] for c_ in cs),200); w=25
    ys=np.stack([np.interp(g,x,np.convolve(np.pad(y,(w-1,0),mode='edge'),np.ones(w)/w,'valid')) for x,y in cs])
    ax.fill_between(g,ys.min(0),ys.max(0),color=c,alpha=.18,lw=0); ax.plot(g,ys.mean(0),color=c,lw=1.3,ls=ls,label=l); print(r,len(cs),ys.mean(0)[[0,50,100,-1]].round(3))
ax.set(xlim=(0,20.3),xticks=[0,5,10,15,20],ylim=(0,1),xlabel='Training steps (millions)',ylabel='Training win rate'); ax.grid(axis='y',color='#ddd',lw=.5); ax.tick_params(length=2)
ax.legend(frameon=False,loc='lower right',fontsize=7.5); fig.tight_layout(pad=.3); fig.savefig(O+'/fig3_learning_curves.png',dpi=400)
