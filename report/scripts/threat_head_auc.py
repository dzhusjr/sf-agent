import sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S,O=sys.argv[1:3]; d=np.load(S+'/auc.npz'); names=[k[:-2] for k in d if k.endswith('_s')]
def roc(s,y):
    o=np.argsort(-s,kind='stable'); y=y[o]; s=s[o]; last=np.r_[np.diff(s)!=0,True]
    tp,fp=np.cumsum(y)[last],np.cumsum(1-y)[last]; return np.r_[0,fp/fp[-1]],np.r_[0,tp/tp[-1]],tp,fp
A=lambda s,y:np.trapezoid(*roc(s,y)[1::-1]) if hasattr(np,'trapezoid') else np.trapz(roc(s,y)[1],roc(s,y)[0])
T=names[:9];H=names[9:]
cat=lambda N:(np.concatenate([d[n+'_s'] for n in N]),np.concatenate([d[n+'_y'] for n in N]))
for l,N in(('train',T),('held',H),('all',names)):
    s,y=cat(N); f,t,tp,fp=roc(s,y); pr=tp/(tp+fp); ap=np.sum(np.diff(np.r_[0,tp/tp[-1]])*pr); p=1/(1+np.exp(-s)); r=y.mean()
    print(l,len(y),'pos',round(r,4),'AUC',round(A(s,y),3),'AP',round(ap,3),'BCE',round(-(y*np.log(p)+(1-y)*np.log(1-p)).mean(),4),'const',round(-(r*np.log(r)+(1-r)*np.log(1-r)),4))
    for th in(.5,.15,.2):
        q=p>th; TP=int((q&(y>0)).sum());FP=int((q&(y==0)).sum());FN=int((~q&(y>0)).sum());TN=int((~q&(y==0)).sum()); print('  th',th,'TP FP FN TN',TP,FP,FN,TN,'prec',round(TP/max(TP+FP,1),3),'rec',round(TP/(TP+FN),3),'acc',round((TP+TN)/len(y),3))
print({n:round(A(d[n+'_s'],d[n+'_y']),3) for n in names})
# block bootstrap (blocks of 100 consecutive decisions) for AUC
rng=np.random.default_rng(0)
for l,N in(('train',T),('held',H)):
    s,y=cat(N); B=len(y)//100; s=s[:B*100].reshape(B,100); y=y[:B*100].reshape(B,100); v=[]
    for _ in range(300): i=rng.integers(B,size=B); v.append(A(s[i].ravel(),y[i].ravel()))
    print(l,'CI',np.percentile(v,[2.5,97.5]).round(3))
plt.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.linewidth':.6,'axes.edgecolor':'#888'})
fig,ax=plt.subplots(figsize=(3.38,1.95))
for N,c,l in((T,'#257de0','Training opponents'),(H,'#d8232a','Held-out opponents')):
    s,y=cat(N); f,t,_,_=roc(s,y); ax.plot(f,t,color=c,lw=1.2,label=f'{l} (AUC {A(s,y):.2f})')
ax.plot([0,1],[0,1],color='#888',lw=.8,ls='--',label='Chance (AUC 0.50)'); ax.set(xlim=(0,1),ylim=(0,1),xlabel='False positive rate',ylabel='True positive rate'); ax.legend(frameon=False,loc='lower right',fontsize=7.5); ax.tick_params(length=2)
fig.tight_layout(pad=.3); fig.savefig(O+'/fig4_threat_roc.png',dpi=400)
