"""Test the threat head of runs_small/lstm_aux/seed0 on fresh matches. Usage: auc.py <sf_agent dir> <out.npz> <rounds>"""
import os,sys
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
root,out,R=sys.argv[1],sys.argv[2],int(sys.argv[3])
ALL="ryu honda chunli zangief guile ken vega sagat bison blanka dhalsim balrog".split()
def one(o):
    sys.path.insert(0,root); os.chdir(root); sys.dont_write_bytecode=True
    import numpy as np, torch as th; th.set_num_threads(1)
    from sf.agent import load_model; from sf.config import load_config; from sf.envs import make_vec_env
    from sf.algos.aux_recurrent_ppo import threat_labels
    d='runs_small/lstm_aux/seed0'; cfg=load_config(d+'/config.yaml'); cfg['env']['retro']['state_paths']=[f'states/ryu_vs_{o}.state']
    v=make_vec_env(cfg['env'],1,start_rank=500+ALL.index(o)); m=load_model(d+'/model.zip',cfg['algo']); th.manual_seed(500+ALL.index(o))
    obs=v.reset(); st=None; start=np.ones(1,bool); s=[];hit=[];done=[];won=n=0
    while n<R or not start[0]:                       # finish the last match, so that every label is complete
        a,st=m.predict(obs,state=st,episode_start=start,deterministic=False)
        with th.no_grad(): s.append(float(m.policy.aux_head(th.as_tensor(st[0][-1])).item()))
        obs,_,dn,inf=v.step(a); start=dn; hit.append(float(inf[0]['hp_lost'])); done.append(float(dn[0]))
        if inf[0]['round_done']: n+=1; won+=bool(inf[0]['round_won'])
    v.close(); y,mask=threat_labels(np.array(hit)[:,None],np.array(done)[:,None],8)
    return o,np.array(s),y[:,0],mask[:,0],won,n
if __name__=='__main__':
    import numpy as np
    d={}
    with ProcessPoolExecutor(8) as ex:
        for o,s,y,k,w,n in ex.map(one,ALL):
            d[o+'_s'],d[o+'_y']=s[k>0],y[k>0]; print(o,len(s),int((k==0).sum()),round(y.mean(),3),w,n,flush=True)
    np.savez(out,**d)
