"""Copies of the certificate with changes; check.py itself is unchanged."""
import os, sys, json, shutil, subprocess, numpy as np
C='./certify/certificate/'; W='./review/attack/'
def run(tag,args=(),info=None,par=None,t=900):
    d=W+tag+'/'; os.makedirs(d,exist_ok=True); shutil.copy(C+'check.py',d)
    j=json.load(open(C+'certificate.json')); (info or (lambda j:None))(j); json.dump(j,open(d+'certificate.json','w'))
    p=dict(np.load(C+'parameters.npz')); (par or (lambda p:None))(p); np.savez(d+'parameters.npz',**p)
    r=subprocess.run([sys.executable,'-B','-W','ignore',d+'check.py',*args],capture_output=True,text=True,timeout=t)
    o=(r.stdout.strip().splitlines() or [''])[-1][:170]; e=(r.stderr.strip().splitlines() or [''])[-1][:200]
    print(f'{tag:34s} exit {r.returncode} PROVED={"PROVED" in r.stdout} | {o} | {e}',flush=True); os.remove(d+'parameters.npz')
def s(k,v): return lambda j:j['shift'].__setitem__(k,v)
def setp(k,f): return lambda p:p.__setitem__(k,f(p[k]))
def noise(k,i,x):
    def f(p): a=p[k].copy(); a.ravel()[i]+=int(x*2**48); p[k]=a
    return f
A=sys.argv[1]
if A=='quick':
    H=['L2_H']
    run('subset_L2_H',H)
    run('duplicate_L2_H',H*2)
    run('unknown_cluster',['L9'])
    run('shift_x1.1',H,s('L2_H',3.4e-7))
    run('shift_zero',H,s('L2_H',0.0)); run('shift_negative',H,s('L2_H',-1e-3)); run('shift_nan',H,s('L2_H',float('nan'))); run('shift_inf',H,s('L2_H',float('inf')))
    run('shift_tiny_1e-10',H,s('L2_H',1e-10))
    run('model_2D',[],lambda j:j.update(model='2D')); run('bits_47',H,lambda j:j.update(bits=47)); run('bits_2000',H,lambda j:j.update(bits=2000))
if A=='quick2':
    H=['L2_H']
    run('nan_operator',H,None,setp('WB',lambda a:np.where(np.arange(len(a))==5,np.nan,a.astype(float))))
    run('inf_operator',H,None,setp('MH2D',lambda a:np.where(np.arange(len(a))==9,np.inf,a.astype(float))))
    run('huge_operator_1e200',H,None,setp('MH2D',lambda a:np.where(np.arange(len(a))==9,1e200*2.0**48,a.astype(float))))
    run('V1_not_orthonormal',H,None,noise('V1',3,1e-6)); run('V2_zero',H,None,setp('V2',lambda a:0*a)); run('V_all_zero_but_vacuum',H,None,lambda p:p.update(V1=0*p['V1'],V2=0*p['V2']))
    run('short_array',H,None,setp('W6',lambda a:a[:-1])); run('O4R_sum_of_turns_violated',H,None,noise('O4R',2,1e-3))
    run('WB_scaled_2',H,None,setp('WB',lambda a:2*a)); run('MH3D_QQ_changed',H,None,noise('MH3D.QQ',0,-1e-2)); run('W6_noise_1e-4',H,None,noise('W6',4,1e-3))
if A=='L1':
    run('target_g0.63_h0.09',['L1'],lambda j:j.update(g='63/100',h='9/100'))
    run('g_plus_1e-5',['L1'],lambda j:j.update(g='62056/100000'))
    run('h_negative',['L1'],lambda j:j.update(h='-1773/20000'))
    run('cv0_plus_1e-3',['L1'],None,setp('cv0',lambda a:a+np.int64(2**38)))
if A=='L3': run('MH3D_QQ_changed_L3_3D',['L3_3D'],None,noise('MH3D.QQ',0,-1e-2))
