"""Two physical periodic momentum shares at fixed integer, and independent stress via the eigenstate."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
ref=importlib.util.spec_from_file_location("old_independent", HERE.parent/"2941"/"independent_check.py")
old=importlib.util.module_from_spec(ref)
ref.loader.exec_module(old)
tags,h=old.local_block(0.)
values,vec=np.linalg.eigh(h[1:,1:])
weights=np.abs(vec.T@h[1:,0])**2


def gradients(s,t):
    c,v=math.cos(t),math.sin(t)
    R=np.array([[c,-v,0],[v,c,0],[0,0,1]])
    F=R@np.diag([math.exp(s),math.exp(-s),1])@R.T
    dF=R@np.diag([math.exp(s),-math.exp(-s),0])@R.T
    gram=F.T@F
    di=np.linalg.norm(F,axis=0)
    di_s=np.sum(F*dF,axis=0)/di
    j=.1*np.exp(-2*(di-1))
    dot=gram[0,1]; cross=dot/(di[0]*di[1])
    dot_s=(dF.T@F+F.T@dF)[0,1]
    cross_s=dot_s/(di[0]*di[1])-cross*(di_s[0]/di[0]+di_s[1]/di[1])
    return j,-2*j*di_s,cross*cross,2*cross*cross_s


def calc(s,t,lam):
    j,dj,angle,dangle=gradients(s,t)
    n=np.arange(50)
    k=n*(2*math.pi/50)
    # A has n, B has (15-n,-ny,-nz); no continuum p=0 substitution for the odd total index.
    x=-2*(np.cos(k)+np.cos(2*math.pi*(15-n)/50))
    yz=-4*np.cos(k)
    eps=j[0]*x[:,None,None]+j[1]*yz[None,:,None]+j[2]*yz[None,None,:]
    derivative=dj[0]*x[:,None,None]+dj[1]*yz[None,:,None]+dj[2]*yz[None,None,:]
    bottom=eps.min()
    def equation(E):
        vertex=np.sum(weights/(E-values-lam*angle))
        return 1/vertex-np.mean(1/(E-eps))
    lo,hi=bottom-1.,bottom-1e-13
    assert equation(lo)<0<equation(hi)
    for _ in range(57):
        mid=(lo+hi)/2
        if equation(mid)>0:hi=mid
        else:lo=mid
    E=(lo+hi)/2
    sigma=np.sum(weights/(E-values-lam*angle))
    in_norm=np.sum(weights/(E-values-lam*angle)**2)/sigma**2
    outside=1/(E-eps)**2
    norm=outside.mean()+in_norm
    p=in_norm/norm
    dE=np.mean(derivative*outside)/norm+lam*dangle*p
    return dict(pair=E,free=float(bottom),excess=E-bottom,p_closed=float(p),
                excess_slope=float(dE-derivative.ravel()[eps.argmin()]),angle=float(angle))


def calculate():
    outputs={}
    for label,t in (("axial",0),("30deg",math.pi/6),("45deg",math.pi/4),("22p5deg",math.pi/8)):
        run={}
        strain=.05 if label=="22p5deg" else .08
        for s in (-strain,0,strain):
            v=calc(s,t,0); competitor=calc(s,t,1.5)
            gap=competitor['pair']-v['pair']
            z=1.5*v['angle']
            lower=z*competitor['p_closed']; upper=z*v['p_closed']
            assert lower-3e-13<=gap<=upper+3e-13
            step=2e-5
            slope=(calc(s+step,t,0)['excess']-calc(s-step,t,0)['excess'])/(2*step)
            assert abs(v['excess_slope']-slope)<2e-8
            run[str(s)]=dict(base=v,competitor=competitor,concavity_gap=[lower,float(gap),upper])
        outputs[label]=run
    assert abs(outputs['45deg']['0']['base']['excess_slope'])<1e-13
    return outputs


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):check(i,j)
    else:
        assert math.isclose(a,b,abs_tol=5e-12,rel_tol=1e-10),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--write",action="store_true")
    args=cli.parse_args(); path=HERE/"independent_results.json"; data=calculate()
    if args.write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        check(data,json.loads(path.read_bytes()))
        print("2947 two independent momentum shares, stress, finite excess, and concavity verified")
