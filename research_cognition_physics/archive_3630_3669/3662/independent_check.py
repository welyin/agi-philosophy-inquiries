"""Finite strain-transmission fixture and held-out energy/flux/stress matrix elements."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def calc():
    n=32
    j=np.arange(n)
    eye=np.eye(n)
    next_site=np.roll(eye,-1,axis=0)
    d=next_site-eye
    ell=d.T@d
    alpha=lambda mode:4*math.sin(math.pi*mode/n)**2
    filt=eye+2*ell@(ell-alpha(4)*eye)@(ell-alpha(8)*eye)
    assert np.allclose(filt,filt.T)
    weights=[float(filt[0,idx%n]) for idx in range(-3,4)]
    assert abs(sum(weights)-1)<1e-12
    def mode_arrays(index):
        k=2*math.pi*index/n
        w=2*abs(math.sin(k/2))
        x=np.exp(1j*k*j)/math.sqrt(2*w*n)
        p=-1j*w*x
        er=d@x
        el=np.roll(er,1)
        return w,x,p,er,el
    def vertices(index,out):
        w,x,p,r,l=mode_arrays(index)
        v,y,s,h,g=mode_arrays(out)
        q=2*math.pi*(out-index)/n
        tag=np.exp(1j*q*j)
        kin=np.conj(s)*p
        potential=(np.conj(h)*r+np.conj(g)*l)/2
        rho=tag@(kin+potential)
        stress=tag@(kin+(np.conj(h)*l+np.conj(g)*r)/2)
        flux=(tag*np.exp(1j*q/2))@(
            -(np.conj(h)*(p+np.roll(p,-1))+(np.conj(s)+np.roll(np.conj(s),-1))*r)/2)
        b_shift=1+2*alpha(out-index)*(alpha(out-index)-alpha(4))*(alpha(out-index)-alpha(8))
        area_trace=2*(kin-potential)
        def act(F):
            return tag@(kin+potential+F@area_trace)
        h0,h1=act(eye),act(filt)
        np.testing.assert_allclose((v-w)*rho,2*math.sin(q/2)*flux,atol=4e-15)
        np.testing.assert_allclose((v-w)*flux,2*math.sin(q/2)*stress,atol=4e-15)
        cosine=np.sign(math.sin(math.pi*index/n)*math.sin(math.pi*out/n))*math.cos(q/2)
        expected=math.sqrt(w*v)*((1+cosine)/2+b_shift*(1-cosine))
        np.testing.assert_allclose(h1,expected,atol=1e-14)
        return dict(initial=index,final=out,frequency=v-w,q_mode=out-index,
                    b_effective=b_shift,rho=rho.real,flux=flux.real,axial_stress=stress.real,
                    coupling_local=h0.real,coupling_extended=h1.real)
    def lines(mode,F,amp):
        k=2*math.pi*mode/n
        phi=amp*np.cos(2*k*j)
        area=F@(-2*phi)
        S=np.exp((phi-area)/2)
        stiff=.5*(d.T@(np.exp(phi+area)[:,None]*d)
                    + (eye-next_site.T).T@(np.exp(phi+area)[:,None]*(eye-next_site.T)))
        vals,vec=np.linalg.eigh(S[:,None]*stiff*S[None,:])
        vals=np.maximum(vals,0)
        out=[]
        for f in (np.cos(k*j),np.sin(k*j)):
            idx=np.argmax(abs(f@(S[:,None]*vec)))
            out.append(math.sqrt(vals[idx]))
        return out
    phi=.001
    static=[]
    for mode in (2,4,3):
        v=vertices(-mode,mode)
        result=dict(mode=mode,vertex=v)
        for label,F in (("local",eye),("extended",filt)):
            up,down=lines(mode,F,phi),lines(mode,F,-phi)
            result[label]=dict(even_odd_lines=up,
                               signed_gap=up[0]-up[1],
                               centered_slope=(up[0]-up[1]-down[0]+down[1])/(2*phi))
            assert abs(result[label]["centered_slope"]-v["coupling_"+label])<2e-5
        static.append(result)
    eps,T=1.e-4,40.
    forward=vertices(2,8)
    for label in ("local","extended"):
        forward["leading_target_population_"+label]=(eps*T*forward["coupling_"+label]/2)**2
    return dict(N=n,mechanical_stencil=weights,absolute_stroke_gain_bound=sum(abs(x) for x in weights),
                static_probe=phi,static=static,traveling_probe_amplitude=eps,
                traveling_probe_time=T,forward=forward)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    path=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("3662 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
