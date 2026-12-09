"""All labelled color sectors, force generators and two-position clamp overlaps."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
COLORS=np.array(list(itertools.product(range(3), repeat=3)),dtype=int)
RIGHT=np.array(list(itertools.product(range(2), repeat=3)),dtype=int)
K=RIGHT.sum(axis=1)
VOLUME=np.zeros(27)
for n,c in enumerate(COLORS):
    if len(set(c))==3:
        VOLUME[n]=(-1)**sum(c[i]>c[j] for i in range(3) for j in range(i+1,3))/math.sqrt(6)


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8-sig"))


def native(e,sign,g,time,cfg,extra=0):
    base=read("../2992/inputs.json")
    t=base["hopping"]+e*cfg["hopping_slope"]
    u=base["pair_separation_costs"][0]*(1+e*cfg["pair_cost_relative_slope"])
    f=e*(cfg["f_linear"]+e*cfg["f_quadratic"])
    df=cfg["f_linear"]+2*e*cfg["f_quadratic"]
    fixed=np.pi*np.array(base["common_transport_phases_in_pi"])
    transport=np.exp(1j*(fixed+sign*f*g))
    phase_slope=sign*df*g
    # Each 8x8 matrix acts in the physical station bases, with explicit oriented color-dependent off-diagonals.
    h=np.broadcast_to(np.diag(u*K*(3-K)),(27,8,8)).copy().astype(complex)
    dh=np.broadcast_to(np.diag(base["pair_separation_costs"][0]*cfg["pair_cost_relative_slope"]*K*(3-K)),
                       (27,8,8)).copy().astype(complex)
    for x,r in enumerate(RIGHT):
        for rail in range(3):
            if r[rail]:
                continue
            y=x+(1<<(2-rail))
            c=COLORS[:,rail]
            ep=sign*extra if y==7 else 0.
            link=transport[c]*np.exp(1j*ep*e)
            val=-t*link
            deriv=-(cfg["hopping_slope"]+1j*t*(phase_slope[c]+ep))*link
            h[:,y,x]=val
            h[:,x,y]=val.conj()
            dh[:,y,x]=deriv
            dh[:,x,y]=deriv.conj()
    energies,basis=np.linalg.eigh(h)
    adj=basis.conj().swapaxes(1,2)
    a=adj[:,:,0]
    states=(basis@(np.exp(-1j*energies*time)*a)[:,:,None])[:,:,0]
    half=(energies[:,:,None]-energies[:,None,:])*time/2
    integrated=-time*np.sinc(half/np.pi)*np.exp(1j*half)*(adj@dh@basis)
    jket=(integrated@a[:,:,None])[:,:,0]
    means=np.sum(a.conj()*jket,axis=1).real
    squares=np.sum(abs(jket)**2,axis=1)
    return states,means,squares


def pointer(e,step,sgn,g,t,cfg):
    lo=native(e-step,sgn,g,t,cfg)[0]
    hi=native(e+step,sgn,g,t,cfg)[0]
    by_count=np.array([np.sum((VOLUME**2)[:,None]*lo[:,K==k].conj()*hi[:,K==k]) for k in range(4)])
    return by_count


def volume_statistics(e,time,cfg):
    g=np.array(cfg["G"],float)
    full=VOLUME**2
    # Old partner labels the coherent superposition (|000>|0>+|111>|1>)/sqrt(2).
    partner=np.zeros(27)
    partner[[0,13]]=.5
    cases={}
    for extra in [0,cfg["rival_conditional_phase_slope"]]:
        plus,mu_plus,_=native(e,1,g,time,cfg,extra)
        minus,mu_minus,_=native(e,-1,g,time,cfg,extra)
        prob=full@np.abs(plus)**2
        p=np.dot(prob,K)/3
        delta=float(full@(mu_plus-mu_minus))
        dphi=-2*((cfg["f_linear"]+2*cfg["f_quadratic"]*e)*sum(g)+extra)
        residual=delta+p*dphi
        assert abs(residual-2*extra*(prob[7]-p))<3e-9
        endpoint=np.sum(full*plus[:,7]*minus[:,7].conj())/prob[7]
        assert abs(abs(endpoint)-1)<5e-12
        cases[str(extra)]=dict(delta_impulse=delta,mean_per_rail=p,all_right=prob[7],
                               signed_volume_slope=dphi,dictionary_residual=residual,
                               unknown_color_reference_delta=float(partner@(mu_plus-mu_minus)))
    return cases


def traceless(e,time,cfg):
    full=VOLUME**2
    rows={}
    for name,g in [("scalar_reference",np.zeros(3)),("balanced",np.array([1.,0.,-1.])),
                   ("asymmetric",np.array([1.,1.,-2.]))]:
        out,mu,squares=native(e,1,g,time,cfg)
        _,mu_rev,_=native(e,-1,g,time,cfg)
        p_by_count=[float(np.sum((full[:,None]*np.abs(out)**2)[:,K==k])) for k in range(4)]
        mean=float(full@mu)
        assert abs(mean-float(full@mu_rev))<1e-9
        variance=float(full@squares)-mean**2
        pointers={}
        for half in [cfg["pointer_half_separation"],.25]:
            a=pointer(e,half,1,g,time,cfg)
            b=pointer(e,half,-1,g,time,cfg)
            blank=pointer(e,half,1,np.zeros(3),time,cfg)
            angle=2*half*(cfg["f_linear"]+2*e*cfg["f_quadratic"])
            tr=np.mean(np.exp(1j*angle*g))
            assert np.allclose(a,blank*np.array([1,tr,tr.conjugate(),1]),atol=1e-11)
            record=lambda z: [float(z.real),float(z.imag)]
            pointers[str(half)]=dict(overlap=record(sum(a)),difference_from_no_color=record(sum(a-blank)),
                                     reverse_difference=record(sum(a-b)))
        rows[name]=dict(variance=variance, position_count_probabilities=p_by_count,
                        signed_force_difference=float(full@(mu-mu_rev)),pointers=pointers)
        excess=(cfg["f_linear"]+2*e*cfg["f_quadratic"])**2*sum(p_by_count[1:3])*np.mean(g*g)
        assert abs(variance-rows["scalar_reference"]["variance"]-excess)<4e-9
        rows[name]["variance_above_scalar_reference"]=float(excess)
    return rows


def compute():
    cfg=read("inputs.json")
    base=read("../2992/inputs.json")
    u,t=base["pair_separation_costs"][0],base["hopping"]
    # Locate the lower pair in the exact static eight-position spectrum independently of returned rates.
    h=np.diag(u*K*(3-K)).astype(float)
    for j in range(8):
        for k in [1,2,4]:
            h[j,j^k]=-t
    evals=np.linalg.eigvalsh(h)
    period=math.pi/(evals[1]-evals[0])
    result={}
    for j,(e,fraction) in enumerate(cfg["windows"]):
        time=period*fraction
        result[str(j)]=dict(e=e,time=time,all_colors=volume_statistics(e,time,cfg),trace_zero=traceless(e,time,cfg))
    return result


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=3e-9,rel_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=compute()
    file=HERE/"independent_results.json"
    if args.write:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    elif not same(result,json.loads(file.read_text(encoding="utf8"))):
        raise SystemExit("Independent persistent values differ")
    else:
        print("2993 full color force, endpoints, partial transfers, partner and finite coherent clamp checked.")
