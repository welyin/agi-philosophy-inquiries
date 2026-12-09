"""Antiperiodic real-site ring: Bragg gaps, local addition weights and isolation bound."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np


DIR=Path(__file__).resolve().parent


def ring(length,theta,m):
    shift=np.roll(np.eye(length),1,axis=0)
    shift[0,-1]=-1.
    third=np.linalg.matrix_power(shift,3)
    return (-1j*math.cos(theta)*(shift-shift.T)+1j*math.sin(theta)*(third-third.T)
            +m*np.diag((-1.)**np.arange(length)))


def matrix(h,d,t,amp,shape,eta):
    clocks=1+eta*t*shape
    s=np.sqrt(clocks)
    shifted=s[:,None]*h*s[None,:]
    pairing=np.diag(clocks*(d+eta*amp*shape))
    return np.block([[shifted,pairing],[pairing,-shifted]])


def run_block(length,theta,m,d,t,amp,eta):
    shape=np.cos(2*math.pi*np.arange(length)/length)
    h=ring(length,theta,m)
    zero=matrix(h,d,t,amp,shape,0.)
    w,u=np.linalg.eigh(zero)
    f=2*(math.cos(theta)*math.sin(math.pi/length)-math.sin(theta)*math.sin(3*math.pi/length))
    base=math.sqrt(f*f+m*m+d*d)
    selected=np.flatnonzero(abs(w-base)<2e-12)
    assert len(selected)==4
    isolation=min(abs(np.delete(w-base,selected)))
    perturb=.5*t*(shape[:,None]+shape[None,:])*h
    pair=np.diag((amp+t*d)*shape)
    v1=np.block([[perturb,pair],[pair,-perturb]])
    sub=u[:,selected]
    pfirst=np.linalg.eigvalsh(sub.conj().T@v1@sub)
    predicted=pfirst[-1]-pfirst[0]
    M=math.hypot(m,d)
    formula=math.hypot(t*M+amp*d/M,amp*m*f/(M*base))
    assert abs(predicted/formula-1)<1e-11
    pos=matrix(h,d,t,amp,shape,eta)
    val,vec=np.linalg.eigh(pos)
    target=np.sort(np.argsort(abs(val-base))[:4])
    assert np.all(np.diff(target)==1)
    levels=val[target]
    measured=(levels[2:].mean()-levels[:2].mean())
    spread=max(levels[1]-levels[0],levels[3]-levels[2])
    test_minus=np.linalg.eigvalsh(matrix(ring(length,theta,-m),d,t,amp,shape,-eta))
    assert max(abs(test_minus-val))<2e-14
    ports=[]
    for j in (0,length//4,length//2):
        weights=abs(vec[j,target])**2
        ports.append({"ring_site":j, "weight_in_quartet":float(weights.sum()),
                      "lower_and_upper_fractions":(np.array([sum(weights[:2]),sum(weights[2:])])
                                                    /sum(weights)).tolist()})
    hn=max(abs(np.linalg.eigvalsh(h)))
    a=abs(eta*t)
    remainder=hn*(a*a/(4*(1-a)**1.5)+(a/(1+math.sqrt(1-a)))**2)+abs(t*amp)*eta**2
    perturb_norm=abs(eta)*(abs(t)*hn+abs(amp+t*d))+remainder
    assert 4*perturb_norm<isolation
    bound=2*(remainder+perturb_norm**2/(isolation-2*perturb_norm))
    assert bound<measured and abs(measured-eta*predicted)<bound
    return {"normal_mass":m,"zero_source_level":base,"isolation_in_same_depth_channel":isolation,
            "projected_linear_gap_per_eta":predicted,"finite_eta_gap":measured,
            "finite_eta_gap_over_eta":measured/eta,"intra_doublet_max_spread":spread,
            "absolute_bound_on_gap_error":bound,"relative_bound":bound/(eta*predicted),
            "ideal_beat_period":2*math.pi/measured, "on_site_particle_addition":ports}


def compute():
    src=json.loads((DIR.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    old=json.loads((DIR.parent/"3447/results.json").read_text(encoding="utf-8"))
    gc=json.loads((DIR.parent/"3442/independent_results.json").read_text(encoding="utf-8"))["threshold_grids"][-1]["g_c"]
    rows=[]
    for r in old["rows"]:
        if r["mesh"]!=56: continue
        ratio=r["coupling_ratio"]
        d=math.sqrt(r["gap_squared"])
        for mode in r["modes"]:
            L=mode["wavelength"]
            if L not in (32,64): continue
            t=mode["rate_per_relative_pair_exchange"]
            amp=(2*d/(ratio*gc)-t*mode["mixed_clock_gap"])/mode["amplitude_stiffness"]
            for eta in (1e-6,2.5e-7):
                blocks=[run_block(L,src["angle"],m,d,t,amp,eta) for m in sorted(src["masses"])]
                rows.append({"g_over_gc":ratio,"ring_length":L,"eta":eta,
                    "bare_clock_relative_amplitude_per_eta":t,"pair_amplitude_per_eta":amp,
                    "blocks":blocks})
    return {"clock_and_gap_background":"bulk 3447 stationary response, cosine to first order",
            "ring_boundary":"antiperiodic one-particle hopping, periodic charge-two pairing",
            "transverse_momentum":[0,0], "rows":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=compute()
    out=DIR/"independent_results.json"
    if cli.parse_args().check:
        compare(data,json.loads(out.read_text(encoding="utf-8")))
        print("3449 real-space folded states, local tunnel weights and isolation bound verified")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
