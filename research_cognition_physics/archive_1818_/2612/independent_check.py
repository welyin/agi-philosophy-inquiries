"""Inspect full, untruncated electric evolution through a four-edge plaquette."""
from fractions import Fraction as F
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
EDGES=((0,1,0,-1),(1,2,1,1),(0,3,2,1),(3,2,3,-1))
FOCK=((0,1,-1,0),(1,0,0,-1))
TIMES=(F(3,25),F(6,25))
DEGREE=18


def add(state, key, a, b):
    u,v=state.get(key,(0,0))
    state[key]=u+a,v+b


def h(e):
    return 1+min(abs(e),2)


def apply64(state, m, electric_origin):
    """Integer recurrence for 64 H/J after subtracting a common electric energy."""
    out={}
    for (site,flux),(a_re,a_im) in state.items():
        sign=1 if site==1 else -1 if site==3 else 0
        diag=31*(sum(q*q for q in flux)-electric_origin)+64*m*sign
        if diag:
            add(out,(site,flux),diag*a_re,diag*a_im)
        for first,last,idx,step in EDGES:
            if site not in (first,last):
                continue
            dest=last if site==first else first
            step=step if site==first else -step
            shifted=list(flux)
            shifted[idx]+=step
            gain=32*(h(flux[idx])+h(shifted[idx]))
            add(out,(dest,tuple(shifted)),gain*a_re,gain*a_im)
    return out


def endpoint(t,direction,m,offset,sign):
    zero,one=[tuple(v+(offset if j==2 else 0) for j,v in enumerate(field)) for field in FOCK]
    site,end=(0,2) if direction==1 else (2,0)
    electric_origin=sum(q*q for q in zero)
    # The common normalization 1/sqrt(2) is inserted in the final probability.
    levels=[{(site,zero):(1,0),(site,one):(0,sign)}]
    for _ in range(DEGREE+1):
        levels.append(apply64(levels[-1],m,electric_origin))
    denominator=(64*t.denominator)**DEGREE*math.factorial(DEGREE)
    hits={}
    for j,layer in enumerate(levels[:-1]):
        factor=t.numerator**j*denominator//((64*t.denominator)**j*math.factorial(j))
        for (pos,field),(u,v) in layer.items():
            if pos==end:
                re,im=((u,v),(v,-u),(-u,-v),(-v,u))[j%4]
                add(hits,field,factor*re,factor*im)
    prob=F(sum(u*u+v*v for u,v in hits.values()),2*denominator**2)
    norm_up=1+math.isqrt(sum(u*u+v*v for u,v in levels[-1].values()))
    # Omitting the 1/sqrt(2) reduces precision but preserves an exact upper bound.
    order=DEGREE+1
    err=F(norm_up*t.numerator**order,(64*t.denominator)**order*math.factorial(order))
    inner=0
    for (pos,field),(u,v) in levels[2].items():
        if pos==end:
            r,s=levels[3].get((end,field),(0,0))
            inner+=u*s-v*r
    return prob,(2+err)*err,F(inner,12*64**5)


def record(t,offset):
    probabilities={}
    for s in (1,-1):
        for m in (1,-1):
            for direction in (1,-1):
                probabilities[s,m,direction]=endpoint(t,direction,m,offset,s)
    def signal(k):
        return sum(s*m*d*r[k]/4 for (s,m,d),r in probabilities.items())
    # The full gauge field is diagonal and real between nearest-neighbor hops.
    # The final readout is the occupation at the named opposite site, summed over fields.
    expected=F(3,2)**3*(F(3,2) if offset==0 else F(5,2))/3
    assert signal(2)==expected
    finite_signal=signal(0)
    trunc_bound=sum(v[1] for v in probabilities.values())/4
    assert finite_signal>trunc_bound
    return {"t_J_over_hbar":float(t),"left_vertical_flux_offset":offset,
            "double_odd_arrival_contrast":round(float(finite_signal),12),
            "coefficient_t5":float(expected),
            "lowest_order_value_at_t":round(float(expected*t**5),12),
            "truncation_probability_error_bound":math.ceil(float(trunc_bound)*1e18)/1e18,
            "sufficient_shots_per_setting_at_95_percent_half_contrast":math.ceil(8*math.log(320)/float(finite_signal-trunc_bound)**2),
            "source_plus_m_plus_forward_probability":round(float(probabilities[1,1,1][0]),12),
            "source_plus_m_plus_reverse_probability":round(float(probabilities[1,1,-1][0]),12)}


def main():
    cfg=json.loads((HERE.parent/'2606'/'results.json').read_text(encoding='utf8'))
    assert tuple(tuple(cfg[key][i] for i in (8,14,13,3))
                 for key in ('root_field','first_orbit_field'))==FOCK
    assert cfg['detunings_Delta']==[31,-31]
    return {"round":2612,"independent":True,"model_only":True,
            "seed":"2606 exact k=0 charge and field on the same plaquette",
            "taylor_degree":DEGREE,
            "results":[record(t,k) for k in (0,-1) for t in TIMES]}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    data=main()
    body=json.dumps(data,sort_keys=True,indent=2)+"\n"
    file=HERE/'independent_results.json'
    if args.check:
        if json.loads(file.read_text(encoding='utf8'))!=data:
            raise SystemExit("2612 independent reference differs")
    else:
        file.write_text(body,encoding='utf8')
    print("2612 independent",hashlib.sha256(body.encode()).hexdigest()[:12])
