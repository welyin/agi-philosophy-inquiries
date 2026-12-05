"""Two actual calorimeter ports on the 2602 strip; finite collision and work checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
TOL=1e-10


def energies(k,h):
    return k*k+k*h


def one_contact(dist, high, g, hnow):
    # Enumerate the four participating material--thermal-bit input words.
    post = np.zeros(3)
    bit_heat = 0.
    for site,ps in enumerate(dist):
        for bit,pb in enumerate([1-g,g]):
            dst,bit_after = site,bit
            if site==0 and bit==1:
                dst,bit_after=high,0
            if site==high and bit==0:
                dst,bit_after=0,1
            mass=ps*pb
            post[dst]+=mass
            bit_heat+=mass*(bit-bit_after)*(hnow[high]-hnow[0])
    assert abs(bit_heat-np.dot(post-dist,hnow))<TOL
    return post,bit_heat


def records():
    n,m,t=P["scale_steps"],P["collisions_per_step"],P["dimensionless_beta"]
    h=np.array(P["h"])
    dist=np.full(3,1/3)
    shape=[*range(n+1),*range(n-1,-1,-1)]
    energies_at = [energies(j/n,h) for j in shape]
    heat,work=[],[]
    sample=np.random.default_rng(P["seed"])
    actual=int(sample.integers(0,3))
    single_work=single_heat=0.
    old_energy=energies_at[0][actual]
    worst_thermal_error=0.
    for slot in range(1,len(shape)):
        before,after=energies_at[slot-1:slot+1]
        work.append(np.dot(dist,after-before))
        single_work+=after[actual]-before[actual]
        k=shape[slot]/n
        g=1/(1+np.exp(2*t*k))
        receipt=0.
        for _ in range(m):
            for high in [1,2]:
                dist,q=one_contact(dist,high,g,after)
                receipt+=q
                bit=int(sample.random()<g)
                if (actual==0 and bit==1) or (actual==high and bit==0):
                    new=high if actual==0 else 0
                    single_heat+=after[new]-after[actual]
                    actual=new
        target=np.exp(-t*after)
        target/=target.sum()
        err=np.linalg.norm(dist-target,ord=1)/2
        worst_thermal_error=max(err,worst_thermal_error)
        assert err<(3/4)**m+TOL
        heat.append(receipt)
    assert abs(single_work+single_heat-(energies_at[-1][actual]-old_energy))<TOL
    assert abs(sum(heat)+sum(work))<TOL
    f,r=sum(heat[:n]),sum(heat[n:])
    error=t/(2*n)+4*n*(3/4)**m
    assert abs(f+1/3)<error and abs(r-1/3)<error
    lo=sum(min(q,0) for q in heat)
    hi=sum(max(q,0) for q in heat)
    assert abs((hi-lo)/2-sum(abs(q) for q in heat)/2)<TOL
    # Independent interval check for port constraints, using every vertex on 8 steps.
    qs=np.array(heat)[::8]
    low_w=np.full(len(qs),0.15)
    high_w=np.full(len(qs),0.75)
    options=[sum(q*(high_w[b] if (bits>>b)&1 else low_w[b]) for b,q in enumerate(qs))
             for bits in range(2**len(qs))]
    assert abs(max(options)-min(options)-np.sum((high_w-low_w)*abs(qs)))<TOL
    def rounded(x):
        return round(float(x),9)
    return {"round":2744,"scale_steps_per_leg":n,"two_bit_rounds_per_step":m,
            "forward_normal_heat_if_selected":rounded(f),"reverse_normal_heat_if_selected":rounded(r),
            "mechanical_work_on_strip":rounded(sum(work)),"all_ports_heat":rounded(sum(heat)),
            "heat_radius_when_routing_hidden":rounded((hi-lo)/2),
            "all_registered_route_range":[rounded(lo),rounded(hi)],
            "per_leg_analytic_error":rounded(error),
            "largest_thermal_population_error":rounded(worst_thermal_error),
            "sample_work_heat":[rounded(single_work),rounded(single_heat)]}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=(json.dumps(records(),indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        assert dest.read_bytes()==data
    else:
        with dest.open("xb") as output:
            output.write(data)
    print("2744 verified",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
