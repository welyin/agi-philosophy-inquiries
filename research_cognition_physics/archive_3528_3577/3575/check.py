"""Finite saturable capture, true marker transfer, and density exclusion bounds."""
import argparse
import json
import math
import os
from fractions import Fraction
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
PAR=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def site(n,b,delta):
    g2=b*(delta+b)
    gap=math.sqrt(delta*delta+4*n*g2)
    energy=-2*n*g2/(delta+gap)
    # Stable isolated-site subtraction, including degenerate free sender orbitals.
    extra=2*b*b*n*(n-1)/(delta+2*n*b+gap)
    return energy,extra,gap


def overlap(n,b,delta):
    # One high (empty) orbital per site. Its overlap survives removing one sender.
    if n==0:
        return 1.
    _,_,gap=site(n,b,delta)
    _,_,old=site(n-1,b,delta)
    new_c=math.sqrt((1+delta/gap)/2)
    old_c=math.sqrt((1+delta/old)/2)
    new_d=math.sqrt((1-delta/gap)/2)
    old_d=math.sqrt((1-delta/old)/2)
    return new_c*old_c+new_d*old_d*math.sqrt((n-1)/n)


def slater_transport(n,m,b,delta):
    total=n+m
    g=math.sqrt(b*(delta+b))
    def filled_partition(split):
        h=np.zeros((total+2,total+2))
        h[total:,total:]=delta*np.eye(2)
        h[:split,total]=h[total,:split]=g
        h[split:total,total+1]=h[total+1,split:total]=g
        energy,v=np.linalg.eigh(h)
        assert abs(sum(energy[:total])-site(split,b,delta)[0]-site(total-split,b,delta)[0])<2e-8
        return v[:,:total]
    a=filled_partition(n)
    c=filled_partition(n-1)
    amplitude=abs(np.linalg.det(a.T@c))
    product=overlap(n,b,delta)*overlap(m+1,b,delta)
    assert abs(amplitude-product)<1e-11
    return dict(source_occupancy=n,target_occupancy=m,projected_hop_ratio=amplitude,
                sudden_hop_leak_probability=1-amplitude**2)


def configuration(b,delta):
    z=(delta+b)/(delta+2*b)
    penalty=8*PAR["rigorous_node_hop_upper"]*(1-z)
    theta=PAR["localized_original_dimer_upper"]+penalty
    # Use conservative constants; b per isolated carrier removed equally from both protocols.
    budget=-PAR["original_fermion_energy_lower_per_pair"]+theta
    def costs(n):
        return site(n,b,delta)[1]
    def lower_cost(rho):
        low=math.floor(rho)
        part=rho-low
        return 2*((1-part)*costs(low)+part*costs(low+1))/rho
    assert budget<2*b
    lo,hi=1.,2.
    while lower_cost(hi)<=budget:
        hi*=2
    for _ in range(90):
        mid=(lo+hi)/2
        if lower_cost(mid)>budget:
            hi=mid
        else:
            lo=mid
    # Certify the deliberately rounded-up threshold with a rational lower bound on U(n).
    rounded=math.ceil(hi*1000)/1000
    r=Fraction(round(rounded*1000),1000)
    def rational_cost(n):
        sq=delta*delta+4*n*b*(delta+b)
        ceiling=Fraction(math.isqrt(sq*10**24)+1,10**12)
        return 2*b*b*n*(n-1)/(delta+2*n*b+ceiling)
    k=r.numerator//r.denominator
    proved_cost=2*((1-r+k)*rational_cost(k)+(r-k)*rational_cost(k+1))/r
    exact_z=Fraction(delta+b,delta+2*b)
    exact_budget=Fraction(2068,1000)-Fraction(11,100)+8*Fraction(8,5)*(1-exact_z)
    assert proved_cost>exact_budget
    crowded={}
    for count in PAR["crowding_thresholds"]:
        crowded[str(count)]=min(1.,budget*count/(2*costs(count)))
    return dict(single_capture_b=b,ligand_detuning=delta,g=math.sqrt(b*(delta+b)),
                single_node_hop_ratio=z,two_site_kinetic_penalty_upper=penalty,
                separated_dimer_trial_total_upper=-2*b+theta,
                strictly_below_two_isolated_dressed_nodes=theta<0.,
                extra_cost_two=costs(2),extra_cost_three=costs(3),gap_one=site(1,b,delta)[2],
                gap_two=site(2,b,delta)[2],asymptotic_low_occupancy_Hubbard=2*b*b/delta,
                density_crossing_estimate=(lo+hi)/2,certified_exclusion_above_per_site=rounded,
                size_biased_tail_ceiling=crowded,
                marker_hop_tests=[slater_transport(n,m,b,delta) for n,m in ((1,0),(1,1),(3,1),(4,3))])


def calculate():
    prior=HERE.parent
    kernel=json.loads((prior/"3570"/"results.json").read_text(encoding="utf8"))
    dilute=json.loads((prior/"3571"/"results.json").read_text(encoding="utf8"))
    assert kernel["uniform_grid_upper"] < -PAR["original_fermion_energy_lower_per_pair"]
    assert dilute["finite_box_dilute_energy_upper"] < PAR["localized_original_dimer_upper"]
    return dict(inputs=PAR,devices=[configuration(p["single_capture_energy"],p["ligand_detuning"])
                                    for p in PAR["groups"]])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str) or isinstance(a,bool):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3575 finite capture, rational density certificate, true Slater hopping verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
