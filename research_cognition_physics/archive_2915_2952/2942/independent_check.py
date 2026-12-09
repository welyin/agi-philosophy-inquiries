"""Direct real-space spectra, local heat moments, and exterior resolvent poles."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def physical_contact(old, model):
    states = list(itertools.product(range(3),repeat=2))
    if model == "hard":
        states.remove((2,2))
    q = 2*math.pi*old["mode"]/old["length"]
    p = 2*math.pi*old["support_momentum_index"]/old["length"]
    h = np.zeros((len(states),len(states)))
    for i, s in enumerate(states):
        n1, n2, nd = (s.count(j) for j in range(3))
        h[i,i] = (p-q*(n1-n2))**2/(2*old["support_mass"])+nd*old["excitation_detuning"]+n2*old["initial_g2_energy"]
        for k,leg in enumerate(s):
            if leg==2:
                continue
            target = list(s)
            target[k]=2
            if tuple(target) not in states:
                continue
            j = states.index(tuple(target))
            factor = math.sqrt(1+nd) if model=="harmonic" else 1.
            nr = old["photon_occupancies_at_excited"][leg]
            amp = old["leg_half_gaps"][leg]*math.sqrt((nr+s.count(leg))/(nr+1))*factor
            h[i,j]=h[j,i]=amp
    return states, h-h[0,0]*np.eye(len(h))


def pair_box(side,h,scale):
    chain = -(np.eye(side,k=1)+np.eye(side,k=-1))
    lead = np.kron(chain,np.eye(side))+np.kron(np.eye(side),chain)
    nb = side*side
    matrix = np.zeros((nb+len(h)-1,nb+len(h)-1))
    matrix[:nb,:nb] = lead
    matrix[nb:,nb:] = h[1:,1:]
    site=(side//2)*(side+1)
    matrix[site,nb:]=matrix[nb:,site]=scale*h[0,1:]
    return matrix


def trace_moments(h):
    h2=h@h
    return np.array([np.trace(h), np.trace(h2), np.einsum("ij,ij->",h2,h), np.einsum("ij,ij->",h2,h2)])


def exterior_gap(side, scale, h):
    # Work in log10(edge distance). E alone cannot resolve an exponentially shallow pole.
    internal, b = h[1:,1:], h[0,1:]
    assert np.max(abs(np.linalg.eigvalsh(internal)))<4
    def residual(y):
        d=10**y
        energy=side*(4+d)
        second=math.sqrt(d*(8+d))/(4+d)
        first=1.
        for _ in range(25):
            first,second = (first+second)/2, math.sqrt(first*second)
        g=1/(energy*first)
        vertex=scale**2*(b@np.linalg.solve(energy*np.eye(len(b))-internal,b))
        return g*vertex-1.
    lo,hi=-250.,1.
    assert residual(lo)>0 and residual(hi)<0
    for _ in range(85):
        mid=(lo+hi)/2
        if residual(mid)>0:
            lo=mid
        else:
            hi=mid
    gap=(lo+hi)/2
    assert abs(residual(gap))<1e-12
    return gap


def collect():
    config=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/config["source"]).read_bytes())
    main=json.loads((HERE/"results.json").read_bytes())
    fourier={}
    for model in ["hard","separate","harmonic"]:
        states,h=physical_contact(old,model)
        outputs=[]
        for scale in config["coupling_scales"]:
            gaps=[exterior_gap(sign,scale,h) for sign in (-1,1)]
            for n in config["site_counts"]:
                off,on=pair_box(n,h,0.),pair_box(n,h,scale)
                levels,active=np.linalg.eigvalsh(off),np.linalg.eigvalsh(on)
                moment=trace_moments(on)-trace_moments(off)
                assert abs(moment[1]/2-scale**2*np.dot(h[0,1:],h[0,1:]))<8e-13
                reference=next(row for row in main["layouts"][model] if row["box_sites_per_guide"]==n and row["entrance_leg_scale"]==scale)
                thermal=[]
                for beta,expected in zip(config["inverse_temperatures"],reference["temperatures"]):
                    oldw,neww=np.exp(-beta*levels),np.exp(-beta*active)
                    z0=oldw.sum()
                    dz=neww.sum()-z0
                    de=active@neww-levels@oldw
                    wk=-math.log1p(dz/z0)/beta
                    dark=math.exp(-beta*config["thermal_dark_level"])
                    darkwork=-math.log1p(dz/(z0+dark))/beta
                    assert dz>0 and darkwork>wk
                    for v,key in [(z0,"reference_Z"),(dz,"contact_increase_Z"),(de,"energy_trace_change"),(wk,"equilibrium_work_on"),(darkwork,"with_one_additional_dark_level")]:
                        assert abs(v-expected[key])<4e-10
                    thermal.append(dict(beta=beta,delta_Z=dz,charging_work=wk,additional_dark_work=darkwork))
                outputs.append(dict(side=n,scale=scale,level_count=len(active),
                                    full_box_extremes=[float(active[0]),float(active[-1])],
                                    log10_infinite_band_edge_distances=gaps,
                                    heat_moments_1_to_4=moment.tolist(),thermodynamics=thermal))
        fourier[model]=outputs
    for hard,sep,harm in zip(fourier["hard"],fourier["separate"],fourier["harmonic"]):
        moments=[np.array(row["heat_moments_1_to_4"]) for row in (hard,sep,harm)]
        for diff in np.diff(moments,axis=0):
            assert np.max(abs(diff[:3]))<2e-12
            assert abs(diff[3]-4*(2*old["leg_half_gaps"][0]**2*math.sqrt(4/3)*hard["scale"])**2)<2e-11
    return fourier


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        assert math.isclose(a,b,abs_tol=2e-10,rel_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    values=collect()
    path=HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        check(values,json.loads(path.read_bytes()))
        print("2942: full real-space spectra, dark-work normalization, fourth moments and two band-edge poles verified")
