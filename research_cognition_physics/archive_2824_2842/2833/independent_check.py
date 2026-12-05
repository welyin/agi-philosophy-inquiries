"""Flavor-traced currents and a flat-measure quadrature of three spacelike bins."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent


def load(p):
    return json.loads((BASE/p).read_text(encoding="utf-8-sig"))


def mixing(s):
    # An independent complex PMNS representative; the trace result holds for every U.
    w=np.exp(2j*math.pi/3)
    u=np.array([[w**(i*j) for j in range(3)] for i in range(3)])/math.sqrt(3)
    v=np.eye(4,dtype=complex); v[:3,:3]=u
    rot=np.eye(4)
    rot[2:,2:]=[[math.sqrt(1-s),math.sqrt(s)],[-math.sqrt(s),math.sqrt(1-s)]]
    v=rot@v
    c=v.conj().T@np.diag([1,1,1,0])@v
    assert np.linalg.norm(c@c-c)<2e-15
    phase=np.exp(1j*np.array([.1,.5,2.3,-.8]))
    assert np.linalg.norm(((v*phase)@v.conj().T)[:2,:2]-((u*phase[:3])@u.conj().T)[:2,:2])<1e-14
    all_light=float(np.sum(abs(c)**2))
    heavy_closed=float(np.sum(abs(c[:3,:3])**2))
    assert abs(all_light-3)<3e-14 and abs(heavy_closed-(2+(1-s)**2))<3e-14
    # Dirac left-current test case with one heavy and a massless partner. At
    # m4/MZ>1/2 only the mixed two-body channels can still open.
    mids={}
    for ratio in (.55,.60):
        r=ratio**2
        weight=(1-r)**2*(1+r/2)
        mids[str(ratio)]=heavy_closed+2*float(np.sum(abs(c[:3,3])**2))*weight
    return {"all_light":all_light,"all_heavy_leg_pairs_closed":heavy_closed,
            "independent_intermediate_Dirac_cases":mids}


def weighted_ratio(a,b,threshold,mass,g,beta,q0):
    # y=1/(M²+z) turns the tree propagator weight exactly into constant dy.
    boundaries=[a]+([threshold**2] if a<threshold**2<b else [])+[b]
    points,weights=np.polynomial.legendre.leggauss(48)
    integral=0.
    for zlo,zhi in zip(boundaries,boundaries[1:]):
        low,high=1/(mass**2+zhi),1/(mass**2+zlo)
        y=(low+high)/2+(high-low)*points/2
        z=1/y-mass**2
        log=np.maximum(np.log(np.sqrt(z)/max(q0,threshold)),0)
        f=(1-g*g*beta*log/(8*math.pi**2))**-2
        integral+=(high-low)*np.dot(weights,f)/2
    return float(integral/(1/(mass**2+a)-1/(mass**2+b)))


def calculate():
    cfg=load("../2824/inputs.json")
    lep=[2.9963-1.96*.0074,2.9963+1.96*.0074]
    mix={str(s):mixing(s) for s in (.005,.02)}
    assert lep[0]<mix["0.005"]["all_heavy_leg_pairs_closed"]<lep[1]
    assert mix["0.02"]["all_heavy_leg_pairs_closed"]<lep[0]
    assert mix["0.02"]["independent_intermediate_Dirac_cases"]["0.55"]>lep[0]
    assert mix["0.02"]["independent_intermediate_Dirac_cases"]["0.6"]<lep[0]
    ratios={}
    for threshold in (0,80,500):
        f=[weighted_ratio(a,b,threshold,cfg["nominal_W_mass_GeV"],
                          cfg["nominal_tree_g"],4/3,math.sqrt(640))
           for a,b in cfg["spacelike_bins_GeV2"]]
        d=[1/x-1 for x in f]
        assert max(map(abs,d))<cfg["relative_bin_rate_error"]
        assert all(abs(x*(1+y)-1)<2e-15 for x,y in zip(f,d))
        ratios[str(threshold)]={"mean_relative_rates":f,"absorbing_nuisances":d}
    assert max(abs(y-1) for y in ratios["500"]["mean_relative_rates"])<3e-14
    assert max(ratios["0"]["mean_relative_rates"])>1.01
    return {"conditional_LEP_window":lep,"mixing":mix,"three_bin_thresholds":ratios}


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=5e-15)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args(); out=calculate()
    if args.write:
        with (BASE/"independent_results.json").open("x",encoding="utf-8") as handle:
            json.dump(out,handle,indent=2)
            handle.write("\n")
    if args.check or not args.write:
        same(out,load("independent_results.json"))
    print("2833 independent PASS")
