"""Finite folded wave path: closed occupancy, measurable spring load and pump derivative."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent


def calculate():
    material=json.loads((BASE/"../../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    angle=material["angle"]
    samples=24
    def band(k):
        return 2*(math.cos(angle)*np.sin(k)-math.sin(angle)*np.sin(3*k))
    k=2*math.pi*np.arange(samples)/samples
    empty=-2*4*sum(abs(band(k)))    # two massless flavors and four transverse momenta
    # One lower-to-upper transition at each of +k_j and -k_j, no net charge or momentum.
    loads=[0.]+[4*abs(band(k[j])) for j in (1,2)]
    spring=1600.
    rest=800.
    free_length=1-empty/spring
    def equilibrium(N,weight,comoving):
        # Potential written as a spring with a real moving rest length and stiffness.
        equilibrium_length=(N if comoving else 1.)*free_length
        stiffness=spring/N if comoving else N*spring
        lo,hi=.8,1.2
        def derivative(l):
            return -N*N*weight/l**2+stiffness*(l-equilibrium_length)
        assert derivative(lo)<0<derivative(hi)
        assert stiffness+2*N*N*min(weight,0)/lo**3>0
        for _ in range(54):
            mid=(lo+hi)/2
            if derivative(mid)>0:
                hi=mid
            else:
                lo=mid
        l=(lo+hi)/2
        wave=N*N*weight/l
        strain=.5*stiffness*(l-equilibrium_length)**2
        return l,N*rest+wave+strain,wave,strain,stiffness*(l-equilibrium_length)
    rows=[]
    for j,load in enumerate(loads[1:],1):
        l,eng,wave,strain,tension=equilibrium(1,empty+load,True)
        l0,e0,wave0,strain0,t0=equilibrium(1,empty,True)
        de=eng-e0
        charges=[]
        for model in (True,False):
            def excess(N):
                return equilibrium(N,empty+load,model)[1]-equilibrium(N,empty,model)[1]
            h=.0005
            dn=(8*(excess(1+h)-excess(1-h))-(excess(1+2*h)-excess(1-2*h)))/(12*h)
            expected=de if model else de+(wave-wave0)
            assert abs(expected-dn)<1.e-8
            charges.append({"wall":("comoving" if model else "fixed_rest_shape"),
                            "source_per_y":dn/2,"source_per_N_over_excess_energy":dn/de})
        assert abs(tension*l-wave)<1e-11 and abs(de-(wave-wave0+strain-strain0))<1e-11
        rows.append({"mode_index":j,"wave_energy_injected_at_clamped_unit_length":load,
                     "length_ratio":l,"closed_ground_branch_excess_energy":de,
                     "band_energy_change_including_sea":wave-wave0,"spring_energy_change":strain-strain0,
                     "tension_change_conjugate_to_length_ratio":tension-t0,
                     "virial_tension_times_length_change":tension*l-t0*l0,
                     "pump_sources":charges})
    return {"cells_per_unfolded_path":samples,"transverse_cells":4,"empty_band_energy":empty,
            "wall_stiffness":spring,"wall_rest_energy":rest,"prestressed_spring_free_length":free_length,"states":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=3e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    path=BASE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("3454 independent OK: finite full sea, absolute closed wall load and separate pump ports")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
