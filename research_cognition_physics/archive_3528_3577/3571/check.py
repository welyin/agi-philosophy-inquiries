"""Local exclusion certificate even when a moving node carries unknown internal records."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def plaquette(m):
    states=list(itertools.combinations(range(4),m))
    basis={frozenset(x):i for i,x in enumerate(states)}
    h=np.eye(len(states))*(2*m)
    for s,i in basis.items():
        for a in s:
            for b in ((a+1)%4,(a-1)%4):
                if b not in s:
                    final=(s-{a})|{b}
                    h[i,basis[final]]-=1
    return np.linalg.eigvalsh(h)[0]


def compute(c):
    t=np.exp(15/32)
    exact=np.array([0,0,4-np.sqrt(8),4,8.])
    np.testing.assert_allclose([plaquette(m) for m in range(5)],exact,atol=1e-13)
    assert np.all(np.diff(exact,2)>=0)
    cap=c["orbital_upper"]
    b=c["dilute_target"]
    cost=4*t*(1-np.cos(np.pi/(c["dilute_centre_box"]+1)))
    trial=c["dimer_trial_upper"]+cost
    assert trial<b
    density_cut=1/(4-(cap+b)/(t*exact[2]))
    rows={}
    for rho in c["densities"]:
        local_cost=t*np.interp(4*rho,np.arange(5),exact)/rho
        rows[str(rho)]={"two_species_kinetic_lower_per_pair":local_cost,
                        "full_energy_lower_per_pair":local_cost-cap}
    return {"plaquette_occupancy_penalty":exact.tolist(),"dilute_localization_cost_upper":cost,
            "finite_box_dilute_energy_upper":trial,"conservative_maximum_competitive_density":density_cut,
            "maximum_membership_fraction_in_3_or_4":3*(cap+b)/(16*t),
            "maximum_membership_fraction_in_full_squares":(cap+b)/(8*t),"density_rows":rows}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    val=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if p.parse_args().check:
        verify(val,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")
