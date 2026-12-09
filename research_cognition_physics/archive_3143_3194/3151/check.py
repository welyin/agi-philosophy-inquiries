"""Check that local modulo-s carries lift the compact Hamiltonian and classify its roots."""
import argparse
import cmath
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def lifts(links, s):
    for first in range(s):
        history = [first]
        for n in links:
            history.append((history[-1]+n) % s)
        if history[-1] != first:
            continue
        new_links = [(n-next_h+h)//s for n,h,next_h in zip(links, history,history[1:])]
        yield np.array(history[:-1]),np.array(new_links)


def extension_energy(phi, p, n, metric, flux):
    strain = np.roll(phi,-1,axis=0)-phi+2*math.pi*n
    kinetic = p-(strain+np.roll(strain,1,axis=0))@flux.T/(4*math.pi)
    return math.pi*np.sum((kinetic@np.linalg.inv(metric))*kinetic) + np.sum((strain@metric)*strain)/(4*math.pi)


def run(c):
    b = Fraction(c["mix_num"],c["mix_den"])
    delta = c["G22"]-b*b
    metric = np.array([[1,float(b)],[float(b),c["G22"]]])
    flux = np.array([[0,float(b)],[-float(b),0]])
    L=c["sites"]
    rng=np.random.default_rng(177)
    phi=rng.uniform(-math.pi,math.pi,(L,2))
    p=rng.normal(size=(L,2))
    gauge=np.array(c["local_gauge_shift"])
    out=[]
    for s in c["sheets"]:
        scaling=np.diag([1,s])
        cover_metric=scaling.T@metric@scaling
        cover_flux=scaling.T@flux@scaling
        counts=[]
        for ring in c["link_samples"]:
            old=np.array(ring)
            states=list(lifts(old,s))
            counts.append(len(states))
            assert len(states) == (s if int(sum(old))%s==0 else 0)
            shifted=old-(np.roll(gauge,-1)-gauge)
            gauge_lifts=dict((int(h[0]), (h,z)) for h,z in lifts(shifted,s))
            for h,z in states:
                u=(phi[:,1]+2*math.pi*h)/s
                n=np.stack([np.zeros(L),old],axis=1)
                zn=np.stack([np.zeros(L),z],axis=1)
                new_phi=np.stack([phi[:,0],u],axis=1)
                np.testing.assert_allclose(extension_energy(phi,p,n,metric,flux),
                                           extension_energy(new_phi,p@scaling,zn,cover_metric,cover_flux))
                gauge_h,gauge_z=gauge_lifts[int((h[0]-gauge[0])%s)]
                trial=(phi[:,1]+2*math.pi*(gauge+gauge_h))/s
                np.testing.assert_allclose(np.roll(trial,-1)-trial+2*math.pi*gauge_z,
                                           np.roll(u,-1)-u+2*math.pi*z,atol=1e-12)
        desired=-2*s*b
        nearest=round(desired)
        residual=Fraction(nearest)-desired
        wrong_weight=residual**2/(4*s*s*delta)
        best=min((Fraction(m)-desired)**2 for m in range(nearest-3,nearest+4))
        assert residual**2==best
        root=desired.denominator==1
        back=abs(sum(cmath.exp(2j*math.pi*nearest*j/s) for j in range(s))/s)**2
        phase_order=s//math.gcd(nearest,s)
        if root:
            assert phase_order==3 and back<1e-20
        out.append({"sheets":s,"global_lift_counts_for_three_examples":counts,
                    "closest_right_charge_m2":nearest,"exact_right_pair":root,
                    "opposite_weight_of_closest":str(wrong_weight),
                    "primary_energy_over_first_long_wave_quantum":str(1+2*wrong_weight),
                    "reverse_sheet_projection_for_closest":round(back,10),
                    "deck_character_order_of_closest":phase_order})
    return out


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert data==json.loads((HERE/"results.json").read_bytes())
        print("3151 gauge lifts, quadratic Hamiltonian and exact rational weights OK")
    else:
        print(json.dumps(data,indent=2))
