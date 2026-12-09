"""Independent number/energy inversion and finite periodic density enclosures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
BAND = json.loads((HERE/CFG["spectrum"]).read_text(encoding="utf-8"))
MASSES = [0., *(BAND["reference_electron_mass_MeV"]*x for x in BAND["relative_masses"])]
NORM = 1/(2*np.pi**2)
INITIAL = CFG["initial_dirac_copies_at_three_masses"]
FINAL = CFG["final_dirac_copies_at_three_masses"]
T0 = CFG["initial_temperature_MeV"]
LENGTH = 1.e7  # MeV^-1
STEP = 2*np.pi/LENGTH
RAD = math.sqrt(3)*STEP/2
CAP = 100.


def population(e,t,z,bose):
    b = np.exp(-e/t)*z
    return b/(1-b if bose else 1+b)


def integrals(t,z,copies):
    # Physical radial momentum; composite Simpson; stress from rho-3P.
    p = np.linspace(0.,CAP,12001)
    weights = np.ones_like(p)
    weights[1:-1:2]=4
    weights[2:-1:2]=2
    weights *= (p[1]-p[0])/3
    values = np.zeros(3)
    for mass,deg in zip(MASSES,[2,*(4*x for x in copies)]):
        if deg==0:
            continue
        energy=np.hypot(p,mass)
        safe=energy.copy()
        safe[0]=safe[0] if mass else 1.
        measure=deg*NORM*p**2*weights*population(safe,t,z,not mass)
        values += [sum(measure),measure@energy,measure@(mass**2/safe)]
    return values


def t_at(z,u,guess):
    t=guess
    for _ in range(6):
        e=integrals(t,z,FINAL)[1]
        slope=(integrals(t+1.e-5,z,FINAL)[1]-e)/1.e-5
        t+=(u-e)/slope
    return t


def continuum():
    n,u,theta=integrals(T0,1.,INITIAL)
    t,z=1.88,.30
    for _ in range(5):
        f=integrals(t,z,FINAL)[:2]
        a=(integrals(t+1.e-5,z,FINAL)[:2]-f)/1.e-5
        b=(integrals(t,z+1.e-5,FINAL)[:2]-f)/1.e-5
        delta=np.linalg.solve(np.column_stack([a,b]),np.array([n,u])-f)
        t,z=t+delta[0],z+delta[1]
    return n,u,t,z,t_at(1.,u,1.42)


def bounds(t,z,copies):
    # For each cell centre q and each point in its cube, ||q|-r| <= RAD.
    # Positive geometric shell sums enclose continuum-dispersion box moments.
    r=np.geomspace(3*RAD,CAP,240001)
    vol=np.diff(r**3)/3
    plo,phi=r[:-1]-RAD,r[1:]+RAD
    low,high=np.zeros(3),np.zeros(3)
    for mass,deg in zip(MASSES,[2,*(4*x for x in copies)]):
        if deg==0:
            continue
        elo,ehi=np.hypot(plo,mass),np.hypot(phi,mass)
        lower=deg*NORM*vol*population(ehi,t,z,not mass)
        upper=deg*NORM*vol*population(elo,t,z,not mass)
        low += [np.sum(lower),np.sum(lower*elo),np.sum(lower*mass**2/ehi)]
        high += [np.sum(upper),np.sum(upper*ehi),np.sum(upper*mass**2/elo)]
        # Upper bound for central region, excluding the transverse photon zero mode.
        min_e=mass if mass else STEP
        ncenter=deg*NORM*(3*RAD)**3/3*population(min_e,t,z,not mass)
        high+=ncenter*np.array([1.,np.hypot(mass,4*RAD),mass])
        # At r >= CAP, f <= 2 exp(-(r-RAD)/t), E <= r+RAD+mass.
        a=CAP/t
        def tail(k):
            return math.exp(-a)*t**(k+1)*math.factorial(k)*sum(a**j/math.factorial(j) for j in range(k+1))
        pref=2*deg*NORM*math.exp(RAD/t)
        high+=pref*np.array([tail(2),tail(3)+(RAD+mass)*tail(2),mass*tail(2)])
    return low,high


def filter_count(t,z,edges):
    # Enclose each finite-volume sharp spectral window, including its boundary cells.
    lo,hi=edges
    vals=[]
    for lower in [True,False]:
        shift=RAD if lower else -RAD
        grid=np.linspace(lo+shift,hi-shift,10001)
        at=grid[1:]+RAD if lower else grid[:-1]-RAD
        vals.append(2*NORM*np.sum(np.diff(grid**3)/3*population(at,t,z,True)))
    return vals


def compute():
    n,u,t,z,bb=continuum()
    il,ih=bounds(T0,1.,INITIAL)
    # At fixed energy the total number increases with fugacity (covariance determinant).
    # Prove a bracket using monotone energy for each trial fugacity, including initial-box errors.
    zlo,zhi=z-.0015,z+.0015
    def ebox(zz,guess):
        x=t_at(zz,u,guess)
        lo,hi=x-.00030,x+.00030
        assert bounds(lo,zz,FINAL)[1][1] < il[1] <= ih[1] < bounds(hi,zz,FINAL)[0][1]
        return lo,hi
    tl,th=ebox(zlo,t)
    bl,bh=ebox(zhi,t)
    assert bounds(th,zlo,FINAL)[1][0]<il[0] <= ih[0]<bounds(bl,zhi,FINAL)[0][0]
    # T(E,z) decreases with z.
    boxes=[(bl,th,zlo,zhi),(*ebox(1.,bb),1.,1.)]
    phlo,phhi=bounds(T0,1.,[0,0,0])
    halflo,halfhi=bounds(T0/2,1.,[0,0,0])
    nf=BAND["neutrino_flavours"]
    nulo,nuhi=nf*(phlo[1]-2*halfhi[1]),nf*(phhi[1]-2*halflo[1])
    rows=[]
    for low,high,z0,z1 in boxes:
        nlo,_,trlo=bounds(low,z0,FINAL)[0]
        nhi,_,trhi=bounds(high,z1,FINAL)[1]
        windows=CFG["photon_count_bands_MeV"]
        # For disjoint ordered energy windows this ratio decreases with T, increases with z.
        a=filter_count(high,z0,windows[0])[0]
        b=filter_count(low,z1,windows[1])[0]
        c=filter_count(low,z1,windows[0])[1]
        d=filter_count(high,z0,windows[1])[1]
        rows.append(dict(T=[low,high],z=[z0,z1], photon_ratio_enclosure=[a/d,c/b],
                         occupied_density=[nlo,nhi],trace=[trlo,trhi],
                         minus_Hdot_in_H2=[2-trhi/(2*(il[1]+nulo)),2-trlo/(2*(ih[1]+nuhi))]))
    assert 1.01*rows[0]["photon_ratio_enclosure"][1]<.99*rows[1]["photon_ratio_enclosure"][0]
    assert rows[0]["minus_Hdot_in_H2"][0]>rows[1]["minus_Hdot_in_H2"][1]
    return dict(L_MeV_inverse=LENGTH,finite_cell_radius_MeV=RAD,initial_electron_Dirac_copies=INITIAL[0],
                initial_n_energy=[n,u],initial_density_enclosure=[list(il),list(ih)],
                spectator_neutrino_energy_enclosure=[nulo,nuhi],
                continuum_number_conserving_T_z=[t,z], continuum_blackbody_T=bb,
                finite_box_number_then_blackbody=rows)


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=compute()
    if args.check:
        assert match(obj,json.loads((HERE/"independent_results.json").read_text(encoding="utf-8")))
        print("3677 finite-volume density and filtered-count bounds passed")
    else:
        print(json.dumps(obj,indent=2,allow_nan=False))
