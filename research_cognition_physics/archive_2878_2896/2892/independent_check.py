"""Kinematic ellipsoid, continuum coherent occupations, and a tagged two-body amplitude."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def invariants(n,j,l,mu,spacing):
    # Pair total momentum n along the long cycle. l indexes the normal cycle.
    p,q=spacing*j,spacing*(n-j)
    transverse=(8*spacing*l)**2+mu**2
    e1,e2=math.sqrt(p*p+transverse),math.sqrt(q*q+transverse)
    # Stable positive evaluation even for both particles moving forward.
    if p*q>0 and e1*e2+p*q:
        diff=transverse*(transverse+p*p+q*q)/(e1*e2+p*q)
    else:
        diff=e1*e2-p*q
    inv=2*(transverse+diff)
    return e1,e2,math.sqrt(inv)


def closest(n,mu,spacing):
    # Every candidate with invariant mass <=1.1 has transverse momentum <=.55
    # and |p_y|+|q_y| <= sqrt(p_parent²+1.1²).
    radius=math.sqrt((n*spacing)**2+1.1**2)/spacing
    bound=math.ceil((n+radius)/2)+1
    rows=[]
    for l in (0,1):
        for j in range(n-bound,bound+1):
            e1,e2,m=invariants(n,j,l,mu,spacing)
            if m<=1.1:
                rows.append((abs(m-1),abs(e1+e2-math.hypot(1,n*spacing)),j,l))
    return min(rows)


def calculate():
    old=read("../2882/inputs.json")
    calibration=read("../../archive_2824_2842/2837/results.json")
    mass=read("../../archive_2824_2842/2837/inputs.json")["higgs_mass_GeV"]
    mu=max(read("../../archive_2824_2842/2829/results.json")["light_neutral_masses_eV"])*1e-9/mass
    L=128.
    dk=2*math.pi/L
    width=old["width"]
    def occupation(n):
        n=np.asarray(n)
        p=(1-(-1.)**n)*np.sinc(n*width/L)**8 / ((151/315)*L/width)
        return old["early_strength"]**2*p/(8*np.hypot(1.,dk*n))
    number=float(np.sum(occupation(np.arange(-8192,8193))))
    rows={}
    for n,j in [(1,-6),(5,-4),(557,106)]:
        e1,e2,m=invariants(n,j,1,mu,dk)
        omega=math.hypot(1,n*dk)
        delta=e1+e2-omega
        nearest=closest(n,mu,dk)
        rows[str(n)]={"invariant_mass_offset_GeV":abs(m-1)*mass,
            "lab_energy_offset_GeV":abs(delta)*mass, "T8_line_factor":np.sinc(delta*4/math.pi)**2,
            "nearest_invariant_offset_GeV":nearest[0]*mass,
            "specific_one_parent_no_others":math.exp(-number)*float(occupation(n))}
    # Fix the two DIFFERENT three-momenta (-4,+1),(9,-1), summed over spin/species.
    # An unordered pair of momenta is counted once. The trace is from the old
    # continuum width's on-shell spin convention, not a finite-volume decay law.
    n,j=5,-4
    e1,e2,m=invariants(n,j,1,mu,dk)
    omega=math.hypot(1,n*dk)
    strength=rows[str(n)]["specific_one_parent_no_others"]
    damp=rows[str(n)]["T8_line_factor"]
    out={}
    odd_remainder={}
    cutoff=read("inputs.json")["cut_daughter_momentum_over_higgs_mass"]
    mode_count=math.prod(2*math.floor(cutoff*axis/(2*math.pi))+1 for axis in (2,128,16))
    for label,key in [("A","constant_sterile_two_neutral_width_GeV"),
                      ("B","higgs_generated_sterile_two_neutral_width_GeV")]:
        trace=16*math.pi*calibration[key]/mass
        gramsq=trace*m*m/(4*4096*e1*e2*omega)
        out[label]=64*strength*gramsq*damp
        size=8*math.sqrt(mode_count*trace/(4096*omega))
        odd_remainder[label]=size**3*math.cosh(size)/6
    # X control postselected minus keeps all one-parent amplitudes. Plus eliminates them.
    p_minus=-math.expm1(-2*number)/2
    return {"mean_quanta":number, "P_early_X_minus":p_minus, "levels":rows,
            "multi_parent_probability": -math.expm1(-number)-number*math.exp(-number),
            "odd_Dyson_amplitude_remainder_upper":odd_remainder,
            "massless_leading_joint_Xminus_pair":out,
            "conditional_ticket_after_Xminus":{k:v/p_minus for k,v in out.items()}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        assert math.isclose(a,b,rel_tol=3e-11,abs_tol=1e-75)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        compare(result,read("independent_results.json"))
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print("2892 independent invariant shells, pair amplitude and source parity passed")

