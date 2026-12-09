"""Electric polarization, relative Coulomb spectrum and a screening countercheck."""
import argparse
import json
from math import pi
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def electric_stiffness(n, m, t, r):
    u, w = leggauss(n)
    k = (u+1)*pi/2
    x,y,z = np.ix_(k,k,k)
    weight = w[:,None,None]*w[None,:,None]*w[None,None,:]/8
    mass = m + r*(3-np.cos(x)-np.cos(y)-np.cos(z))
    squared = mass*mass+t*t*(np.sin(x)**2+np.sin(y)**2+np.sin(z)**2)
    # Spatial derivative of the unit band vector, from a static density insertion.
    tangent2 = t*t*np.cos(z)**2+r*r*np.sin(z)**2
    projection = (t*t*np.sin(z)*np.cos(z)+mass*r*np.sin(z))**2/squared
    return np.sum(weight*(tangent2-projection)/(2*squared**1.5))


def radial_levels(core, screening, spacing, end, count=2):
    # Rydberg and Bohr units: -u''-2*exp(-x/ell)u/x = E u, u(core)=u(end)=0.
    n = int(np.ceil((end-core)/spacing))-1
    dx = (end-core)/(n+1)
    x = core + dx*np.arange(1,n+1)
    potential = -2*np.exp(-x/screening)/x
    diagonal = (2/dx**2+potential).tolist()
    off_squared = dx**-4

    def sturm_count(energy):
        pivot = diagonal[0]-energy
        negative = int(pivot<0)
        for a in diagonal[1:]:
            if abs(pivot)<1e-18:
                pivot = -1e-18
            pivot = a-energy-off_squared/pivot
            negative += int(pivot<0)
        return negative

    levels = []
    for target in range(1,count+1):
        lo,hi = -3.,1.
        for _ in range(48):
            mid = (lo+hi)/2
            if sturm_count(mid) < target:
                lo=mid
            else:
                hi=mid
        levels.append((lo+hi)/2)
    return levels


def calculate():
    args=json.loads((HERE/"independent_inputs.json").read_bytes())
    m=2*np.sin(pi/16)
    t,r=1.,.65
    stiffness=electric_stiffness(40,m,t,r)
    np.testing.assert_allclose(stiffness,electric_stiffness(28,m,t,r),rtol=4e-8)
    reduced_mass=m/(2*(t*t+m*r))
    report={"per_flavor_electric_stiffness":stiffness,"reduced_mass":reduced_mass,
            "unmodified_coulomb_refinement":[], "cases":{}}
    for dx in args["radial_steps_in_Bohr_lengths"]:
        report["unmodified_coulomb_refinement"].append(
            radial_levels(0,np.inf,dx,args["radial_box_in_Bohr_lengths"]))
    np.testing.assert_allclose(report["unmodified_coulomb_refinement"][-1],[-1.,-.25],atol=9e-5)
    for n in args["flavor_counts"]:
        coupling=1/(4*pi*n*stiffness)
        bohr=1/(reduced_mass*coupling)
        rydberg=coupling/(2*bohr)
        ell=args["screening_length_lattice_units"]/bohr
        trace_bound=2*ell
        # Exponential trial with b=2 ell, in Rydberg units.
        trial=(1-ell)/(4*ell*ell)
        bare=radial_levels(args["hard_core_radius_lattice_units"]/bohr,np.inf,0.0175,48)
        screened=radial_levels(0,ell,.0175,48)
        if ell>1:
            assert screened[0]<0
        if trace_bound<1:
            assert screened[0]>0
        report["cases"][str(n)]={"bohr_radius":bohr,"binding_scale":rydberg,
            "side_96_in_radii":args["reference_side_in_lattice_units"]/bohr,
            "core_radius_two_first_two_levels_over_Ry":bare,
            "screening_length_in_Bohr_radii":ell,"s_wave_Birman_Schwinger_trace_bound":trace_bound,
            "Yukawa_trial_over_Ry":trial,"Yukawa_box_first_two_levels_over_Ry":screened}
    return report


def compare(got, saved):
    for k,v in got.items():
        if isinstance(v,dict):
            compare(v,saved[k])
        else:
            np.testing.assert_allclose(v,saved[k],rtol=2e-9,atol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    values=calculate()
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(values,json.loads(out.read_bytes()))
        print("3278 independent: screening thresholds, radial spectrum and finite-box hierarchy checked")
    else:
        out.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
