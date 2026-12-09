"""Elastic electric-dipole amplitude of a free 4He+ ion in nonrelativistic Coulomb theory."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PARAM=json.loads((HERE/"independent_inputs.json").read_bytes())


def resolvent(z,spacing,rmax):
    r=np.arange(1,round(rmax/spacing))*spacing
    coupling=-0.5/spacing**2
    eff=1/spacing**2 + 1/r**2 - 1/r + 0.5 - z
    rhs=2*r*r*np.exp(-r)/np.sqrt(3)
    sol=rhs.copy()
    for i in range(1,len(r)):
        mult=coupling/eff[i-1]
        eff[i]-=mult*coupling
        sol[i]-=mult*sol[i-1]
    sol[-1]/=eff[-1]
    for i in range(len(r)-2,-1,-1):
        sol[i]=(sol[i]-coupling*sol[i+1])/eff[i]
    return float(spacing*(rhs@sol))


def calculate():
    z=PARAM["Z"]
    m=PARAM["alpha_particle_electron_mass_ratio"]
    total=m+1
    mu=m/total
    effective=(m+z)/total
    factor=effective**2/(mu**3*z**4)
    a0=4.5*factor
    thomson=(z-1)**2/total
    threshold=.375*mu*z*z
    omega_ref=np.sqrt(thomson/a0)
    lo=omega_ref/np.sqrt(1+(omega_ref/threshold)**2)
    hi=omega_ref
    nm=1e9/(2*PARAM["Rydberg_per_m"])
    def dynamic(omega,step,rmax):
        u=omega/(mu*z*z)
        return factor*(resolvent(u,step,rmax)+resolvent(-u,step,rmax))
    def root(step,rmax):
        w=omega_ref
        for _ in range(5):
            w=np.sqrt(thomson/dynamic(w,step,rmax))
        return w
    coarse=root(.02,40)
    fine=root(.01,40)
    rich=(4*fine-coarse)/3
    extended=root(.01,48)
    assert lo<rich<hi and abs(fine-extended)<1e-13
    a_check=(4*dynamic(0,.01,40)-dynamic(0,.02,40))/3
    assert abs(a_check-a0)<1e-8
    def amplitude(wavelength):
        w=nm/wavelength
        return 1-w*w*dynamic(w,.01,40)/thomson
    return {"static_internal_polarizability_atomic_units":a0,"static_radial_extrapolation":a_check,
            "first_E1_excitation_in_hartree":threshold,"CM_charge_squared_over_mass":thomson,
            "electric_dipole_zero_wavelength_interval_nm":[nm/hi,nm/lo],
            "radial_coarse_fine_extrapolated_wavelength_nm":[nm/coarse,nm/fine,nm/rich],
            "amplitude_over_CM_Thomson_at_1900_and_2200_nm":[amplitude(1900),amplitude(2200)],
            "free_CM_cross_section_fraction_of_one_electron":thomson**2}


def verify(a,b):
    assert a.keys()==b.keys()
    for k in a:np.testing.assert_allclose(a[k],b[k],rtol=5e-9,atol=1e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    r=calculate()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:verify(r,json.loads(path.read_bytes()))
    else:path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    print("3259 independent: full CM charge and internal dipole give a bounded cancellation wavelength")
