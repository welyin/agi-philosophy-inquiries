"""Semianalytic one-dimensional triangle and conservative norm bound for a double-H cut."""
import json
from pathlib import Path
from math import atan, exp, pi, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE=Path(__file__).resolve().parent
def load(filename):
    return json.loads((HERE/filename).read_text(encoding="utf-8"))


inert=load("../../archive_1783_1797/1791/results.json")
old=load("../../archive_1783_1797/1791/inputs.json")
weak=load("../2824/inputs.json")
v=old["vev_GeV"]
mh=old["higgs_mass_GeV"]
sh=mh**2
mw=weak["nominal_W_mass_GeV"]
g=2*mw/v
cm=weak["sqrt_s_GeV"]
me=weak["electron_mass_GeV"]
mm=weak["muon_mass_GeV"]
x,w=leggauss(32)
z=(1+x)/2


def triangle(u,m):
    # x*y=(1-z)^2(1-t^2)/4. The t integral has a closed arctangent.
    b=u*(1-z)**2/4
    a=m*m-sh*z*(1-z)-b
    return float((w/2)@((1-z)*np.arctan(np.sqrt(b/a))/np.sqrt(a*b)))


def bubble(u,m):
    y=sqrt(4*m*m/u-1)
    return 2-2*y*atan(1/y)


def vertex_difference(u):
    result=inert["three_pole_residue_difference_over_SM_tree"]*3*sh/v
    conservative=abs(result)
    for i,(m,n) in enumerate(zip(inert["masses_C_A_H_GeV"],(2,1,1,2,1,1))):
        e0,e1=[a["all_radial_portals"][i] for a in inert["cases"]]
        c=n*(e1**3-e0**3)*v**3/(16*pi**2)
        b=-n*(e1**2-e0**2)*v/(32*pi**2)
        result+=c*(triangle(u,m)-triangle(sh,m))+b*(bubble(u,m)-bubble(sh,m))
        # Differentiated Feynman kernels: int_simplex(x*y)=1/24, int_0^1 x(1-x)=1/6.
        conservative+=abs(c)*(u-sh)/(24*(m*m-(u+sh)/4)**2)
        conservative+=abs(b)*(u-sh)/(6*(m*m-u/4))
    return result,conservative


def joint_bounds():
    a,b=269**2,271**2
    emax=201.0
    assert max((cm**2+me**2)/(2*cm),(cm**2+mm**2-a)/(2*cm)) < emax
    # |J_mu| <= 2E, |q.J|<=2Em, |q_mu|<=2E (per external spin).
    j=16*emax**2*(1+2*emax*mm/mw**2)*(1+2*emax*me/mw**2)
    delta=vertex_difference(b)[1]
    amp=(g**3*mw/2)*delta*j/((mw**2+6400)**2*(a-sh))
    # Each two-body phase space <=1/(8pi); keep the hh velocity and cluster factor.
    phase=(b-a)*(cm-sqrt(a))**2/((2*pi)**2*(8*pi)**3)
    phase*=(1-a/cm**2)*sqrt(1-4*sh/b)
    norm=2*amp*sqrt(phase/(2*(cm**2-me**2)))
    # Four final spin/helicity choices, no identical-boson deduction in this bound.
    N=weak["beam_pairs_per_block"]
    r=sqrt(N/(2*N-1))
    slope=2*r*exp((N-1)*np.log1p(-r*r/N))
    return {"modified_weak_rate_ratio":(g/weak["nominal_tree_g"])**4,
            "maximum_muon_energy_with_any_hh_GeV":(cm**2+mm**2-4*sh)/(2*cm),
            "amplitude_norm_upper_GeV_inverse":norm,
            "four_body_phase_space_upper_GeV4":phase,
            "first_hit_absolute_probability_difference_upper":slope*sqrt(weak["fiducial_exposure_GeV2"])*norm,
            "absolute_vertex_upper_over_window_GeV":delta,"first_hit_max_slope":slope}


if __name__=="__main__":
    values={str(int(e)): vertex_difference(e**2)[0] for e in (269,270,271)}
    bounds=joint_bounds()
    assert max(abs(s) for s in values.values())<bounds["absolute_vertex_upper_over_window_GeV"]
    assert bounds["maximum_muon_energy_with_any_hh_GeV"]<150
    assert bounds["first_hit_absolute_probability_difference_upper"]<0.0006
    row={"inert_one_loop_offshell_difference_GeV_branch1_minus0":values,**bounds}
    (HERE/"independent_results.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf-8")
    print(row)
