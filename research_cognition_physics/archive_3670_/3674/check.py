"""Zero-chemical-potential entropy of the registered charged bands at decoupling."""
import argparse
import json
from math import exp, factorial, isclose, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NORMALIZATION = 45/(4*pi**4)


def read_file(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def entropy_mode(u):
    ex = np.exp(-u)
    return np.log1p(ex) + u * ex/(1+ex)


def exponential_tail(R, a):
    # Bound the tail integral r^2 (1+a r) exp(-a r).
    def moment(power):
        polynomial = sum((a*R)**j/factorial(j) for j in range(power+1))
        return exp(-a*R)*factorial(power)*polynomial/a**(power+1)
    return moment(2) + a*moment(3)


def single_dof(z, R):
    mesh = np.linspace(0., R, 524289)
    v = entropy_mode(np.hypot(mesh,z))
    weights = np.diff(mesh**3)/3
    low = NORMALIZATION*np.sum(weights*v[1:])
    high = NORMALIZATION*(np.sum(weights*v[:-1]) + exponential_tail(R, 1))
    nodes, w = np.polynomial.legendre.leggauss(96)
    p = (nodes+1)*R/2
    answer = NORMALIZATION*R/2 * np.sum(w*p**2*entropy_mode(np.hypot(p,z)))
    assert low < answer < high and high-low < .0001
    return float(low),float(answer),float(high)


def matter_at_T(T, masses, N, inp):
    R = inp["core_cutoff_p_over_T"]
    B = inp["minimum_hopping_MeV"]
    h = np.array([single_dof(m/T,R) for m in masses])
    c0 = 1-(T*R/B)**2/24
    assert R*T < pi*B and 0 < c0 <= 1
    multiplicity = inp["dirac_states_including_antiparticles"]*N
    core_upper = np.sum(h[:,2]) / c0**3
    tail = len(masses)*NORMALIZATION*exponential_tail(R,2/pi)
    low = inp["photon_polarizations"] + multiplicity*np.sum(h[:,0])
    high = inp["photon_polarizations"] + multiplicity*(core_upper+tail)
    main = inp["photon_polarizations"] + multiplicity*np.sum(h[:,1])
    count = inp["neutrino_flavours"]
    def effective(g):
        return count*(5.5/g)**(4/3)
    return dict(T_MeV=T, entropy_g_ideal=main, entropy_g_finite_bracket=[low,high],
                charged_per_mass=list(multiplicity*h[:,1]), Tnu_over_Tphoton=(2/main)**(1/3),
                Neff_continuum=effective(main), Neff_bracket=[effective(high),effective(low)])


def run():
    inp = read_file(HERE/"inputs.json")
    old = read_file(HERE/inp["matter"])
    matrix = read_file((HERE/inp["matter"]).parent / old["masses_from"])["internal_rung"]
    a = matrix["diagonal"]
    b = matrix["link_12"]
    c = matrix["links_13_23_squared"]**.5
    eig = np.linalg.eigvalsh([[a,b,c],[b,a,c],[c,c,a]])
    ratios=eig/eig[0]
    assert np.allclose(ratios, inp["relative_masses"])
    assert old["electron_rest_MeV"] == inp["reference_electron_mass_MeV"]
    masses = ratios*old["electron_rest_MeV"]
    T_values=inp["instantaneous_decoupling_temperature_MeV"]
    copies=inp["dirac_copies_per_mass"]
    table=[matter_at_T(T,masses,copies,inp) for T in T_values]
    light = matter_at_T(min(T_values),masses[:1],copies,inp)
    control = [matter_at_T(T,masses[:1],1,inp)["Neff_continuum"] for T in T_values]
    # Total finite-band entropy per T^3 may only be inferred here by uniform
    # comparison with continuum endpoints, not by asserting finite-band monotonicity.
    R = inp["core_cutoff_p_over_T"]
    cmin = 1-(max(T_values)*R/inp["minimum_hopping_MeV"])**2/24
    dofs=copies*inp["dirac_states_including_antiparticles"]
    core_lower = 2+dofs*sum(single_dof(m/min(T_values),R)[0] for m in masses)
    core_upper = 2+dofs*sum(single_dof(m/max(T_values),R)[2]/cmin**3+
                            NORMALIZATION*exponential_tail(R,2/pi) for m in masses)
    lo,hi=[3*(5.5/g)**(4/3) for g in (core_upper,core_lower)]
    obs=inp["independent_helium_holdout"]["published_95_interval"]
    assert hi < light["Neff_bracket"][1] < obs[0]
    assert abs(single_dof(0,R)[1]-7/8)<1e-12
    dref=2 + 3*4*2*7/8
    return dict(temperatures=table, whole_window_Neff_bound=[lo,hi],
                only_light_pair_max_Neff=light["Neff_bracket"][1],
                electron_only_control_Neff=control, ultrarelativistic_Neff=3*(5.5/dref)**(4/3),
                extra_free_radiation_at_least_for_helium_free_lower_edge=obs[0]-hi)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:assert isclose(a,b,rel_tol=2.e-10,abs_tol=1.e-12),(a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    saved=HERE/"results.json"
    res=run()
    if parser.parse_args().check:
        compare(res, read_file(saved))
        print("3674 entropy bounds passed")
    else:
        saved.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
