"""Single-current o-Ps annihilation, counted decays and soft-optics window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def increasing_root(fn, target, low, high):
    assert fn(low) < target < fn(high)
    for _ in range(65):
        mid = (low+high)/2
        if fn(mid)<target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def electronic_deposit(t, data, alpha, me, window):
    """Free target electrons, fixed tracks, infrared cutoff; no detector response."""
    target = data["transfer_example"]
    energy = me*(1-alpha**2/8)
    mass = t*me
    beta2 = 1-(mass/energy)**2
    tmax = 2*me*(energy**2-mass**2)/(mass**2+2*me*energy+me**2)
    recoil = 1/energy + mass**2/(2*me*energy**2)
    column = (2*target["path_cm_each"]*target["rho_g_cm3"]
              *target["avogadro"]*target["electrons_per_molecule"]/target["molar_mass_g"])
    prefactor = 2*math.pi*target["electron_radius_cm"]**2*me*column*t*t/beta2
    tmin = target["low_transfer_keV"]
    mean = prefactor*(math.log(tmax/tmin)-recoil*(tmax-tmin))
    above = prefactor*(1/window-1/tmax-recoil*math.log(tmax/window))
    return {"max_recoil_single_electron_keV":tmax,"mean_included_deposit_keV":mean,
            "expected_hard_collisions_above_window":above}


def anomaly_calculator(alpha, order):
    nodes, weights = leggauss(order)
    u, w = (nodes+1)/2,weights/2
    x = (1-np.cos(math.pi*u))/2
    wx = math.pi*np.sin(math.pi*u)*w/2
    v = u*u/2
    outer = wx*(1-x)
    inner = 2*u*w*(1-2*v)**2/4
    qfactor = (x*x/(1-x))[:,None] * (v*(1-v))[None,:]

    def shift(t):
        return float(2*(alpha*t/math.pi)**2*(outer @ np.log1p(qfactor/t**2) @ inner))
    return shift


def compute(data):
    alpha = 1/data["alpha_inverse"]
    me = data["electron_keV"]
    atom = data["aerogel"]
    optics = data["optics"]
    n90 = -math.log1p(-atom["confidence"])
    exposure = atom["tagged_oPs"]*atom["zero_signal_efficiency"]
    assert atom["observed"]==0
    assert abs(n90/exposure-atom["published_limit"]) < 5e-9
    endpoint = 1-alpha**2/8
    norm = 3*math.pi/(8*alpha*(math.pi**2-9))

    def branching(t):
        rho = norm*t*t*max(0.,1-(t/endpoint)**2)**1.5
        return rho/(1+rho)

    def branch_from_widths(t):
        psi2 = (me*alpha/2)**3/math.pi
        beta = math.sqrt(max(0.,1-(t/endpoint)**2))
        # At threshold spin-averaged sigma*v = pi*alpha^2 R/me^2,
        # and only three of the four incoming spin states annihilate.
        scalar_width = 2*psi2*(4/3)*math.pi*alpha**2/me**2*(t*t*beta**3/4)
        three_photons = 2*(math.pi**2-9)*alpha**6*me/(9*math.pi)
        return scalar_width/(scalar_width+three_photons)

    compare = json.loads((HERE.parent/"3351"/"results.json").read_bytes())
    max_shift = (compare["rows"]["ordinary"]["measurement_minus_prediction"]
                 +3*compare["ordinary_joint_standard_uncertainty"])
    magnetic = anomaly_calculator(alpha,data["quadrature_order"])
    g_upper = increasing_root(magnetic,max_shift,1e-4,0.03)
    assert math.isclose(magnetic(.001),compare["rows"]["optical_match_relaxed_charge"]["scalar_anomaly"],
                        rel_tol=2e-7)
    small_root = increasing_root(branching,atom["published_limit"],0,g_upper)
    vacuum_root = increasing_root(branching,data["vacuum_direct_limit"],0,g_upper)
    lower = max(optics["photon_energy_in_me"]/optics["photon_mass_caps"][0],
                optics["field_in_electron_critical"]/optics["field_ratio_cap"])
    bound_by_acceptance = {str(rel):increasing_root(branching,atom["published_limit"]/rel,0,g_upper)
                           for rel in (1,.8,.1,.01)}
    rows = []
    for t in [*data["mass_charge_scales"],lower,small_root]:
        br = branching(t)
        assert math.isclose(br,branch_from_widths(t),rel_tol=3e-14)
        rows.append({"t":t,"mass_eV":t*me*1000,"BR_direct":br,"expected_accepted_if_dark":exposure*br,
                     "relative_acceptance_needed_aerogel":atom["published_limit"]/br,
                     "relative_acceptance_needed_vacuum":data["vacuum_direct_limit"]/br,
                     "soft_energy_ratio":optics["photon_energy_in_me"]/t,
                     "magnetic_field_ratio":optics["field_in_electron_critical"]/t,
                     "ae_extra":magnetic(t),"N_for_zero_background_90_at_same_efficiency":
                         n90/(atom["zero_signal_efficiency"]*br),
                     **electronic_deposit(t,data,alpha,me,atom["window_keV"])})
    return {"pair_ratio_coefficient":norm,"pair_threshold_t":endpoint,
            "aerogel_effective_exposure":exposure,"poisson90":n90,
            "recovered_90_limit":n90/exposure,"light_t_upper_aerogel_assuming_dark":small_root,
            "light_t_upper_vacuum_assuming_dark":vacuum_root,
            "light_t_uppers_given_acceptance_ratio":bound_by_acceptance,
            "g2_3width_upper_t_leading":g_upper,
            "soft_t_lower_bounds":[optics["photon_energy_in_me"]/e for e in optics["photon_mass_caps"]],
            "test_rows":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-22)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE/"inputs.json").read_bytes()))
    out = HERE/"results.json"
    if args.check:
        assert same(result,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3354: vector-current normalization, recoil, invisible counts, charge-mass window verified")
