"""Finite pion-recoil channels of one frozen scalar. Run with --check to compare the saved record."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def two_body(parent, pion, lepton):
    energy = (parent**2 + lepton**2 - pion**2) / (2 * parent)
    momentum = math.sqrt((energy - lepton) * (energy + lepton))
    pion_energy = math.hypot(momentum, pion)
    assert abs(energy + pion_energy - parent) < 1e-14
    return dict(energy=energy, momentum=momentum, pion_energy=pion_energy,
                k=momentum * energy / (16 * math.pi * parent))


def spin_bounds(parent, lepton, energy, form_ratio_max):
    # Single left operator, opposite external chirality from W1 needs a lepton mass.
    r = lepton / energy
    z = lepton / parent * form_ratio_max
    return (1.0 - 2 * r * z, 1.0 + z*z + 2 * r * z)


def cone_response(angle):
    lower = math.cos(math.radians(angle))
    roots, weights = np.polynomial.legendre.leggauss(8)
    acceptance = 1 - lower
    projectors = [np.zeros((2,2), dtype=complex) for _ in range(2)]
    for sign in (-1, 1):
        for node, weight in zip(roots, weights):
            z = sign * ((1 + lower) + (1 - lower)*node) / 2
            for phi in np.arange(12) * math.tau/12:
                xy = math.sqrt(1-z*z) * np.exp(1j*phi)
                axis = np.array([[z, xy.conjugate()], [xy, -z]])
                for i, helicity in enumerate((-1, 1)):
                    # Each helicity independently normalized to unit response on the whole sphere.
                    projectors[i] += (np.eye(2) + helicity * axis) * weight*(1-lower)/48
    residual = max(np.linalg.norm(mat - acceptance*np.eye(2), ord=2) for mat in projectors)
    assert residual < 5e-15
    return acceptance


def main_result():
    a = load(HERE / "inputs.json")
    old = load(STAGE / "../archive_2824_2842/2842/results.json")["electron_box_alternative"]
    mass = a["scalar_mass_GeV"]
    c = 2 * a["y"]**2 / mass**2
    assert math.isclose(c, old["Wilson_GeV_minus2"], rel_tol=2e-12)
    mp, mn, mpi, me = [a[k] for k in ("proton_GeV","neutron_GeV","pion_GeV","electron_GeV")]
    p = two_body(mp, mpi, me)
    n = two_body(mn, mpi, 0.)
    n_heaviest = two_body(mn, mpi, a["light_mass_max_GeV"])
    W = a["W0_GeV2"]
    wmin, wmax = W - sum(a["W0_box"]), W + sum(a["W0_box"])
    vud = a["Vud"]
    d = a["neutral_over_charged_amplitude_tolerance"]
    # This is a simultaneous envelope, not independent draws of W0 for each nucleon.
    ratio_form = (a["W1_abs_GeV2"] + sum(a["W1_box"])) / (wmin*(1-d))
    S_p = spin_bounds(mp, me, p["energy"], ratio_form)
    S_n = spin_bounds(mn, a["light_mass_max_GeV"], n["energy"], ratio_form)
    kp_ratio = n["k"]/p["k"]
    # Direct interval without floating-point subtraction at m_nu/E~10^-10.
    # k(mu)/k(0)=(1+mu²/(mn²-mpi²))*sqrt(1-2mu²(mn²+mpi²)/D²+mu⁴/D²).
    # For mu<=registered max the relative change is below 1e-15.
    D = mn*mn - mpi*mpi
    mu2 = a["light_mass_max_GeV"]**2
    small_k_bound = 4*mu2 * (mn*mn + mpi*mpi) / D**2
    assert small_k_bound < 1e-15 and abs(n_heaviest["k"]/n["k"]-1)<1e-15
    factors = (1-1e-15, 1+1e-15)
    central_ratio = vud*vud * kp_ratio
    ratio_interval = [central_ratio*(1-d)**2*factors[0]*S_n[0]/S_p[1],
                      central_ratio*(1+d)**2*factors[1]*S_n[1]/S_p[0]]
    p_width = p["k"]*(c*W)**2
    width = {"p": p_width, "n": p_width*central_ratio}
    proton_box = [p["k"]*(c*wmin)**2*S_p[0], p["k"]*(c*wmax)**2*S_p[1]]
    neutron_box = [n["k"]*(c*vud*wmin*(1-d))**2*factors[0]*S_n[0],
                   n["k"]*(c*vud*wmax*(1+d))**2*factors[1]*S_n[1]]
    hbar = a["hbar_GeV_s"]
    yr = a["year_s"]
    t = a["proper_watch_s"]
    beta = a["neutron_beta_lifetime_s"]
    solid = cone_response(a["cone_half_angle_deg"])
    # Here only ordinary beta competes. X changes the BNV amplitude itself, see interference_bound.
    watch_n = -beta * math.expm1(-t / beta)
    watch_p = t
    geometry_tag = solid * a["two_photon_branch_and_common_efficiency"]
    probs = {"p": p_width/hbar*watch_p*geometry_tag,
             "n": width["n"]/hbar*watch_n*geometry_tag}
    assert 0 < probs["n"] < probs["p"] < 1e-95
    x_limits = a["gauge_baseline"]
    old_gauge = load(STAGE / "../archive_2824_2842/2841/independent_results.json")["same_endpoint_scalar_f_one_e_minus_six"]
    assert old_gauge["central_combined_lower"] > x_limits["p"]["min_central_ratio"] + 0.01
    assert old_gauge["neutral_central_gauge_rates"]["n_pi_zero"] > x_limits["n"]["min_central_ratio"]
    ratios = {}
    for label, gmax in (("p", proton_box[1]), ("n", neutron_box[1])):
        gmin = x_limits[label]["min_central_ratio"]*hbar/(yr*x_limits[label]["reference_lifetime_yr"])
        r = math.sqrt(gmax/gmin)
        watch = watch_p if label == "p" else watch_n
        combined_lower = gmin/hbar * watch * geometry_tag * (1-r)**2
        ratios[label] = dict(gauge_width_floor_GeV=gmin, scalar_norm_over_full_gauge_max=r,
                             relative_rate_change_max=2*r+r*r,
                             central_inclusive_tag_probability_lower_at_declared_survival=combined_lower)
    assert max(val["relative_rate_change_max"] for val in ratios.values()) < 1e-26
    assert min(ratio_interval)>0.85 and max(ratio_interval)<1.1
    return dict(scalar_Wilson_GeV_minus2=c, charged_two_body_GeV=p,
                neutral_massless_two_body_GeV=n, finite_neutral_mass_relative_k_bound=small_k_bound,
                same_helicity_form_ratio_upper=ratio_form, proton_spin_factor=S_p, neutron_spin_factor=S_n,
                leading_common_form_scalar_ratio=central_ratio, conditional_inclusive_ratio_box=ratio_interval,
                leading_widths_GeV=width, scalar_widths_box_GeV=dict(p=proton_box,n=neutron_box),
                leading_partial_lifetimes_year={key:hbar/(value*yr) for key,value in width.items()},
                neutron_scalar_probability_before_beta=width["n"]*beta/hbar,
                paired_cone_efficiency=solid, common_pion_tag_efficiency=geometry_tag,
                accepted_scalar_quadratic_weight_per_prepared_target=probs,
                effective_neutron_watch_s=watch_n,
                independent_targets_log10_for_95pct_one_ideal_scalar_event={
                    key:math.log10(math.log(0.05)/math.log1p(-val)) for key,val in probs.items()},
                gauge_interference_bound_at_central_benchmark=ratios)


def same(x,y):
    if isinstance(x,dict):
        return isinstance(y,dict) and x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-300)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    results=main_result()
    dest=HERE/"results.json"
    if args.check:
        assert same(results,load(dest))
        print("2849 PASS")
    else:
        with dest.open("w",encoding="utf-8") as out:
            json.dump(results,out,ensure_ascii=False,indent=2)
            out.write("\n")

