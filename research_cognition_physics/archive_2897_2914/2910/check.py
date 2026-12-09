"""Identify the strong inverse coupling after fixing actual portal receipts."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TAU = 2 * math.pi


def read(path):
    return json.loads(path.read_bytes())


def run():
    cfg = read(HERE / "inputs.json")
    prior = HERE / cfg["portal_archive"]
    old = read(prior / "inputs.json")
    origin = prior / old["threshold_archive"]
    api = runpy.run_path(str(origin / "check.py"))
    marked = read(origin / "results.json")
    ordinary = read(prior / old["baseline"])["shared_witness"]
    weak = read(prior / old["electroweak"])
    start = weak["mu_ref_GeV"]
    ew = [4*math.pi/weak[key][0]**2 for key in ("g1_GUT", "g2")]
    spec = read(prior / old["preceding_test"])
    gate = read(HERE / cfg["gate"])
    y, overlap = old["scalar_yukawa"], old["local_overlap_GeV"]
    r, k = cfg["r"], cfg["k"]
    mc = cfg["portal_pole_GeV"]
    clock = math.pi * math.sqrt((2*gate["half_cycles"]-1)/2) / (y*overlap)
    width_unit = y*y*mc/(16*math.pi)
    pole_width = cfg["example_full_width_in_y2Mc_over_16pi"]*width_unit
    added_error = gate["slots"]*clock*old["max_width_in_single_mode_units"]*width_unit
    gate_reference = read((HERE / cfg["gate"]).with_name("results.json"))
    old_fidelity = gate_reference["full_qutrit_entanglement_test_lower_after_errors"]
    portal = dict(mass_GeV=mc, width_GeV=pole_width,
                  proper_lifetime_s=spec["hbar_GeV_s"]/pole_width,
                  gate_duration_s=clock*spec["hbar_GeV_s"],
                  four_slot_extra_error_upper=added_error,
                  original_qutrit_test_lower=old_fidelity,
                  qutrit_test_lower_after_extra_error=old_fidelity-added_error,
                  scalar_Wilson_GeV_minus2=old["scalar_Wilson_gain"]*y*y/mc**2)

    def evolve(u, six, a3):
        events = api["baseline_events"](ordinary)
        for mass, coefficients in (
                (cfg["triplet_GeV"], api["T"]), (six, api["S"]), (u, api["Z"]),
                (u, api["H"]), (u/r**2, api["ADJ"]), (mc, k*api["H"])):
            events.append((mass, coefficients, np.zeros(3)))
        return api["integrate"](start, np.array([*ew, a3]), ordinary["soft_GeV"], events, r*u)

    def a12_at_x(u, six):
        end = evolve(u, six, 10.0)[0]
        return end[0]-end[1]

    def close_first_two(u):
        trial = 1.e14
        # Increasing log(M6) by one increases A1(X)-A2(X) by 3.2/(2pi).
        return trial*math.exp(-TAU*a12_at_x(u, trial)/3.2)

    def close_with_sextet(six):
        trial = cfg["illustrative_U_anchor_GeV"]
        return trial*math.exp(TAU*a12_at_x(trial, six)/(8.4+.4*k))

    pion = read(HERE / cfg["pion"])["pion_W0_GeV2"]
    kaon = read(HERE / cfg["kaon"])["W0_GeV2"]
    forms = {"p_pi_plus":[pion], "n_pi_zero":[pion],
             "p_K_plus":[kaon["us_d"], kaon["ud_s"]],
             "n_K_zero":[kaon["ds_u"], kaon["ud_s"]]}
    mass, pion_mass, electron = spec["proton_neutral_pion_electron_GeV"]
    energy = (mass**2+electron**2-pion_mass**2)/(2*mass)
    time_unit = spec["year_s"]/spec["hbar_GeV_s"]
    kin = spec["search_lower_year"]*time_unit*energy*math.sqrt(energy**2-electron**2)/(16*math.pi*mass)
    rho, mu = electron/energy, electron/mass
    first, second = marked["marked_single_X_electron"][old["flavor"]]["electron_duql_and_qque_modulus"]
    c = portal["scalar_Wilson_GeV_minus2"]

    def witness(u, six):
        trial_end = evolve(u, six, 10.)[0]
        a3 = 10.+trial_end[1]-trial_end[2]
        end, gain_l, gain_r, minimum = evolve(u, six, a3)
        assert np.ptp(end)<1.e-11 and minimum>5 and start<mc<cfg["triplet_GeV"]<six<u
        gx = math.sqrt(4*math.pi/end[1])
        wl, wr = 1.25*gain_l, 1.25*gain_r
        gl = (gx/(r*u))**2 * wl*first
        gr = (gx/(r*u))**2 * wr*second
        electron_upper = []
        for box in (0, 1):
            w0, w1 = [row[0]+box*sum(row[1:]) for row in spec["mixed_W0_W1_abs_with_component_errors_GeV2"]]
            s0, s1 = [row[0]+box*sum(row[1:]) for row in spec["all_left_W0_W1_abs_with_component_errors_GeV2"]]
            gauge = math.hypot(gl, gr)*(w0+mu*w1)
            extra = c*math.hypot(s0, mu*s1)
            electron_upper.append(kin*(1+rho)*(gauge+extra)**2)
        contact = r*u/(gx*math.sqrt(wl))
        neutral_upper = {}
        for name, scale in marked["minimum_contact_scale_GeV_by_error"][0].items():
            form_bound = max(1+sum(map(abs,row[1:]))/abs(row[0]) for row in forms[name])
            extra = c*old["neutral_channel_norm_bound_GeV2"]
            extra *= math.sqrt(old["neutral_searches_years"][name]*time_unit/(32*math.pi))
            neutral_upper[name] = (form_bound*(scale/contact)**2+extra)**2
        assert max(electron_upper[1], *neutral_upper.values())<1.
        return dict(U_GeV=u, M6_GeV=six, MX_GeV=r*u, portal_fraction=mc/(r*u),
                    predicted_A3=a3, predicted_alpha3=1/a3, A_at_X=end.tolist(),
                    Wilson_gains=[wl,wr], electron_upper_central=electron_upper[0],
                    electron_upper_form_box=electron_upper[1], neutral_upper_form_box=neutral_upper)

    rows = []
    for h in cfg["log_U_offsets"]:
        u = cfg["illustrative_U_anchor_GeV"]*math.exp(h)
        rows.append(witness(u, close_first_two(u)))
    anchor = rows[cfg["log_U_offsets"].index(0.)]
    strong_slope = -(16.125-.375*k)/TAU
    six_slope = (8.4+.4*k)/3.2
    for h, row in zip(cfg["log_U_offsets"], rows):
        assert abs(row["predicted_A3"]-anchor["predicted_A3"]-strong_slope*h)<1.e-12
        assert abs(math.log(row["M6_GeV"]/anchor["M6_GeV"])-six_slope*h)<1.e-12
    sextet = cfg["independent_sextet_example_GeV"]
    eps = cfg["relative_sextet_readout_half_log_width"]
    independent = [witness(close_with_sextet(six), six) for six in
                   (sextet*math.exp(-eps), sextet, sextet*math.exp(eps))]
    half_width = abs(strong_slope/six_slope)*eps
    assert abs(abs(independent[2]["predicted_A3"]-independent[0]["predicted_A3"])/2-half_width)<1.e-12
    # Archived five-flavor extraction is opened only after the spectra and predictions are frozen.
    lattice = read(prior / old["strong"])
    mt = lattice["top_MS_matching_GeV"][0]
    five_flavor = 1/(independent[1]["predicted_A3"]-math.log(mt/start)/(3*math.pi))
    comparison = dict(top_MS_matching_GeV=mt, conditional_alpha3_5f=five_flavor,
                      archived_ALPHA_5f=lattice["strong_lattice_5f"]["ALPHA_2026"])
    return dict(low_scale_GeV=start, fixed_inverse_electroweak=ew, portal=portal,
                d_log_M6_d_log_U=six_slope, d_A3_d_log_U=strong_slope,
                same_port_rows=rows, extra_sextet_example_low_center_high=independent,
                extra_sextet_half_width_A3=half_width, post_solve_flavor_conversion=comparison)


def same(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a, b, rel_tol=5.e-12, abs_tol=1.e-80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = HERE / "results.json"
    if args.write:
        with target.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(result, read(target))
    print("A3:", [row["predicted_A3"] for row in result["same_port_rows"]])
