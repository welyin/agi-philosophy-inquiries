"""Reproduce the neutral-atom ledger and the independent third capture window."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def separation_degrees(first, second):
    a, z = map(math.radians, first)
    b, w = map(math.radians, second)
    return math.degrees(math.acos(math.cos(z) * math.cos(w) +
                                  math.sin(z) * math.sin(w) * math.cos(a-b)))


def results(inp):
    m = inp["atomic_mass_u"]
    scale = inp["u_MeV"]
    delta = (m["n"]-m["H"]) * scale
    b_h = (2*m["H"]-m["D"]) * scale
    b_li = (m["H"]+m["Li6"]-m["T"]-m["He4"]) * scale
    q_h, q_li = b_h+delta, b_li+delta
    assert math.isclose(q_h, (m["n"]+m["H"]-m["D"])*scale, abs_tol=1e-12)
    photon_h = q_h-q_h*q_h/(2*(m["n"]+m["H"])*scale)
    s, exp = inp["demonstration"], inp["PROSPECT_I"]
    w, tau, f = s["equal_window_us"], s["time_constant_us"], s["Li_fraction_in_two_capture_model"]
    x = math.exp(-w/tau)
    mean_q = q_h+f*(q_li-q_h)
    increments = [mean_q*(1-x)*x**i for i in range(3)]
    cumulative = [sum(increments[:i+1]) for i in range(3)]
    x1, x2 = s["alternative_survivals"]
    weights = [(x2-x)/(x2-x1), (x-x1)/(x2-x1)]
    populations_unnormalized = [increments[0]*z/(1-surv)
                                for z, surv in zip(weights, (x1, x2))]
    alt_q = sum(populations_unnormalized)
    populations = [v/alt_q for v in populations_unnormalized]
    alt_f = (alt_q-q_h)/(q_li-q_h)
    alt_g = [sum(p*alt_q*(1-surv)*surv**i
                 for p, surv in zip(populations, (x1, x2))) for i in range(3)]
    for i in (0, 1):
        assert math.isclose(increments[i], alt_g[i])
    assert 0 < alt_f < 1
    excess = alt_g[2]-increments[2]
    assert math.isclose(excess, increments[0]*(x-x1)*(x2-x))
    efficiency = mean_q/q_li
    for j in range(1, 15):
        assert math.isclose(mean_q*(1-x**j), efficiency*q_li*(1-x**j))
    beam_error = s["max_energy_MeV"]*(1-math.cos(math.radians(s["cone_halfangle_deg"])))
    gap = b_li-b_h
    deposited_h = s["available_energy_MeV"]+b_h
    escaping = gap/2
    initial_li = s["available_energy_MeV"]-escaping
    deposited_li = initial_li+b_li-escaping
    assert math.isclose(deposited_h, deposited_li)
    assert math.isclose(initial_li+escaping, s["available_energy_MeV"])
    D = alt_g[0]*alt_g[2]-alt_g[1]**2
    discrim_tol = D/(alt_g[0]+alt_g[2]+2*alt_g[1])
    assert D > 0 and 0 < efficiency < 1
    return {
        "mass_ledger_MeV":{"n_minus_H":delta,"net_H":b_h,"net_Li":b_li,
                           "difference":gap,"capture_H":q_h,"capture_Li":q_li,
                           "gamma_H_at_rest_neutral_atom_approx":photon_h},
        "real_sample_cross_checks":{
            "position_mean_length_mm":math.dist(exp["unbiased_displacements_mm"], [0, 0, 0]),
            "published_beam_survey_separation_deg":separation_degrees(
                exp["published_direction_deg"],exp["detector_to_beam_survey_deg"]),
            "net_Li_selected_mass_term_equivalent_J":exp["direction_sample_net"]*b_li*inp["MeV_J"],
            "example_single_6MeV_incoming_momentum_kg_m_s":s["available_energy_MeV"]*inp["MeV_J"]/inp["c_m_s"]},
        "coincident_receipt":{
            "cone_upper_shift_MeV":beam_error,
            "minimum_separation_fixed_axis_after_loss_and_errors_MeV":gap-beam_error-
                2*s["max_unseen_radiation_MeV"]-2*s["meter_error_on_difference_MeV"],
            "backwards_escape_counterexample":{"H_input":s["available_energy_MeV"],
                "Li_input":initial_li,"Li_escaped":escaping,"identical_deposited_MeV":deposited_li,
                "identical_c_times_impulse_MeV":initial_li+escaping}},
        "equal_time_windows":{"x":x,"mean_capture_release_MeV":mean_q,"increments_MeV":increments,
            "cumulative_Y_MeV":cumulative,"unsubtracted_mean_Z_MeV":[y-delta for y in cumulative],
            "third_prediction_MeV":cumulative[1]+increments[1]**2/increments[0]},
        "same_first_two_windows":{"survival_classes":list((x1,x2)),"population_weights":populations,
            "Li_fraction":alt_f,"increments_MeV":alt_g,"third_excess_MeV":excess,
            "Hankel_gap_MeV2":D,"strict_error_threshold_per_increment_MeV":discrim_tol},
        "same_all_mean_windows":{"fraction_active_Li_only":efficiency,
            "permanently_dark_fraction":1-efficiency,
            "H_fraction_all_starts_alternative":0,"H_fraction_all_starts_reference":1-f}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = results(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8-sig")))
    def stable(v):
        if isinstance(v, dict):
            return {k: stable(w) for k, w in v.items()}
        if isinstance(v, list):
            return [stable(w) for w in v]
        return float(f"{v:.12g}") if isinstance(v, float) else v
    output = json.dumps(stable(raw), indent=2, ensure_ascii=False, sort_keys=True)+"\n"
    out = ROOT / "results.json"
    if args.check:
        if out.read_text(encoding="utf-8-sig") != output:
            raise SystemExit("2617 results mismatch")
    else:
        out.write_bytes(output.encode("utf-8"))
    print("2617", hashlib.sha256(output.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
