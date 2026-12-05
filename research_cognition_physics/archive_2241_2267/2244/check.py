"""Check published ZIP fits, nuclear branch accounting, and a prospective external trigger."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def chi2_survival(chi2, df):
    """Upper gamma recurrence, starting at one or one-half."""
    x = chi2 / 2
    a = 1 if df % 2 == 0 else .5
    prob = math.exp(-x) if a == 1 else math.erfc(math.sqrt(x))
    while a < df / 2:
        prob += math.exp(a * math.log(x) - x - math.lgamma(a + 1))
        a += 1
    return prob


def compute():
    exp = CFG["experiment"]
    nucl = CFG["nuclear_data"]
    plan = CFG["designed_holdout"]
    scale = exp["bias_V"] / exp["pair_creation_eV"]
    probs = {}
    for name, stat, df, rounded_p in exp["table1"]:
        p = chi2_survival(stat, df)
        # Table 1 rounds both chi2 and its tail probability.
        assert abs(p - rounded_p) < .002
        probs[name] = round(p, 9)
    worst = min(exp["table1"], key=lambda row: probs[row[0]])
    p_eight = min(1., len(probs) * chi2_survival(worst[1], worst[2]))
    assert chi2_survival(worst[1] - .05, worst[2]) * len(probs) < .02

    def cascade_weight(numer_sign, denom_sign):
        def raw(key, shift):
            mean, width = nucl[key]
            return mean + shift * width
        fed = raw("EC_to_level3", denom_sign) + raw("all_transitions_4_to_3", denom_sign)
        return raw("gamma_4_to_3", numer_sign) * raw("gamma_3_to_0", numer_sign) / fed / 100

    line = nucl["gamma_keV"]
    primary = line["3_to_0"][0]
    alternative = line["4_to_1"][0] + line["1_to_0"][0]
    delta = alternative - primary
    low_ge, high_ge = plan["Ge_gate_keV"]
    def complement(energy):
        return [round(energy - high_ge, 7), round(energy - low_ge, 7)]
    si = complement(primary)
    reference = primary - plan["Ge_example_keV"]
    frac = reference * plan["mean_relative_target"] / delta
    R = [reference, reference * (1 + scale)]
    # Both residuals test different coordinates, at fixed independent deposition.
    observed = (R[0] + .2, R[1] + .3)
    residual_q = observed[0] - reference
    residual_rec = observed[1] - scale * observed[0] - reference
    assert math.isclose(residual_rec + scale * residual_q, .3)
    assert math.isclose((1 - frac)*reference + frac*(reference+delta),
                        (1 + plan["mean_relative_target"]) * reference)
    ep = plan["endpoint_example"]
    assert 0 < ep["mean_loss_upper"] < ep["assumed_min_weighting_loss"] <= 1
    trap_bound = ep["mean_loss_upper"] / ep["assumed_min_weighting_loss"]
    # A mixture with deficit exactly delta on the trapped subpopulation
    # attains the upper limit. Deficit n there attains the lower one.
    for conditional_loss in (ep["assumed_min_weighting_loss"], ep["pairs"]):
        fraction = ep["mean_loss_upper"] / conditional_loss
        assert 0 <= fraction <= 1
        assert math.isclose(fraction * conditional_loss, ep["mean_loss_upper"])
    mass_ratio = exp["representative_mass_ratio"]
    neutron_max = 4*mass_ratio/(1+mass_ratio)**2 * exp["resonance_text_keV"]
    return {
        "published_spectrum_check": {
            "chi2_survival_from_rounded_table1": probs,
            "smallest_chip": worst[0], "eight_chip_Bonferroni_p": round(p_eight, 9),
            "conservative_using_half_last_chi2_digit": round(8*chi2_survival(worst[1]-.05, worst[2]),9),
            "ideal_single_183_keV_mass28_max_recoil_keV": round(neutron_max, 8),
            "fitted_apparent_recoil_scale_95pct": [round(x/100, 4) for x in exp["eta_NR_95_percent"]]},
        "evaluated_barium_all_decay_fractions": {
            "population_level3": round(sum(nucl[x][0] for x in ["EC_to_level3","all_transitions_4_to_3"])/100,8),
            "photon_3_to_0_given_level3": round(nucl["gamma_3_to_0"][0] /
                (nucl["EC_to_level3"][0]+nucl["all_transitions_4_to_3"][0]),9),
            "angle_integrated_double_gamma": round(cascade_weight(0,0),10),
            "rectangle_of_printed_halfwidths_not_confidence_interval":
                [round(cascade_weight(-1,+1),10),round(cascade_weight(+1,-1),10)],
            "unconditional_product_for_comparison": round(nucl["gamma_4_to_3"][0]*nucl["gamma_3_to_0"][0]/10000,10)},
        "prospective_Si_Ge_no_plot_points": {
            "bias_to_charge_scale": round(scale,9),
            "contained_single_383_Si_keV": si,
            "ideal_mean_total_phonon_keV_at_window_edges": [round(x*(1+scale),7) for x in si],
            "alternative_contained_356_plus_81_Si_keV": complement(alternative),
            "separation_keV": round(delta,7),
            "at_365_keV_mean_Q_keVee_and_P_keV": [round(x,7) for x in R],
            "at_365_keV_f_for_one_percent_mean_shift_two_components": round(frac,9),
            "external_tag_all_cascades_Si_energy_ceiling_keV_at_365": round(nucl["level3_keV"]-plan["Ge_example_keV"],7),
            "one_pair_trap_fraction_upper_if_minimum_weighting_gap": round(trap_bound,7)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(), ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2244 result mismatch")
    else:
        path.write_bytes(payload)
    print("2244 checked", hashlib.sha256(payload).hexdigest()[:12])
