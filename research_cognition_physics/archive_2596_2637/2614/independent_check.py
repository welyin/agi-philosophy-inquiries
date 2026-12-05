"""Replay the finite, number-conserving reference for the signed null packet."""
import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def entropy_binary(probability):
    return -sum(x * math.log2(x) for x in (probability, 1 - probability) if x > 0)


def split_trial(sign, report, t, r, pump):
    # Signal amplitudes are measured in the incident amplitude. Pump carries report sign.
    signal = t * sign - r * pump * report
    bank = r * sign + t * pump * report
    assert abs(signal**2 + bank**2 - (1 + pump**2)) < 2e-13
    return signal, bank


def evaluate(t, p, pump):
    r = math.sqrt(1 - t*t)
    rows = []
    # Symmetry allows conditioning on report + for a fair source, no lost report.
    for sign, probability in [(1, 1-p), (-1, p)]:
        signal, bank = split_trial(sign, 1, t, r, pump)
        rows.append((probability, signal, bank))
    signal_mean = sum(w*s for w,s,b in rows)
    bank_mean = sum(w*b for w,s,b in rows)
    signal_energy = sum(w*s*s for w,s,b in rows)
    bank_energy = sum(w*b*b for w,s,b in rows)
    return {
        "pump_input_E": pump**2,
        "signal_residual_E": signal_energy,
        "signal_signed_mean_amplitude": signal_mean,
        "bank_net_gain_E": bank_energy-pump**2,
        "bank_gain_mean_field_E": bank_mean**2-pump**2,
        "bank_conditional_variance_E": bank_energy-bank_mean**2,
        "bank_net_gain_E_if_correct": rows[0][2]**2-pump**2,
        "bank_net_gain_E_if_incorrect": rows[1][2]**2-pump**2,
    }


def round_values(value):
    if isinstance(value, dict):
        return {key: round_values(child) for key,child in value.items()}
    if isinstance(value, list):
        return [round_values(child) for child in value]
    if isinstance(value, float):
        result = round(value, 11)
        return 0.0 if result == 0.0 else result
    return value


def calculate():
    p = .1
    visibility = 1-2*p
    n_signal = 1.0
    r = .2
    t = math.sqrt(1-r*r)
    ideal = 1-visibility**2
    matched = evaluate(t, p, t*visibility/r)
    assert math.isclose(matched["signal_residual_E"],t*t*ideal)
    assert math.isclose(matched["bank_gain_mean_field_E"],visibility**2)
    assert math.isclose(matched["bank_conditional_variance_E"],r*r*ideal)
    assert math.isclose(matched["bank_net_gain_E"],1-t*t*ideal)
    equal_stress = [evaluate(t, p, (t*visibility+x*r*math.sqrt(ideal))/r) for x in (-1,1)]
    for branch in equal_stress:
        assert math.isclose(branch["signal_residual_E"],ideal)
    assert equal_stress[0]["signal_signed_mean_amplitude"] > 0
    assert equal_stress[1]["signal_signed_mean_amplitude"] < 0
    overlap_bank = math.exp(-2*r*r*n_signal)
    overlap_signal = math.exp(-2*t*t*n_signal)
    assert math.isclose(overlap_bank*overlap_signal, math.exp(-2*n_signal))
    small_eigenvalue = (1-math.sqrt(1-4*p*(1-p)*(1-overlap_bank**2)))/2
    distinguish_B = math.sqrt(1-overlap_bank**2)
    ideal_gains = [1-(s-visibility)**2 for s in (1,-1)]
    all_input_output = []
    for p_test in (.001,.17,.5,.78,.999):
        for t_test in (.05,.3,.7,.96,.9995):
            r_test = math.sqrt(1-t_test*t_test)
            pump_test = t_test*(1-2*p_test)/r_test
            case = evaluate(t_test, p_test, pump_test)
            all_input_output.append(abs(case["bank_net_gain_E"]+case["signal_residual_E"]-1))
    assert max(all_input_output) < 8e-12
    return round_values({
        "round":2614, "scope":"independent finite passive pump; predictions",
        "read_error":p, "mean_input_photons":n_signal, "t2":t*t, "r2":r*r,
        "ideal_transmitted_fraction":ideal, "ideal_bank_gain_per_correct_or_wrong":ideal_gains,
        "matched_pump":matched, "equal_stress_different_conditional_field":equal_stress,
        "residual_signal_coherent_overlap":overlap_signal,
        "bank_coherent_overlap":overlap_bank,
        "bank_equal_prior_trace_distance":distinguish_B,
        "bank_report_conditional_Holevo_bits":entropy_binary(small_eigenvalue),
        "bank_unread_history_visibility_factor":overlap_bank,
        "signal_fidelity_with_ideal_per_correct_wrong":[math.exp(-n_signal*(1-t)**2*(s-visibility)**2) for s in (1,-1)],
        "cross_checks_other_p_t":len(all_input_output)
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    canonical = json.dumps(calculate(), ensure_ascii=False, sort_keys=True, indent=2)+"\n"
    archive = ROOT/"independent_results.json"
    if args.check:
        if archive.read_text(encoding="utf-8") != canonical:
            raise SystemExit("2614 independent results differ")
    else:
        archive.write_text(canonical, encoding="utf-8")
    signature = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    print("2614 independent OK", signature)
