"""3736: finite-efficiency weak-coherent benchmarks for the actual four inputs."""

import argparse
import json
import math
from pathlib import Path


def chance(n, mean):
    return math.exp(-mean) * mean**n / math.factorial(n)


def estimation_ceiling(mean, reporting_rate):
    # For uniformly random polarizations, accept first the sectors of greatest fidelity.
    remaining = reporting_rate
    weighted = 0.0
    for n in range(24, -1, -1):
        accepted = min(chance(n, mean), remaining)
        weighted += (n + 1) / (n + 2) * accepted
        remaining -= accepted
        if remaining <= 0:
            return {"lowest_accepted_n": n, "fidelity": weighted / reporting_rate}
    raise ValueError("impossible reporting rate")


def conditional_decoy_plan(prob_null, prob_signal):
    # Conditional on K total successes in equally exposed Poissonized arms.
    for count in range(1, 600):
        null = 0.0
        alt = 0.0
        for cutoff in range(count, -1, -1):
            null += math.comb(count, cutoff) * prob_null**cutoff * (1 - prob_null)**(count-cutoff)
            alt += math.comb(count, cutoff) * prob_signal**cutoff * (1 - prob_signal)**(count-cutoff)
            if null <= .01 and alt >= .9:
                return {"pooled_successes": count, "min_decoy_successes": cutoff,
                        "false_positive": null, "power_if_only_one_photon": alt}
            if null > .01:
                break
    raise RuntimeError("sample cap")


def gram_spectrum_check():
    s = 1 / math.sqrt(2)
    vectors = ((1, 0), (0, 1), (s, s), (s, 1j*s))
    gram = [[sum(x.conjugate()*y for x, y in zip(a, b))**3 for b in vectors] for a in vectors]
    eigenvalues = [(1-s)/2, (1+s)/2, 1.5, 1.5]
    power = gram
    for exponent in range(1, 5):
        trace = sum(power[i][i] for i in range(4))
        assert abs(trace - sum(v**exponent for v in eigenvalues)) < 2e-13
        power = [[sum(power[i][k] * gram[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    return eigenvalues


def four_polarizations():
    # Author data Fig.3. Use fractions from the workbook; the H caption denominator differs.
    f_h, f_v, f_d, f_l = 90/109, 5/6, .69, 70/99
    x, y = 2*f_d-1, 2*f_l-1
    zh, zv = 2*f_h-1, 1-2*f_v
    z, drift = (zh-zv)/2, (zh+zv)/2
    radii = [math.sqrt(x*x+y*y+a*a) for a in (zh, zv)]
    assert max(radii) < 1
    # Two 2x2 blocks of the normalized Choi state and its partial transpose.
    choi_min = min((1+sign*z - math.hypot(drift, x+sign*y))/4 for sign in (1,-1))
    pt_min = min((1+sign*z - math.hypot(drift, x-sign*y))/4 for sign in (1,-1))
    assert pt_min < 0 < choi_min
    reconstructed = [(1+z+drift)/2, (1+z-drift)/2, (1+x)/2, (1+y)/2]
    assert all(abs(a-b)<1e-15 for a,b in zip(reconstructed,(f_h,f_v,f_d,f_l)))
    return {"H_V_D_L_observed": [f_h, f_v, f_d, f_l], "EB_output_Bloch_on_H_and_V": [[x,y,zh],[x,y,zv]],
            "EB_Bloch_radii": radii, "EB_Bell_overlap": (1+z)/4,
            "nonEB_diagonal_T": [x,y,z], "nonEB_z_drift": drift,
            "nonEB_choi_min": choi_min, "nonEB_partial_transpose_min": pt_min,
            "nonEB_Bell_overlap": (1+x+y+z)/4,
            "nonEB_minus_EB_for_A_R_predicted_fidelities": [x,y]}


def calculate():
    mean = 6.6 * .012 * (.62 * .2 * .5)
    optical = .062 * .9
    readout = .026 * optical
    readout_with_survival = readout * math.exp(-100 / 1300)
    triples = 4.3e-9
    decoy = mean/2
    poisson_factor = math.exp(mean-decoy)
    ratio0, ratio1 = poisson_factor/4, poisson_factor/2
    decoy_plan = conditional_decoy_plan(ratio0/(1+ratio0), ratio1/(1+ratio1))
    eigenvalues = gram_spectrum_check()
    n2, n3 = chance(2, mean), chance(3, mean)
    conditionally_accepted = [estimation_ceiling(mean, triples / eta) for eta in (1, readout_with_survival)]
    assert conditionally_accepted[0]["lowest_accepted_n"] == 3
    assert conditionally_accepted[1]["lowest_accepted_n"] == 2
    assert n2 * readout_with_survival > triples > n3 * eigenvalues[0]
    return {"four_measured_scores_two_channels": four_polarizations(),
            "input_mean_in_Fig3_simulation_at_WCS_mode": mean, "measured_triple_per_attempt": triples,
            "P2": n2, "P3": n3, "P_n_gt_24_upper": chance(25, mean)/(1-mean/26),
            "assumed_independent_readout_no_storage_loss": readout,
            "assumed_independent_readout_including_shorter_T1": readout_with_survival,
            "minimum_readability_for_two_photon_only": triples/n2,
            "two_photon_only_available_triple_rate_with_read_model": n2 * readout_with_survival,
            "two_photon_only_required_accept_fraction_with_read_model": triples/(n2*readout_with_survival),
            "uniform_polarization_optimal_full_record_black_box": conditionally_accepted[0],
            "uniform_polarization_optimal_separately_fixed_readout": conditionally_accepted[1],
            "three_photon_four_state_gram_eigenvalues": eigenvalues,
            "unambiguous_four_labels_three_photon_only_before_readout": n3*eigenvalues[0],
            "half_intensity_decoy_zero_background": {"mean": decoy, "max_Qdecoy_over_Qsignal_if_Y1_zero": ratio0,
                 "Qdecoy_over_Qsignal_if_only_Y1": ratio1, **decoy_plan},
            "false_or_unrestricted_fraction_limit_at_0p75": (0.75-2/3)/(1-2/3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    results = calculate()
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != results:
            raise SystemExit("3736 independent mismatch")
        print("3736 independent OK")
    else:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
