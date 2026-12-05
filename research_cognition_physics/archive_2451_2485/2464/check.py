"""Two named AlMn electron reservoirs: inference from mean temperatures."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rounded(value):
    return round(value, 9)


def run():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    coeff = inputs["drain_volume_m3"] * inputs["Sigma_W_per_m3_K6"] * 1e15
    power = lambda temperature, bath: coeff * (temperature**6 - bath**6)
    conditional_scales = []
    for bath, contrast, source_nw in inputs["text_observations_bath_K_abs_contrast_K_injected_nW"]:
        nominal = power(bath + contrast, bath)
        conditional_scales.append(dict(bath_K=bath, quoted_magnitude_K=contrast,
              quoted_source_nW=source_nw, nominal_min_eph_contrast_fW=rounded(nominal),
              scale_to_input_not_efficiency=rounded(nominal / (1e6 * source_nw))))

    trial = inputs["illustrative_test_not_observed"]
    bath, hot, cold, cap = [trial[k] for k in ("bath_K", "hot_K", "cold_mean_K", "rare_temperature_K")]
    chance = (cold - bath) / (cap - bath)
    hot_power = power(hot, bath)
    regular_cold = power(cold, bath)
    rare_cold = chance * power(cap, bath)
    assert 0 < chance < 1 and math.isclose((1-chance)*bath + chance*cap, cold)
    assert regular_cold < hot_power < rare_cold
    cold_variance = chance * (1 - chance) * (cap - bath)**2
    assert 0 <= rare_cold - regular_cold <= coeff * 15 * cap**4 * cold_variance

    alternatives = []
    for off_h, off_c in trial["net_backgrounds_fW"]:
        arrival_h, arrival_c = hot_power - off_h, regular_cold - off_c
        assert min(arrival_h, arrival_c) > 0
        alternatives.append(dict(net_other_inputs_fW=[off_h, off_c],
                     arriving_from_two_branches_fW=[rounded(arrival_h), rounded(arrival_c)],
                     total_fW=rounded(arrival_h + arrival_c), difference_fW=rounded(arrival_h - arrival_c)))
    assert alternatives[0]["total_fW"] == alternatives[1]["total_fW"]
    assert alternatives[0]["difference_fW"] > 0 > alternatives[1]["difference_fW"]

    # Test the differential inequality directly for unmatched electron-phonon
    # coefficients and any intervening independently confirmed zero contrast.
    for k_hot in (0.92, 1., 1.11):
        for k_cold in (0.96, 1., 1.09):
            for u in (0., .25, .75, 1.):
                common = cold + u * (hot - cold)
                differential = k_hot*(power(hot,bath) - power(common,bath)) + k_cold*(power(common,bath) - regular_cold)
                lower = min(k_hot,k_cold) * power(bath + hot-cold, bath)
                assert differential + 1e-10 >= lower
    bounds = []
    for limit in (.5, .6):
        max_sd = math.sqrt(((bath + .004)**6 - bath**6) / (15 * limit**4))
        bounds.append(dict(calibrated_max_K=limit, sufficient_cold_rms_mK=rounded(max_sd*1000)))
    return dict(eph_fW_per_K6=rounded(coeff), conditional_nominal_scales=conditional_scales,
              example_with_same_mean_temperatures=dict(hot_K=hot, cold_mean_K=cold,
              rare_hot_fraction=rounded(chance), cold_temperature_rms_mK=rounded(1000*math.sqrt(cold_variance)),
              quiet_eph_difference_fW=rounded(hot_power-regular_cold),
              intermittent_eph_difference_fW=rounded(hot_power-rare_cold)),
              stable_temperature_certificates=bounds, same_total_different_recipient=alternatives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    data = (json.dumps(result, indent=2) + "\n").encode("utf-8")
    out = HERE / "results.json"
    if parser.parse_args().check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
