"""Printed europium reversal, conditional recoil-line moments and material controls."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())


def recoil(gamma, neutrino, width):
    # When energies are in keV and Mc² in MeV, these products give eV.
    constants = DATA["calculation_constants"]
    mass = constants["mass_number_proxy"] * constants["amu_MeV_approx"]
    deficit = gamma**2 / mass
    doppler = gamma * neutrino / mass
    near, far = deficit - doppler, deficit + doppler
    # Integral in detuning, not in angle. atan2 retains accuracy for narrow wings.
    detuning_integral = math.atan2(2*doppler*width, near*far + width**2) / width
    mean_line = detuning_integral / (2*doppler)
    mean_cos = (deficit - math.log((far**2 + width**2)/(near**2 + width**2))
                / (2*detuning_integral)) / doppler
    stopped_line = 1/(deficit**2 + width**2)
    n = 20000
    angles = [-1 + (2*i+1)/n for i in range(n)]
    weights = [1/((deficit - doppler*x)**2 + width**2) for x in angles]
    assert abs(mean_cos - math.fsum(x*w for x,w in zip(angles, weights))
               / math.fsum(weights)) < 3e-7
    assert abs(math.fsum(weights)/n/mean_line - 1) < 2e-6
    ratio = DATA["Grodzins_1958_no_magnet"]["liquid_over_solid_cross_section_approximately"]
    a = stopped_line / mean_line
    f = (1/ratio - a) / (1-a)
    assert 0 <= f <= 1
    relative_polarization = ratio*f
    assert abs((f + (1-f)*a)*ratio - 1) < 1e-12
    return {"deficit_eV":deficit, "max_Doppler_eV":doppler, "remaining_forward_gap_eV":near,
            "effective_half_width_eV":width, "gap_in_effective_half_widths":near/width,
            "conditional_ballistic_mean_cosine":mean_cos,
            "stopped_over_ballistic_yield":a, "model_ballistic_fraction_of_solid":f,
            "model_solid_over_liquid_polarization":relative_polarization,
            "model_solid_abs_P_for_pure_helicity":mean_cos*relative_polarization}


def run():
    g = DATA["Goldhaber_Grodzins_Sunyar_1958"]
    c = DATA["calculation_constants"]
    retro = DATA["author_retrospective_energy_comparison"]
    delta, sigma = g["long_delta_down_minus_up_over_mean"]
    gain = g["long_full_polarization_delta_magnitude"]
    (long_p, long_u), (short_p, short_u) = g["published_negative_photon_polarizations"]
    no_magnet = DATA["Grodzins_1958_no_magnet"]
    assert abs(-delta/gain-long_p) < 1e-14
    def band(p, u, n=1):
        return [p-n*u, p+n*u]
    # Unpolarized K-capture, single helicity and E1 1->0. Normalization is common.
    for u in [-1, -.3, 0, .7, 1]:
        plus = 2/3*((1+u)/2)**2 + (1-u**2)/6
        minus = 2/3*((1-u)/2)**2 + (1-u**2)/6
        assert abs(plus+minus-2/3) < 1e-12
        assert abs((plus-minus)/(plus+minus)-u) < 1e-12
    # Distinct event blocks. This algebra uses no Gaussian independence or combined fit.
    predicted = band(long_p, long_u)
    measured = band(short_p, short_u)
    difference = [measured[0] - predicted[1], measured[1] - predicted[0]]
    flipped = [-predicted[1], -predicted[0]]
    signed_holdout = {"predicted_P_long_to_short":long_p, "observed_P_short":short_p,
        "observed_minus_predicted":short_p-long_p, "difference_one_width_box":difference,
        "reversed_prediction_separation_one_width":flipped[0]-measured[1],
        "long_Ndown_over_Nup":(2+delta)/(2-delta),
        "wrong_helicity_fraction_max_central_given_direction_model":(1+long_p)/2,
        "wrong_helicity_fraction_max_two_printed_widths":(1+long_p+2*long_u)/2,
        "signal_only_equal_exposure_field_guess_per_B_event":.5+delta/4}
    # Integrated exponential rates in equal-time bins are geometric; ABBA is a
    # proposed symmetric ratio readout, not an assignment of the authors' cycles.
    step = math.log(2)*g["reversal_minutes"]/(60*g["source_half_life_h"])
    factors = [math.exp(-step*i) for i in range(4)]
    gain_ratio = (2+delta)/(2-delta)
    rates = [factor*(gain_ratio if j in (0,3) else 1)
             for j,factor in enumerate(factors)]
    abba = math.sqrt(rates[0]*rates[3]/(rates[1]*rates[2]))
    assert abs(abba-gain_ratio) < 1e-12
    width = c["hbar_eV_s"]/g["daughter_lifetime_s"][0]
    kin = recoil(g["primary_photon_keV"], g["main_K_neutrino_keV"], width)
    return {"actual_held_out_short_magnet":signed_holdout,
            "historical_energies_natural_lines_conditional":kin,
            "retrospective_energy_sensitivity_same_assumed_width":recoil(
                retro["primary_photon_keV"], retro["indicative_K_neutrino_keV"], width),
            "conditional_expected_long_delta_fully_left_unstopped":gain*kin["conditional_ballistic_mean_cosine"],
            "separate_unmagnetized_fluorescence":{
                "printed_solid_cm2":no_magnet["solid_cross_section_cm2"][0],
                "approx_liquid_central_cm2":no_magnet["liquid_over_solid_cross_section_approximately"]
                *no_magnet["solid_cross_section_cm2"][0]},
            "temporal_control":{"unmatched_adjacent_blocks_delta_from_decay":2*math.tanh(step/2),
                                "balanced_four_blocks_reconstructed_delta":2*(abba-1)/(abba+1)}}


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return float(format(x, ".12g")) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = clean(run())
    if parser.parse_args().check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("2220 verified signed magnet holdout, recoil-line integration, material and time controls.")
    else:
        print(json.dumps(result, indent=2))
