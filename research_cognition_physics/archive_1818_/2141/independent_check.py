"""Finite optical step and a phase-degenerate resonant calibration of qBounce."""
import argparse
import hashlib
import json
from decimal import Decimal as D, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
ZEROS = [
    "2.338107410459767038489197", "4.087949444130970616636989",
    "5.520559828095551059129856", "6.786708090071758998780246",
    "7.944133587120853123138281", "9.022650853340980380158190",
    "10.040174341558085930594557",
]


def horner(coefficients, x):
    value = D(0)
    for coefficient in reversed(coefficients):
        value = value*x + coefficient
    return value


def airy_coefficients(x0, value, derivative, count):
    # y''(x0+t) = (x0+t) y(x0+t).
    coefficients = [value, derivative]
    for k in range(count-2):
        previous = coefficients[k-1] if k else D(0)
        coefficients.append((x0*coefficients[k]+previous)/((k+2)*(k+1)))
    return coefficients


def soft_level(hard, v, global_airy):
    assert abs(horner(global_airy, -hard)) < D("3e-23")
    coefficients = airy_coefficients(-hard, D(0), D(1), 32)
    derivative = [j*c for j, c in enumerate(coefficients)][1:]

    def residual(shift):
        return ((v-hard+shift).sqrt()*horner(coefficients, shift)
                - horner(derivative, shift))
    low, high = D(0), 2/v.sqrt()
    assert residual(low) < 0 < residual(high)
    for _ in range(145):
        mid = (low+high)/2
        if residual(mid) < 0:
            low = mid
        else:
            high = mid
    level = hard-(low+high)/2
    kappa = (v-level).sqrt()
    global_derivative = [j*c for j, c in enumerate(global_airy)][1:]
    assert abs(horner(global_derivative, -level)
               - kappa*horner(global_airy, -level)) < D("2e-20")
    return level, kappa


def compact(x):
    return float(format(x, ".14g"))


def compute():
    with localcontext() as context:
        context.prec = 65
        e0_pev, length_um = D(".602"), D("5.869")
        v = D("100000")/e0_pev  # 100 neV in peV
        planck_ev_s = D("6.62607015e-34")/D("1.602176634e-19")
        zeros = [D(a) for a in ZEROS]
        global_airy = airy_coefficients(D(0),
            D("0.35502805388781723926006318600418317639797917419918"),
            D("-0.25881940379280679840518356018920396347909113835493"), 256)
        levels = [soft_level(hard, v, global_airy) for hard in zeros]
        lines = {}
        for first, last in [(1, 3), (1, 6), (2, 7), (1, 7)]:
            lower, k_lower = levels[first-1]
            upper, k_upper = levels[last-1]
            difference = upper-lower - (zeros[last-1]-zeros[first-1])
            reduction = 1 - 1/((1+1/(2*v*k_lower))*(1+1/(2*v*k_upper))).sqrt()
            lines[f"{first}_{last}"] = {
                "frequency_correction_Hz": compact(difference*e0_pev*D("1e-12")/planck_ev_s),
                "positive_rabi_fractional_reduction": compact(reduction)}
        frequency_ratio = (zeros[5]-zeros[0])/(zeros[6]-zeros[1])
        relative_displacement = abs(1-2*frequency_ratio**2)
        relative_speed = abs(1-2*frequency_ratio)
        return {
            "step_parameters": {"V0_neV_approx": 100, "E0_peV_approx": .602,
                "length_um_approx": 5.869, "v": compact(v),
                "amplitude_penetration_ground_nm": compact(1000*length_um/levels[0][1]),
                "ground_minus_hard_feV": compact((levels[0][0]-zeros[0])*e0_pev*1000)},
            "finite_step_lines": lines,
            "resonant_linear_force_challenge_hard_wall": {
                "training_1_6_normalized_signed_amplitudes": [1, -1],
                "frequency_training_over_heldout_2_7": compact(frequency_ratio),
                "heldout_2_7_magnitude_relative_to_mirror_alone_equal_displacement": compact(relative_displacement),
                "heldout_2_7_magnitude_relative_to_mirror_alone_equal_peak_speed": compact(relative_speed),
                "uniform_abs_error_must_be_below_half_separation_equal_displacement": compact((relative_displacement-1)/2),
                "uniform_abs_error_must_be_below_half_separation_equal_peak_speed": compact((relative_speed-1)/2)},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(compute(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != payload:
            raise SystemExit("independent results differ")
    else:
        target.write_text(payload, encoding="utf-8", newline="\n")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
