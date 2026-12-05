"""First Virgo NCal. Use only values printed in Estevez et al., sections 4.4–4.5."""
import argparse
import cmath
from hashlib import sha256
import json
from math import isclose, pi, sqrt
from pathlib import Path


def even_over_odd(ratio, phase):
    corrected = cmath.rect(ratio, phase)
    return (corrected - 1) / (corrected + 1)


def parity_box(width):
    r_low, r_high = 1.010 - width * .006, 1.010 + width * .006
    p_low, p_high = .0062 - width * .006, .0062 + width * .006
    # Include a stationary minimum at unit amplitude or zero phase when in range.
    radii = {r_low, r_high, min(r_high, max(1, r_low))}
    angles = {p_low, p_high, min(p_high, max(0, p_low))}
    values = [abs(even_over_odd(r, p)) for r in radii for p in angles]
    return [min(values), max(values)]


def transfer(gravity, background, fraction):
    return gravity + (background - gravity) * fraction


def from_two_moduli(k1, b1, a1, k2, b2, a2):
    u1, u2 = b1 - k1, b2 - k2
    y1, y2 = (a1**2-k1**2)/u1, (a2**2-k2**2)/u2
    determinant = 2*(k1*u2 - k2*u1)
    real = (u2*y1-u1*y2)/determinant
    norm2 = 2*(k1*y2-k2*y1)/determinant
    return real, norm2


def compute():
    even = even_over_odd(1.010, .0062)
    near, far, k, obs = 1.78, 2.10, 1.788, 1.790
    b = (far/near)**2
    # Two exactly indistinguishable real mixtures from the single amplitude.
    eta = [(signed-k)/(b-k) for signed in [obs, -obs]]
    third = [abs(transfer(2.25, 1.5, f)) for f in eta]
    for f, extra in zip(eta, third):
        assert isclose(abs(transfer(k, b, f)), obs, abs_tol=1e-13)
        re, norm2 = from_two_moduli(k, b, obs, 2.25, 1.5, extra)
        assert isclose(re, f, abs_tol=1e-12)
        assert isclose(norm2, f*f, abs_tol=1e-12)
    # Genuinely complex contamination leaves a conjugation ambiguity after two ratios.
    f = .26+.70j
    a1, a2 = abs(transfer(k, b, f)), abs(transfer(2.25, 1.5, f))
    re, norm2 = from_two_moduli(k, b, a1, 2.25, 1.5, a2)
    assert isclose(re, f.real, abs_tol=1e-12) and isclose(norm2, abs(f)**2, abs_tol=1e-12)
    assert isclose(abs(transfer(k, b, f.conjugate())), a1)
    # A common linear combination with independent coefficients at each location
    # is deliberately excluded. The one-box bound requires in-phase positive terms.
    k_max = k+.011
    def aligned_bound(lower_observation):
        return (k_max-lower_observation)/(k_max-b)
    return {
        "source": "Estevez et al., doi:10.1088/1361-6382/aae95f, sections 4.4–4.5",
        "opposite_placements_55_Hz": {
            "distance_m": 1.878, "ratio": [1.010,.006], "residual_phase_rad": [.0062,.0060],
            "even_over_odd_real_imag": [even.real,even.imag], "even_over_odd_abs": abs(even),
            "one_printed_width_rectangle": parity_box(1),
            "two_printed_width_rectangle": parity_box(2),
            "equivalent_differential_delay_us": 1e6*.0062/(2*pi*55),
        },
        "february_2018_average_line_amplitude_ratios": {
            "near_far_distances_m": [near,far], "off_axis_vertical_m": .64,
            "prediction": [k,.011], "raw_dark_fringe": [obs,.012],
            "reconstructed_same_light": [1.803,.008], "inverse_square_candidate": b,
            "scale_change_required_for_pure_inverse_square": obs/b,
            "central_geometry_one_width_aligned_raw_upper_fraction": aligned_bound(obs-.012),
            "central_geometry_one_width_aligned_reconstruction_upper_fraction": aligned_bound(1.803-.008),
        },
        "conditional_same_frequency_same_real_transfer_templates": {
            "far_background_fractions_same_near_modulus": eta,
            "sharp_abs_fraction_interval": sorted(abs(f) for f in eta),
            "third_distance_far_ray_m": far/sqrt(1.5),
            "third_height_offset_m": .64/sqrt(1.5),
            "third_template_targets": [2.25,1.5], "third_amplitude_extrema": sorted(third),
            "complex_test_input_real_abs2": [f.real,abs(f)**2], "recovered_real_abs2": [re,norm2],
        },
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(rounded(compute()), ensure_ascii=False, sort_keys=True, indent=2)+"\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_text(encoding="utf-8") != result:
            raise SystemExit("different from recorded results")
    else:
        path.write_bytes(result.encode("utf-8"))
    print("2299 independent", sha256(result.encode("utf-8")).hexdigest()[:12])
