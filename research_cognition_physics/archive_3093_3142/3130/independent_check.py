"""Real cantilever spectral holdouts and a two-harmonic common-clock phase contrast."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAAS = "https://doi.org/10.1021/acs.nanolett.6b02994"
GW_NOTE = "https://dcc.ligo.org/T2000124/public"


def cantilever_root(a, b):
    def det(x):
        return 1 + math.cos(x)*math.cosh(x)
    assert det(a)*det(b) < 0
    for _ in range(56):
        middle = (a+b)/2
        if det(a)*det(middle) <= 0:
            b = middle
        else:
            a = middle
    return (a+b)/2


def held_out_modes():
    beta1, beta2 = cantilever_root(1.5, 2), cantilever_root(4.5, 5)
    ratio = (beta2/beta1)**2
    # Table 1; frequency columns are means over the same group, in kHz.
    samples = [(1.16, 6, [461, 468], [2880, 2910]), (1.64, 8, [442, 651], [2770, 4080]),
               (2, 8, [542, 986], [3400, 6180])]
    groups = []
    for aspect, count, base, measured in samples:
        predicted = [v*ratio for v in base]
        groups.append({"aspect": aspect, "wire_count": count, "first_minor_major_kHz": base,
                       "second_predicted_kHz": predicted, "second_observed_kHz": measured,
                       "relative_residual_observed_minus_predicted": [v/w-1 for v, w in zip(measured, predicted)]})
    return {"source": GAAS, "boundary_roots": [beta1, beta2], "bending_frequency_ratio": ratio,
            "tension_fixed_free_frequency_ratio": 3, "groups": groups}


def dispersion_contrast(z, orbit_hz, reference_hz, L_over_c):
    # v_g(reference)=c gives k_ref*L=z*omega_ref*L/c.
    def kL(f):
        return z*2*math.pi*reference_hz*L_over_c*(f/reference_hz)**(1/z)
    wave_phase = lambda harmonic, F: kL(harmonic*F)
    paired = [wave_phase(3, f)/3-wave_phase(2, f)/2 for f in orbit_hz]
    three_tone = paired[0]-2*paired[1]+paired[2]
    # Any function common to the orbital clock drops out after division by m.
    def synthetic(m, f):
        orb = 40*math.sin(f/7) + 1200/(1+f/50)**(5/3)
        return m*orb + wave_phase(m, f) + (2+m)*.17 + (m*m)*.026*f
    read = [synthetic(3, f)/3-synthetic(2, f)/2 for f in orbit_hz]
    assert abs((read[0]-2*read[1]+read[2])-three_tone) < 2e-12
    return {"z": z, "raw_harmonic_differences_rad": paired, "second_difference_rad": three_tone}


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return round(x, 10) if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    freqs = [50, 65, 80]
    contrast_models = [dispersion_contrast(z, freqs, 130, 1) for z in (1, 2, 3)]
    nearest = min(abs(a["second_difference_rad"]-b["second_difference_rad"])
                  for a, b in zip(contrast_models, contrast_models[1:]))
    out = tidy({"real_wire_cross_mode": held_out_modes(),
                "real_detector_harmonic_evidence": {"source": GW_NOTE, "prespecified_frequency_track_ratio": 1.5,
                    "half_width_in_frequency_ratio": .1, "time_before_merger_s": [.03,.5],
                    "time_pixel_s": 1/32, "frequency_pixel_Hz": 16, "null_m2_only_p_value": .0068},
                "three_frequency_design_not_measured": {"orbital_hz": freqs, "reference_hz": 130,
                    "path_light_seconds": 1, "v_group_reference_over_c": 1,
                    "max_eps_per_phase_for_disjoint_three_intervals_rad": nearest/(2*(1+2+1)*(1/2+1/3)),
                    "models": contrast_models}})
    path = HERE / "independent_results.json"
    if args.check:
        if out != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3130 independent output mismatch")
        print("3130 independent OK")
    else:
        path.write_text(json.dumps(out, indent=2) + "\n",encoding="utf-8")
