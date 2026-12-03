"""Full-angle sign moments and finite-bin spin witnesses for Lambda pairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(value, width):
    center, stat, systematic = value
    spread = width * (stat + systematic)
    return [center - spread, center + spread]


def trig_extrema(function, lower, upper):
    angles = [lower, upper] + [90 * i for i in range(math.ceil(lower / 90), math.floor(upper / 90) + 1)]
    return [function(math.radians(angle)) for angle in angles]


def angular(tau, ratio):
    eta = (tau - ratio**2) / (tau + ratio**2)
    scale = math.sqrt(tau) * ratio / (2 * tau + ratio**2)
    assert math.isclose(scale, math.sqrt(1 - eta**2) / (3 + eta))
    return eta, scale


def product_range(values, factors, coefficient):
    products = [coefficient * value * factor for value in values for factor in factors]
    return [min(products), max(products)]


def spin_bin(eta, phase, limits):
    lo, hi = limits
    u = (lo**2 + lo * hi + hi**2) / 3
    w = ((1 - lo**2)**1.5 - (1 - hi**2)**1.5) / (3 * (hi - lo))
    den = 1 + eta * u
    polarization = math.sqrt(1 - eta**2) * math.sin(math.radians(phase)) * w / den
    xx, yy, zz = (1-u)/den, -eta*(1-u)/den, (u+eta)/den
    assert math.isclose(xx+yy+zz, 1.0)
    return {"P_y":polarization, "C_zz":zz, "C_yy_minus_Py_squared":yy-polarization**2}


def calculate(inp):
    a, abar = inp["alpha_proton"], inp["alpha_antiproton"]
    neutral = inp["neutral_decay_2026"]["alpha_bar_neutral_over_charged"]
    rows = {}
    for row in inp["continuum_2025"]:
        tau = (row["energy_GeV"] / (2 * inp["lambda_mass_GeV"]))**2
        phi = math.radians(row["phi_deg"][0])
        eta, scale = angular(tau, row["R"][0])
        single = a * scale * math.sin(phi) / 2
        double = a * abar * scale * math.cos(phi) / 4
        assert math.isclose((2*single/a)**2 + (4*double/(a*abar))**2, scale**2)
        assert math.isclose(math.cos(math.pi-phi), -math.cos(phi))
        assert math.isclose(math.sin(math.pi-phi), math.sin(phi))
        widths = {}
        for k in (1, 2):
            rl, rh = interval(row["R"], k)
            assert rl > 0
            phases = interval(row["phi_deg"], k)
            r_cand = [rl, rh, max(rl, min(rh, math.sqrt(2*tau)))]
            scales = [angular(tau, r)[1] for r in r_cand]
            single_box = product_range(scales, trig_extrema(math.sin, *phases), a/2)
            double_box = product_range(scales, trig_extrema(math.cos, *phases), a*abar/4)
            widths[str(k)] = {"phase_deg":phases, "eta":[angular(tau,rh)[0], angular(tau,rl)[0]],
                              "single":single_box, "double":double_box,
                              "charged_neutral_double":product_range(double_box,interval(neutral,k),1.0)}
        rows[str(row["energy_GeV"])] = {"eta":eta, "scale":scale, "single":single, "double":double,
            "mirror_phi_deg":180-row["phi_deg"][0], "mirror_double":-double,
            "charged_neutral_double":double*neutral[0], "boxes":widths,
            "bin_witnesses":[spin_bin(eta,math.degrees(phi),b) for b in inp["cos_theta_bins"]]}

    first, last = list(rows.values())
    low_phase = first["boxes"]["2"]["phase_deg"]
    first_eta = first["boxes"]["2"]["eta"]
    split = inp["eta_cut"]
    small, large = inp["cos_theta_bins"]
    assert first_eta[0] < split < 0 < first_eta[1] < 1
    u_small = (small[0]**2 + small[0]*small[1] + small[1]**2)/3
    assert u_small + split < 0
    v_min = min(t*math.sqrt(1-t**2) for t in large)
    min_sin = min(trig_extrema(math.sin,*low_phase))
    assert min_sin > 0
    positive = -split*(1-large[0]**2)
    negative = (1-split**2)*min_sin**2*v_min**2
    assert negative > positive
    assert first["boxes"]["2"]["double"][1] < 0 < last["boxes"]["2"]["double"][0]
    return {"charged_parent_moments":rows, "phase_box_separation_deg":
        last["boxes"]["2"]["phase_deg"][0]-low_phase[1],
        "two_bin_entanglement_certificate_2_396_two_widths":{
            "Czz_numerator_max_eta_le_cut":u_small+split,
            "covariance_positive_numerator_upper_between_cut_and_zero":positive,
            "covariance_subtracted_term_lower_between_cut_and_zero":negative,
            "covariance_numerator_upper_between_cut_and_zero":positive-negative,
            "eta_nonnegative":"Cyy <= 0 and Py > 0 throughout the high bin"},
        "mixed_to_charged_two_width_ratio":interval(neutral,2)}


def rounded(x):
    if isinstance(x, dict):
        return {key:rounded(value) for key,value in x.items()}
    if isinstance(x, list):
        return [rounded(value) for value in x]
    return round(x, 11) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    payload = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == result, "Stored results differ"
    else:
        path.write_bytes(payload)
    print("1953 verified", hashlib.sha256(payload).hexdigest()[:12])
