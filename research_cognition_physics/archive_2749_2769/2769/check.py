"""Recover a radiating annulus from two focusing channels; check historical holdouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def legacy_checks(inputs):
    data = load_file(HERE / inputs["legacy_results"])
    settings = load_file(HERE / inputs["legacy_inputs"])
    geometry = load_file(HERE.parent / "../archive_1855_1892/1859" / "inputs.json")
    a = geometry["radii"]["inner"]
    b = geometry["radii"]["outer"]
    mu_final = geometry["new_static_fixture"]["inner_proper_mass_length_base"]
    e = data["active_payment"]["inner_local"]
    mu0 = mu_final + e
    m0 = mu0 - mu0**2 / (2*a)
    dm = e*math.sqrt(1-2*m0/a) + e**2/(2*a)
    assert abs(dm - data["active_payment"]["annulus_mass"]) < 2e-14
    rows = {}
    for name in settings["profiles"]:
        record = data["histories"][name]
        mass = record["mass_at_marker"]
        squared_clock_ratio = (1-2*mass/b)/(1-2*mass/a)
        received = record["source_power_at_marker"]/squared_clock_ratio
        assert abs(squared_clock_ratio - record["outer_K_squared"]) < 2e-13
        assert abs(received - record["receiver_power_at_marker"]["outer"]) < 2e-14
        rows[name] = {"clock_ratio_squared": round(squared_clock_ratio, 11),
                      "outer_local_power": round(received, 13)}
    return {"source_proper_energy": e, "predicted_mass_loss": round(dm, 14),
            "old_calorimeter_resolution": settings["calorimeter_absolute_error_length"],
            "old_marker_predictions": rows}


def run():
    data = load_file(HERE/"inputs.json")
    g, initial = data["G"], data["m0"]
    duration, lum, eps = data["window"], data["luminosity"], data["epsilon"]
    radii = data["radii"]
    rows = []
    for r in radii:
        # L grows linearly from lum to 2*lum.
        full_energy = 1.5*lum*duration
        initial_chi = 1-2*g*initial/r
        final_chi = initial_chi + 2*g*full_energy/r
        assert abs(final_chi - (1-2*g*(initial-full_energy)/r)) < 1e-14
        # A second family has the same initial and final cuts, and psi=0
        # everywhere, but the incoming-null contraction differs in between.
        u = duration/4
        s = 1-radii[0]/(2*r)
        offset = eps*math.sin(math.pi*u/duration)*s
        ricci_shift = 4*eps*math.pi*math.cos(math.pi*u/duration)*s/(r*duration)
        assert abs(ricci_shift) > 0 and abs(offset) > 0
        # Residual error test with a nonzero lapse gradient, including
        # illumination mismatch; use rigorous global suprema, not sample maxima.
        ref = radii[0]
        psi = eps*(r/ref-1)
        h = abs(psi)
        e_l = 2*eps/(ref*r)
        perturbed_chi_rate = 2*g*full_energy/(r*duration) + eps*s/duration
        max_chi = max(initial_chi, final_chi + eps*s)
        max_e_n = (4*abs(math.exp(-psi)*perturbed_chi_rate
                         - 2*g*math.exp(-2*psi)*full_energy/(r*duration))/r
                   + max_chi**2 * abs(e_l))
        bound = (2*g*math.expm1(h)*full_energy/r
                 + r*math.exp(h)*duration*(max_e_n + max_chi**2*abs(e_l))/4)
        assert abs(eps*s) <= bound + 1e-14
        rows.append({"r": r, "final_chi": round(final_chi, 9),
                     "same_endcuts_intermediate_chi_shift": round(offset, 9),
                     "opposite_null_ricci_shift": round(ricci_shift, 9),
                     "constant_source_test_error": round(abs(eps*s), 9),
                     "constant_source_test_bound": round(bound, 9)})
    return {"round": 2769, "model": "spherical outgoing null material",
            "historical_model_replay": legacy_checks(data), "finite_profiles": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(run(), indent=2) + "\n").encode()
    out = HERE / "results.json"
    if args.check:
        assert out.read_bytes() == result
    else:
        out.write_bytes(result)
    print("2769 main", hashlib.sha256(result).hexdigest()[:12])
