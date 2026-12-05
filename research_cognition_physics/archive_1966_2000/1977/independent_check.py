"""R1977 independent: propagate the registered energy histogram, keeping the recoil source."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ENERGY = 0.0622477249005
MASS = 3.0
CENTER_ENERGY = 40.0
SOURCE_X = 10.0
RADIUS = 3.0
KAPPA = 0.1
SHUTTER = (13.78, 14.0)
WEIGHTS = {"plus": [3/8, 0, 1/4, 0, 3/8], "minus": [1/4, 0, 1/4, 1/2, 0]}


def crossing(x_initial, t_initial, energy, momentum):
    null_charge = energy - momentum
    return {"lambda": (x_initial * energy - t_initial * momentum) / null_charge,
            "q": null_charge, "boost": KAPPA * (x_initial * energy - t_initial * momentum)}


def event(k, time):
    left_energy = (4 - k) * ENERGY
    right_energy = k * ENERGY
    recoil = left_energy - right_energy
    residual_mass = math.sqrt(CENTER_ENERGY**2 - recoil**2)
    left = crossing(SOURCE_X-RADIUS, time+RADIUS, MASS+left_energy, -left_energy)
    right = crossing(SOURCE_X+RADIUS, time+RADIUS, MASS+right_energy, right_energy)
    center = crossing(SOURCE_X, time, CENTER_ENERGY, recoil)
    assert abs(left["boost"] + right["boost"] + center["boost"] -
               KAPPA * SOURCE_X * (2*MASS + CENTER_ENERGY + 4*ENERGY)) < 1e-12
    assert abs(left["q"] + right["q"] + center["q"] -
               (2*MASS + CENTER_ENERGY + 4*ENERGY)) < 1e-12
    assert 6 < left["lambda"] < 8 and 9 < center["lambda"] < 11
    assert 12 < right["lambda"] < 14 and math.isclose(right["q"], MASS)
    mass_gain = math.sqrt(MASS**2 + 2*MASS*right_energy) - MASS
    return {"left": left, "center": center, "right": right, "right_k": k,
            "right_mass_gain": mass_gain, "right_kinetic_gain": right_energy-mass_gain,
            "center_momentum": recoil, "center_invariant_mass": residual_mass}


def sequential_absorptions():
    # Free receiver initially x=13, finite positive energies.  Solve each
    # encounter, instead of assuming collection at its original location.
    x, t, energy, momentum = 13.0, 0., MASS, 0.
    pieces = [(0., .08), (.07, .05), (.15, .10)]
    for emission, piece in pieces:
        vel = momentum / energy
        hit = (x - vel*t - SOURCE_X + emission)/(1-vel)
        assert hit > t
        x += vel*(hit-t)
        t = hit
        energy += piece
        momentum += piece
    exact = crossing(x, t, energy, momentum)["lambda"]
    predicted = 13 + sum(e*(SOURCE_X-start) for start, e in pieces) / MASS
    assert math.isclose(exact, predicted, abs_tol=1e-13)
    return exact


def run():
    by_time = {}
    means = {}
    for time in (0., 1.):
        rows = [event(k, time) for k in range(5)]
        window_min_gap = min(min(abs(l - row["right"]["lambda"]) for l in SHUTTER)
                             for row in rows)
        settings = {}
        for key, weights in WEIGHTS.items():
            assert sum(weights) == 1 and sum(k*w for k,w in enumerate(weights)) == 2
            chosen = [SHUTTER[0] <= row["right"]["lambda"] <= SHUTTER[1] for row in rows]
            mean = lambda values: sum(w*v for w, v in zip(weights, values))
            settings[key] = {"hit_probability": mean(chosen),
                             "narrow_boost": mean([r["right"]["boost"]*ok
                                                   for r,ok in zip(rows,chosen)]),
                             "broad_right_boost": mean([r["right"]["boost"] for r in rows])}
            means[key] = {"right_absorbed_energy": 2*ENERGY,
                          "right_mean_mass_gain": mean([r["right_mass_gain"] for r in rows]),
                          "right_mean_kinetic_gain": mean([r["right_kinetic_gain"] for r in rows])}
        assert math.isclose(settings["plus"]["broad_right_boost"],settings["minus"]["broad_right_boost"])
        by_time[str(int(time))] = {"events": rows, "reader": settings,
                                    "shutter_min_margin": window_min_gap}
    difference = means["plus"]["right_mean_mass_gain"] - means["minus"]["right_mean_mass_gain"]
    f = lambda k: math.sqrt(MASS**2 + 2*MASS*k*ENERGY) - MASS
    assert difference < 0 and abs(difference - (f(0)+3*f(4)-4*f(3))/8) < 1e-14
    assert by_time["0"]["reader"]["plus"]["hit_probability"] == .375
    assert by_time["1"]["reader"]["plus"]["hit_probability"] == 0
    budget = .003 + .002 + (10*.0025 + (4*ENERGY+.0025)*.05)/MASS
    assert budget < min(report["shutter_min_margin"] for report in by_time.values())
    return {"source": {"M": MASS, "center_final_lab_energy": CENTER_ENERGY,
                       "epsilon": ENERGY, "kappa": KAPPA, "x_e": SOURCE_X,
                       "distance": RADIUS, "shutter": list(SHUTTER), "weights": WEIGHTS},
            "clock_settings": by_time, "receiver_means": means,
            "mass_gain_plus_minus_minus": difference,
            "fixed_ground_center_max_additional_energy_for_same_light":
                math.hypot(CENTER_ENERGY,4*ENERGY) - CENTER_ENERGY,
            "max_invariant_mass_reserve_for_fixed_lab_energy":
                CENTER_ENERGY - math.sqrt(CENTER_ENERGY**2-(4*ENERGY)**2),
            "finite_lambda_error_budget": budget,
            "separate_late_photons_exact_crossing": sequential_absorptions(),
            "iids_per_group_for_two_groups_empirical_abs_error_point03_at95":
                math.ceil(math.log(4/.05)/(2*.03**2))}


def rounded(x):
    if isinstance(x, float):
        return round(x, 12)
    if isinstance(x, list):
        return list(map(rounded,x))
    if isinstance(x, dict):
        return {k: rounded(v) for k,v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    res = rounded(run())
    rendered = json.dumps(res, indent=2) + "\n"
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(rendered, encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != res:
        raise SystemExit("1977 independent results differ")
    print("1977 independent",hashlib.sha256(rendered.encode()).hexdigest()[:12])
