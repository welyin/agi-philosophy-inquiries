"""Measure particle crossings, then infer a massive recoil using null-energy moments."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def crossing(momentum, vertex_t, vertex_z):
    energy = momentum[0]
    velocity = momentum[1:] / energy
    # z(t) = z_vertex + v_z (t-t_vertex); the independently fixed sheet is z(t)=t.
    elapsed = (vertex_z - vertex_t) / (1 - velocity[2])
    transverse = velocity[:2] * elapsed
    stress_kk = energy * (1 - velocity[2])**2
    weight = stress_kk / abs(1 - velocity[2])
    return weight, transverse, vertex_t + elapsed


def event(data, sign):
    mass, beam = data["mass"], data["incident_photon_energy"]
    direction = np.asarray(data["incoming_direction"])
    out_x = data["cos_x_out"]
    out = np.array([out_x, 0.0, sign * math.sqrt(1 - out_x**2)])
    scattered = beam / (1 + beam * (1 - direction @ out) / mass)
    photon = np.r_[scattered, scattered * out]
    total = np.r_[mass + beam, beam * direction]
    recoil = total - photon
    assert abs(recoil[0]**2 - recoil[1:] @ recoil[1:] - mass**2) < 1e-12
    particles = [photon, recoil]
    moments = [crossing(p, data["vertex_t"], data["vertex_z"]) for p in particles]
    s = data["vertex_z"] - data["vertex_t"]
    first = sum(q * pos for q, pos, _ in moments)
    weight = sum(q for q, _, _ in moments)
    affine = sum(q * t for q, _, t in moments)
    radial = sum(q * (pos @ pos) for q, pos, _ in moments) / s**2
    np.testing.assert_allclose(first, s * total[1:3], atol=1e-12)
    np.testing.assert_allclose([weight, affine], [
        total[0] - total[3], data["vertex_t"] * weight + s * total[0]])
    p_plus = total[0] + total[3]
    inferred = mass**2 / (p_plus - radial)
    assert abs(inferred - (recoil[0] - recoil[3])) < 1e-12
    accepted = [np.linalg.norm(pos) <= data["aperture_radius"] for _, pos, _ in moments]
    assert accepted[1]
    inside = sum(q * (pos @ pos) / s**2 for (q, pos, _), ok in zip(moments, accepted) if ok)
    inside_flux = sum(q for (q, _, _), ok in zip(moments, accepted) if ok)
    outside_energy = sum(p[0] for p, ok in zip(particles, accepted) if not ok)
    corrected = inside + 2 * outside_energy - (weight - inside_flux)
    assert abs(corrected - radial) < 1e-12
    return dict(null_flux=weight, transverse_moment=first.tolist(), affine_moment=affine,
                radial_moment=radial, recovered_p_minus=inferred, recoil_pz=recoil[3],
                material_kinetic=recoil[0] - mass, accepted=accepted,
                outside_energy=outside_energy, aperture_corrected_moment=corrected)


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    positive, negative = (event(data, sign) for sign in (1, -1))
    seed = json.loads((HERE.parent / "2475/results.json").read_text(encoding="utf-8"))
    probabilities = [sum(seed[key][:data["first_output_bins_in_positive_direction"]])
                     for key in data["seed_rows"]]
    values = [positive["radial_moment"], negative["radial_moment"]]
    means = [p * values[0] + (1 - p) * values[1] for p in probabilities]
    target_q = [positive["recovered_p_minus"], negative["recovered_p_minus"]]
    harmonic = [1 / (p / target_q[0] + (1 - p) / target_q[1]) for p in probabilities]
    np.testing.assert_allclose(harmonic, 16 / (5 - np.array(means)), atol=1e-12)
    # Each resolved binary direction serves as a permanent public label in this check.
    a, b = probabilities
    fidelity_bound = (1 + math.sqrt(a * b) + math.sqrt((1 - a) * (1 - b))) / 2
    return dict(positive_z=positive, negative_z=negative, archived_seed_probabilities=probabilities,
                seed_conditional_second_moments=means, pooled_recoil_harmonic=harmonic,
                public_binary_record_Bell_fidelity_upper=fidelity_bound)


def normalize(value):
    if isinstance(value, dict):
        return {name: normalize(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return round(float(value), 11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = normalize(calculate())
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError("Saved crossing moments differ")
    else:
        path.write_text(data, encoding="utf-8")
    print("2484", hashlib.sha256(data.encode()).hexdigest()[:12])
