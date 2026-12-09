"""Compare full rigid-body inertia, layer torque metrology, and blind gravity readout."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def distribution(mass, radius, height, q_top, q_bottom, phase):
    az = phase + np.arange(4)*np.pi/2
    xy = radius*np.stack([np.cos(az), np.sin(az)], axis=1)
    top = np.column_stack([xy, np.full(4, height)])
    bottom = np.column_stack([xy, np.full(4, -height)])
    contrast = np.array([1., -1., 1., -1.])
    weights = mass*np.concatenate([1+q_top*contrast, 1+q_bottom*contrast])
    return np.vstack([top, bottom]), weights


def inertia(position, weights):
    second = np.einsum("i,ij,ik->jk", weights, position, position)
    return np.trace(second)*np.eye(3)-second


def torque_differences(data, contrast):
    accum = []
    for phase in (0., np.pi/2):
        pos, weights = distribution(data["mass_per_berth_kg"], data["radius_m"],
                                    data["height_m"], *contrast, phase)
        accum.append([inertia(pos, weights)[0, 0], inertia(pos[:4], weights[:4])[0, 0]])
    return data["tilt_accel_rad_s2"]*(np.array(accum[1])-np.array(accum[0]))


def gravity(data, radius, mass, contrast, height, samples):
    angles = 2*np.pi*np.arange(samples)/samples
    traces = []
    for phase in angles:
        pos, weights = distribution(mass, radius, data["height_m"], *contrast, phase)
        stations = np.array([[x, 0., height] for x in data["station_pair_x_m"]])
        rays = pos[None, :, :] - stations[:, None, :]
        ax = ((rays[:, :, 0] / np.linalg.norm(rays, axis=-1)**3)*weights[None, :]).sum(axis=1)
        traces.append(ax[0]-ax[1])
    return data["G_SI_for_synthetic_readout_only"]*2*np.mean(np.array(traces)*np.cos(2*angles))


def calculate(data):
    radius, mass, phases = (data[name] for name in ["radius_m", "mass_per_berth_kg", "phase_count"])
    a, b = data["A_height_m"], data["B_height_m"]
    # Unit-contrast responses are computed from the separately registered geometry.
    k_a = gravity(data, radius, mass, (1, 0), a, phases)
    k_t = gravity(data, radius, mass, (1, 0), b, phases)
    k_b = gravity(data, radius, mass, (0, 1), b, phases)
    assert np.isclose(k_a, gravity(data, radius, mass, (0, 1), a, phases), atol=1e-23, rtol=0)
    assert abs(k_t-k_b)>1e-13
    rows = []
    tensors = []
    for qs in data["layer_contrasts"]:
        pos, weights = distribution(mass, radius, data["height_m"], *qs, 0)
        assert np.linalg.norm(weights @ pos)<1e-14
        tensors.append(inertia(pos, weights))
        octupole = weights @ (pos[:, 2]*(pos[:, 0]**2-pos[:, 1]**2))
        t_sum, t_top = torque_differences(data, qs)
        fraction = t_top/t_sum
        a_obs = gravity(data, radius, mass, qs, a, phases)
        b_obs = gravity(data, radius, mass, qs, b, phases)
        def prediction(source_read, layer_fraction):
            return source_read*(layer_fraction*k_t+(1-layer_fraction)*k_b)/k_a
        pred = prediction(a_obs, fraction)
        assert abs(pred-b_obs)<1e-23
        assert abs(b_obs-gravity(data, radius, mass, qs, b, 2*phases))<1e-23
        dt = data["torque_contrast_absolute_error_Nm_each"]
        da = data["A_harmonic_fractional_read_error"]
        assert abs(t_sum)>dt and da<1
        corners = [prediction(a_obs*(1+i*da), (t_top+j*dt)/(t_sum+k*dt))
                   for i,j,k in itertools.product((-1,1), repeat=3)]
        rows.append({"layer_contrasts": qs, "mass_kg": weights.sum(), "mass_z_x2_minus_y2_kg_m3": octupole,
                     "total_and_top_torque_contrast_Nm": [t_sum, t_top], "top_fraction": fraction,
                     "A_m_s2": a_obs, "B_m_s2": b_obs, "B_prediction_m_s2": pred,
                     "B_interval_m_s2": [min(corners), max(corners)]})
    assert np.max(np.abs(tensors[0]-tensors[1]))<1e-14
    assert abs(rows[0]["A_m_s2"]-rows[1]["A_m_s2"])<1e-23
    assert rows[0]["B_interval_m_s2"][1]<rows[1]["B_interval_m_s2"][0]
    ext = data["extra_balanced_support"]
    inner, outer = ext["radius_inner_outer_m"]
    q1 = ext["top_inner_contrast"]
    q2 = -q1*(inner/outer)**2
    def increment(height):
        return sum(gravity(data, r, ext["mass_per_berth_kg"], (q, -q), height, phases) -
                   gravity(data, r, ext["mass_per_berth_kg"], (0, 0), height, phases)
                   for r,q in ((inner,q1), (outer,q2)))
    extra = increment(b)
    assert abs(increment(a))<1e-23 and abs(extra)>1e-16
    assert abs(q1*inner**2+q2*outer**2)<1e-16 and max(abs(q1),abs(q2))<1
    def clean(v):
        if isinstance(v, dict):
            return {k:clean(x) for k,x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, (float, np.floating)):
            return float(f"{v:.10g}")
        return v
    return clean({"two_arrangements": rows, "common_inertia_diagonal_kg_m2": np.diag(tensors[0]).tolist(),
                  "known_source_B_over_A_unit_contrast_top_bottom": [k_t/k_a,k_b/k_a],
                  "hidden_support_top_ring_contrasts": [q1, q2],
                  "hidden_support_B_increment_m_s2": extra,
                  "hidden_support_fraction_of_first_B": extra/rows[0]["B_m_s2"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    result = calculate(inputs)
    path = HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        with path.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(result, indent=2)+"\n")
    print("3836 independent source metrology checked")


if __name__ == "__main__":
    main()
