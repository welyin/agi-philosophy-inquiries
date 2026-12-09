"""Round 3228. Run without arguments to write, or with --check to verify."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def carrier(cfg):
    length, cut = cfg["length"], cfg["first_receiver"]
    hopping, onsite = cfg["J"], cfg["onsite"]
    k = (np.arange(cfg["quadrature"]) + 0.5) * np.pi / cfg["quadrature"]
    section = np.sin(np.outer(np.arange(1, cut + 1), k))
    data = {}
    for split in cfg["splits"]:
        off = np.full(length - 1, float(hopping))
        off[0] = split
        h = np.diag(off, 1) + np.diag(off, -1)
        levels, vectors = np.linalg.eigh(h)
        rows = []
        for time in cfg["times"]:
            phase = np.exp(-1j * time * levels)
            for initial, label in enumerate(["D", "B"]):
                psi = vectors @ (phase * vectors[initial, :])
                received = float(np.sum(np.abs(psi[cut:]) ** 2))
                lead_energy = np.vdot(psi[cut:], ((h @ psi) + onsite * psi)[cut:]).real
                assert abs(lead_energy - onsite * received) < 1e-10
                if split == hopping:
                    inside = (2 / len(k)) * (section @ (
                        np.sin((initial + 1) * k) * np.exp(-2j * hopping * time * np.cos(k))))
                    assert abs(1 - np.vdot(inside, inside).real - received) < 1e-11
                rows.append(dict(time=time, initial=label, received=round(received, 9),
                                 lead_energy=round(float(lead_energy), 9)))
        if split == 0:
            trapped = [1.0, 0.0]
        elif split ** 2 > 2 * hopping ** 2:
            d2 = (split / hopping) ** 2
            r2 = 1 / (d2 - 1)
            d_to_b = (d2 - 1) / d2
            b_weight = 1 / (d_to_b + 1 / (1 - r2))
            trapped = [2 * d_to_b * b_weight, 2 * b_weight]
            for initial in (0, 1):
                outside = np.abs(levels) > 2 * hopping + 1e-9
                assert abs(sum(vectors[initial, outside] ** 2) - trapped[initial]) < 1e-10
        else:
            trapped = [0.0, 0.0]
        data[str(split)] = dict(asymptotic_bound_weight_D_B=[round(w, 9) for w in trapped],
                                finite_window=rows)
    last = max(cfg["times"])
    distance = length - 1
    data["uniform_finite_to_infinite_state_error_upper"] = float(
        2 * math.exp(2 * last + distance * math.log(2 * last) - math.lgamma(distance + 1)))
    return data


def heat(cfg):
    capacity = np.array(cfg["capacities"])
    r = np.diag(1 / np.sqrt(capacity))
    g = cfg["internal_conductance"]
    data = {}
    for leak in cfg["remote_sinks"]:
        a = np.array([[g + leak, -g], [-g, g + cfg["sensor_sink"]]])
        rates, modes = np.linalg.eigh(r @ a @ r)
        inverse = np.linalg.inv(a)
        area = inverse[1]
        centroid = (inverse @ np.diag(capacity) @ inverse)[1] / area
        assert np.isclose(area[0] / area[1], g / (g + leak))
        assert np.isclose(centroid[0] - centroid[1], capacity[0] / (g + leak))
        pulses = []
        for time in cfg["windows"]:
            kernel = (r @ modes) @ np.diag(np.exp(-time * rates)) @ (modes.T @ r)
            integral = (r @ modes) @ np.diag(-np.expm1(-time * rates) / rates) @ (modes.T @ r)
            assert np.allclose(capacity @ kernel + np.array([leak, cfg["sensor_sink"]]) @ integral,
                               np.ones(2))
            pulses.append(dict(time=time, sensor_area=np.round(integral[1], 9).tolist(),
                               stored_energy=np.round(capacity @ kernel, 9).tolist()))
        data[str(leak)] = dict(sensor_area_remote_local=np.round(area, 9).tolist(),
                               mean_time_remote_local=np.round(centroid, 9).tolist(), pulses=pulses)
    return data


def combined(chain, bath, cfg):
    size = cfg["length"]
    rate = cfg["end_loss_rate"]
    onsite = chain["onsite"]
    capacity = np.array(bath["capacities"])
    inv_sqrt = np.diag(1 / np.sqrt(capacity))
    g = bath["internal_conductance"]
    contact = bath["sensor_sink"]
    heat_rates, modes = np.linalg.eigh(
        inv_sqrt @ np.array([[g, -g], [-g, g + contact]]) @ inv_sqrt)
    data = {}
    for split in chain["splits"]:
        hops = np.full(size - 1, float(chain["J"]))
        hops[0] = split
        generator = -1j * (np.diag(hops, 1) + np.diag(hops, -1))
        generator[-1, -1] -= rate / 2
        exponents, right = np.linalg.eig(generator)
        left = np.linalg.inv(right)
        if split:
            assert max(exponents.real) < 0
        rows = []
        for initial, label in enumerate(["D", "B"]):
            coeff = right[-1] * left[:, initial]
            amps = onsite * rate * np.outer(coeff, np.conj(coeff))
            sums = exponents[:, None] + exponents.conj()[None, :]
            for time in cfg["times"]:
                state = right @ (np.exp(time * exponents) * left[:, initial])
                absorbed = onsite * (1 - np.vdot(state, state).real)
                convolution = []
                for heat_rate in heat_rates:
                    den = sums + heat_rate
                    assert np.min(abs(den)) > 1e-10
                    kernel = (np.exp(sums * time) - np.exp(-heat_rate * time)) / den
                    convolution.append(np.sum(amps * kernel).real)
                temperature = inv_sqrt @ modes @ np.diag(convolution) @ modes.T @ inv_sqrt[:, 0]
                remaining = float(capacity @ temperature)
                clock_area = (absorbed - remaining) / contact
                assert -1e-11 <= remaining <= absorbed + 1e-11 <= onsite + 2e-11
                rows.append(dict(initial=label, time=time, absorbed=round(float(absorbed), 8),
                                 thermal_storage=round(remaining, 8), clock_area=round(float(clock_area), 8)))
        data[str(split)] = rows
    return data


def experiment(cfg):
    watts = 1e-3 * 10 ** (cfg["equivalent_dc_dBm"] / 10)
    number = cfg["reported_min_occupation"] * cfg["noise_bandwidth_Hz"]
    return dict(equivalent_dc_fW=round(watts * 1e15, 7),
                dc_current_nA=round(1e9 * math.sqrt(watts / cfg["dc_resistance_ohm"]), 6),
                equivalent_7GHz_photons_per_s=round(watts / (cfg["h_J_s"] * cfg["frequency_Hz"])),
                source_minus_absorbed_dB=round(cfg["source_dBm"] - cfg["equivalent_dc_dBm"], 2),
                mismatch_transmission=round(10 ** (-cfg["mismatch_loss_dB"] / 10), 6),
                noise_photons_per_s=round(number),
                noise_power_aW=round(number * cfg["h_J_s"] * cfg["noise_frequency_Hz"] * 1e18, 4))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with (HERE / "inputs.json").open(encoding="utf-8") as stream:
        cfg = json.load(stream)
    result = dict(carrier=carrier(cfg["chain"]), thermal=heat(cfg["heat"]),
                  finite_absorbing_clock=combined(cfg["chain"], cfg["heat"], cfg["absorber"]),
                  real_readout=experiment(cfg["metrology"]))
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3228 OK")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
