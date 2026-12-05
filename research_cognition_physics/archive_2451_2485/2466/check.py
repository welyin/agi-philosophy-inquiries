"""Published circuit constants, two independently checkable holdouts, no curve extraction."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rounded(value, digits=6):
    return round(float(value), digits)


def maximize(fn, left, right):
    """Local maximum of a smooth single resonance in the specified window."""
    for _ in range(90):
        a = (2 * left + right) / 3
        b = (left + 2 * right) / 3
        if fn(a) < fn(b):
            left = a
        else:
            right = b
    return (left + right) / 2


def peak(setting, base, inductance, include_reader):
    tag, cap, read_cap = setting

    def magnitude(freq):
        w = 2 * math.pi * freq
        z_l = base["series_resistance_ohm"] + 1j * w * inductance
        z_core = 1 / (1 / z_l + 1 / base["shunt_resistance_ohm"]
                      + 1j * w * base["stray_capacitance_pF"] * 1e-12)
        read_conductance = 1 / base["readout_input_ohm"] if include_reader else 0
        z_read = 1 / (read_conductance + 1j * w * read_cap * 1e-9)
        z_cap = 1 / (1j * w * cap * 1e-9)
        return abs(z_read / (z_cap + z_read + z_core))

    left, right = 0.8 * tag, 1.2 * tag
    max_f = maximize(magnitude, left, right)
    assert max(magnitude(left), magnitude(right)) < magnitude(max_f)
    return max_f, magnitude(max_f)


def run():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    base = inp["bare"]
    settings = inp["switches_f_Hz_C_nF_Cr_nF"]
    reported_l = base["inductance_H"]
    calibrations = []
    for spec in settings:
        f0, _, cr = spec
        row = {"reported_Hz": f0, "reader_admittance_ratio_G_over_omegaCr":
               rounded(1 / (base["readout_input_ohm"] * 2 * math.pi * f0 * cr * 1e-9))}
        for loaded, name in [(False, "open"), (True, "loaded")]:
            freq, amplitude = peak(spec, base, reported_l, loaded)
            row[name] = {"peak_Hz": rounded(freq, 3), "peak_voltage_ratio": rounded(amplitude, 4)}
        calibrations.append(row)
    assert abs(calibrations[-1]["loaded"]["peak_Hz"] - 335) < 0.3
    assert calibrations[-1]["open"]["peak_Hz"] > 344

    # Alternative calibration deliberately does not see the fourth frequency.
    # Accuracy is limited by the printed (rounded) component values.
    def objective(inductance):
        return -sum((peak(spec, base, inductance, True)[0] / spec[0] - 1) ** 2
                    for spec in settings[:3])

    fitted = maximize(objective, 240.0, 280.0)
    heldout = {name: rounded(peak(settings[-1], base, fitted, loaded)[0], 2)
               for name, loaded in [("open_prediction_Hz", False), ("loaded_prediction_Hz", True)]}
    heldout["three_setting_fit_H"] = rounded(fitted, 2)

    # The only dependencies in this model are e(nu)=even and o(nu)=odd.
    # No values are assigned to the actual susceptibility of the rotor.
    a, b, t = (inp["planned_challenge_Hz"][k] for k in ("a", "b", "center"))
    points = [[a,t+b],[a,t-b],[b,t+a],[b,t-a]]
    def coefficients(f, F, odd):
        vec = {}
        for nu in (f + F, f - F):
            sign = -1 if odd and nu < 0 else 1
            vec[abs(nu)] = vec.get(abs(nu), 0) + sign
        return vec

    expansions = {}
    for name, odd, signs in [("inductive",False,[1,1,-1,-1]),
                             ("resistive_per_Hz",True,[1,-1,-1,1])]:
        rows = [coefficients(f,F,odd) for f,F in points]
        args = sorted(set().union(*rows))
        vectors = [[row.get(x,0) for x in args] for row in rows]
        assert all(sum(s * v[i] for s,v in zip(signs,vectors)) == 0 for i in range(len(args)))
        expansions[name] = {"positive_slip_magnitudes_Hz":args, "coefficient_rows":vectors,
                            "zero_residual_weights":signs}
    extra = inp["separate_apparatus"]
    rotor = extra["initial_rotation_Hz"]
    m = extra["m"]
    band = extra["reported_bandpass_Hz"]
    assert max(band) < m * rotor
    bounds = sorted(m * rotor / f - 1 for f in band)
    return {
        "status": "Published baseline numbers and conditional predictions; no re-fit of archived raw rotor sweeps.",
        "bare_circuit": calibrations, "heldout_fourth": heldout,
        "proposed_four_settings_field_rotor_Hz": points, "slip_expansions": expansions,
        "separate_quadrupole": {
            "corotation_for_fixed_probe_Hz": rounded(extra["nominal_fixed_probe_Hz"]/m),
            "implied_P2_peak_Vrms_from_reported_ratio": rounded(extra["published_high_loss_P2_voltage_gain"] *
                       extra["published_high_loss_P2_reference_peak_Vrms"]),
            "initial_nominal_slip_range_Hz": [f - m * rotor for f in band],
            "conditional_rotor_heat_per_net_EM_unit": [rounded(v) for v in bounds],
            "conditional_EM_per_removed_mechanical_unit": [rounded(f / (m*rotor)) for f in band],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    data = (json.dumps(result, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
