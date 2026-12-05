"""Rebuild the marked five-receiver experiment and its proper-time comparison."""
import argparse
import cmath
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def excitation_and_charge(sectors, dual):
    # Positive A/B have charges 1/0, their duals -1/0.
    charges = [(-1 if conj else 1) * (letter == "A")
               for letter, conj in zip(sectors, dual)]
    excited = [int(not conj) - charge for charge, conj in zip(charges, dual)]
    return excited, charges


def pulse_transition(phase, setting):
    # Preparation R_x(pi/2), then diagonal evolution and inverse pulse
    # R_phi^dagger. In the (I,F) order delta H = H_F-H_I.
    root = math.sqrt(2)
    amp_i = 1 / root
    amp_f = -1j * cmath.exp(-1j * phase) / root
    out_f = (1j * cmath.exp(1j * setting) * amp_i + amp_f) / root
    return abs(out_f) ** 2


def analyze(params):
    xi, qi = excitation_and_charge(params["sector_I"], params["dual"])
    xf, qf = excitation_and_charge(params["sector_F"], params["dual"])
    weights = [f - i for i, f in zip(xi, xf)]
    assert sum(xi) == sum(xf) == 5
    assert all(w == i - f for w, i, f in zip(weights, qi, qf))
    delta = params["gaps"][0]
    d2 = params["gaps"][1]
    gap_diff = d2 - delta
    hbar = params["hbar"]
    positions = params["position"]
    a, k = params["a"], params["k"]
    bias = params["slope_weight"]
    def lapse(x):
        return math.cosh(k*x) + bias*math.sinh(k*x)
    def electric(x):
        return params["potential_quadratic"]*x*x + params["potential_linear"]*x
    def linear_read(fn):
        return sum(w * fn(x) for w, x in zip(weights, positions))
    def fake_bias(x):
        return electric(x) + delta*(1-lapse(x))
    proper, potential = linear_read(lapse), linear_read(electric)
    assert math.isclose(proper, 2 * (math.cosh(k*a) - 1), abs_tol=1e-14)
    def clock_spectrum(gap):
        return [gap*lapse(x) - electric(x) for x in positions]
    one_gap_equivalent = all(math.isclose(value, delta-fake_bias(x),
                              abs_tol=1e-14)
                             for value, x in zip(clock_spectrum(delta), positions))
    assert one_gap_equivalent
    pi = Fraction(*params["population_A"])**6
    pf = Fraction(*params["population_B"])**6
    steps = [0, math.pi/2, math.pi, 3*math.pi/2]
    rows, decoded = [], []
    for gap, offset in zip(params["gaps"], params["transport_offsets"]):
        measured = []
        for t in params["dwell"]:
            phase = t*(gap*proper-potential)/hbar + offset
            trans = [pulse_transition(phase, z) for z in steps]
            heat = [float(5*delta*(pi-pf))*v for v in trans]
            assert max(abs(v - (1-math.cos(phase+z))/2)
                       for v, z in zip(trans, steps)) < 1e-14
            c = (heat[2]-heat[0])/(heat[2]+heat[0])
            s = (heat[1]-heat[3])/(heat[1]+heat[3])
            z = complex(c, s)
            assert abs(z-cmath.exp(1j*phase)) < 1e-13
            measured.append(z)
            rows.append({"gap":gap,"hold":t,"phase":phase,
                         "Q_energy_received_per_launch_at_four_settings":heat,
                         "p_forward_at_zero_setting":float(pi)*trans[0],
                         "p_reverse_at_zero_setting":float(pf)*trans[0]})
        decoded.append(measured[1] * measured[0].conjugate())
    exposure = params["dwell"][1] - params["dwell"][0]
    phase_change = cmath.phase(decoded[1] * decoded[0].conjugate())
    inferred = hbar*phase_change/(gap_diff*exposure)
    assert math.isclose(inferred, proper, abs_tol=1e-13)
    # Numerical tidal integration uses four composite Simpson integrals on
    # [0,a], pairs +x and -x, and a separately specified tidal constant.
    n = 1024
    tidal = k*k
    val = 0.0
    for j in range(n+1):
        x = a*j/n
        coefficient = 1 if j in (0,n) else (4 if j % 2 else 2)
        val += coefficient * (a-x) * (lapse(x)+lapse(-x)) * tidal
    val *= a/n/3
    assert abs(val-proper) < 1e-13
    # Matching independent bias at gap 1 fails at gap 2 by this phase.
    differences = []
    for gap in params["gaps"]:
        gap_rate = linear_read(lambda x: gap*lapse(x)-electric(x))
        fake_rate = linear_read(lambda x: gap-fake_bias(x))
        differences.append(exposure*(gap_rate-fake_rate)/hbar)
    assert abs(differences[0]) < 1e-13 and abs(differences[1]-phase_change) < 1e-13
    maxerr = 4*math.asin(params["finite_complex_error"])
    drift = params["potential_integral_drift_bound"]
    return {"excitation_difference":weights,"total_excitation_I_F":[sum(xi),sum(xf)],
            "initial_I_F_probability":[str(pi),str(pf)],"I_to_F_vs_reverse_weight":str(pi/pf),
            "reference_switch_work_in_active_sector":5*gap_diff,
            "proper_time_linear_combination_over_hold":proper*exposure,
            "quadratic_tidal_component":tidal,"weighted_tidal_integral":val,
            "potential_spatial_difference":potential,"clock_difference_from_heat":inferred,
            "flat_competitor_residual_phase_by_gap":differences,
            "single_gap_equivalence":one_gap_equivalent,"rows":rows,
            "full_launch_heat_contrast_scale":float(5*delta*(pi-pf)),
            "max_error_lapse_difference_four_readouts":(hbar*maxerr+drift)/(abs(gap_diff)*exposure)}


def clean(value):
    if isinstance(value, float):
        return round(value,14)
    if isinstance(value,list):
        return [clean(x) for x in value]
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    return value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(analyze(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    encoded=(json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==encoded, "result does not match archived replay"
    else:
        out.write_bytes(encoded)
    print("PASS 2625",hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
