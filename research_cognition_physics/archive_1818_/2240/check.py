"""Finite-window source, radial gradiometer sample, and real compensated cross term."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def inherited(key):
    return json.loads((HERE / CFG[key]).read_bytes())


SOURCE = inherited("thermal_source")
CAL = inherited("source_calibration")


def rnd(value):
    return float(f"{value:.11g}") + 0.


def stress_windows():
    params = CFG["diagnostic_support"]
    mu, d = params["reduced_mass_kg"], params["spacing_m"]
    omega = 2*math.pi*params["frequency_Hz"]
    cell = CAL["h_SI"]*CAL["one_cell_frequency_hz"]
    energy = params["independently_preloaded_energy_cells"] * cell
    amplitude = math.sqrt(2*energy/mu) / omega
    contrast_scale = 2*mu*d*amplitude*omega**2
    result = []
    for a,b in [(0., math.pi/2), (math.pi/2, math.pi), (0., 2*math.pi)]:
        boundary = -contrast_scale*(math.sin(b)-math.sin(a))/(b-a)
        if a == 0 and b == 2*math.pi:
            assert abs(boundary) < abs(contrast_scale)*1e-15
            boundary = 0.
        # Difference of two kinetic virials and two spring virials:
        # squared speeds cancel, spring tensions at the two equilibrium arms add.
        points = 4000
        direct = sum(-contrast_scale*math.cos(a+(i+.5)*(b-a)/points)
                     for i in range(points)) / points
        assert abs(direct-boundary) < contrast_scale*1e-7
        result.append(rnd(boundary))
    return {"available_support_excitation_J": rnd(energy), "A_m": rnd(amplitude),
            "quarter_window_s": rnd(math.pi/(2*omega)),
            "mean_stress_N_minus_J_J_for_first_second_quarter_and_period": result,
            "first_window_in_energy_cells": rnd(result[0]/cell)}


def pair_response(radius, z, cosine, half_span):
    # Responses are normalized by 2Gm/R^3, and are linear in real signed masses.
    def stretch(r):
        delta = r - z*cosine
        d2 = r*r - 2*r*z*cosine + z*z
        return (3*delta*delta-d2)/d2**2.5

    def acceleration(r):
        return -(r-z*cosine)/(r*r-2*r*z*cosine+z*z)**1.5

    norm = radius**3/2
    exact = norm*stretch(radius)
    measured = norm*(acceleration(radius+half_span)-acceleration(radius-half_span))/(2*half_span)
    return exact, measured


def omitted_mass_tail(x, first_degree):
    # Absolute tail of sum ((l+1)(l+2)/2) x^l, using positive terms.
    n = first_degree
    return x**n/2 * ((n+1)*(n+2)/(1-x) + (2*n+3)*x/(1-x)**2
                     + x*(1+x)/(1-x)**3)


def angular_holdout():
    actual = inherited("original_branches")
    extended = inherited("extended_receiver")
    assert actual["contrasts"] == 300 and actual["independent_contrasts"] == 29
    assert extended["stock"]["two_transaction_final_j_work_offset_receiver_offset"] == [1,-9,14]
    assert SOURCE["active"]["completed_fraction"] == 1.
    locations = CAL["rotor_work_heat_in_L"]
    cfg = CFG["radial_tidal_array"]
    # Symmetry reduces the six and eight material detector directions to these z-cosines.
    axes = [0.,0.,0.,0.,1.,-1.]
    corners = [-1/math.sqrt(3),1/math.sqrt(3)]*4
    weights = cfg["axis_normalized_weights"]
    assert math.isclose(weights[0]/3+weights[1]/9,1/5)
    out = []
    for radius in cfg["radii_in_L"]:
        halfspan = cfg["half_separation_over_radius"]*radius
        for key in ("3", "-3"):
            # Actual source measurement N minus J, in original energy-cell units.
            n = SOURCE["active"]["ends"]["0"][0]
            j = SOURCE["active"]["ends"][key][0]
            coeff = [n[0]**2-j[0]**2,n[1]-j[1],-int(key)]
            assert sum(coeff) == 0
            exact, measured = [], []
            for directions in (axes,corners):
                pairs = [pair_response(radius,z,c,halfspan)
                         for c in directions for z in locations]
                exact.append(sum(p[0]*coeff[k%3] for k,p in enumerate(pairs))/len(directions))
                measured.append(sum(p[1]*coeff[k%3] for k,p in enumerate(pairs))/len(directions))
            weighted = sum(w*v for w,v in zip(weights,exact))
            true_pair = sum(w*v for w,v in zip(weights,measured))
            variation = sum(abs(c) for c in coeff)
            x = max(locations)/radius
            bound = sum(abs(c)*omitted_mass_tail(z/radius,6) for c,z in zip(coeff,locations))
            h = halfspan/radius
            spacing_error = 2*variation*h*h/(1-x-h)**5
            assert abs(weighted) <= bound and abs(weighted-true_pair) <= spacing_error
            out.append({"R_over_L":radius,"Q_over_cell":int(key),"N_minus_J":coeff,
                        "six_axis":rnd(exact[0]),"eight_corners":rnd(exact[1]),
                        "fourteen_directions":rnd(weighted),
                        "fourteen_finite_separations":rnd(true_pair),
                        "angular_tail_bound":rnd(bound),"baseline_error_bound":rnd(spacing_error)})
    return out


def compensated_interaction():
    data = CFG["conditional_energy_transport"]
    corners = data["tested_normal_endpoints_w_h"]
    tagged = [int(pair == data["transfer_at"]) for pair in corners]
    diff = [1,-1,-1,1]
    assert sum(i*j for i,j in zip(tagged,diff)) == 1
    def inward(r, a):
        return (Fraction(1,(r-a)**2)+Fraction(1,(r+a)**2))/2
    inner, outer = data["two_pairs_radii_in_L"]
    results = [inward(r,inner)-inward(r,outer) for r in data["independent_axial_probe_radii_in_L"]]
    assert results[0] != results[1] and all(v<0 for v in results)
    return {"whole_shell_mixed_difference":0,
            "individual_interaction_debit_in_cells":2*data["each_of_two_pulses_in_energy_cells"],
            "two_point_mixed_differences_in_G_times_debit_mass_over_L2":[str(x) for x in results],
            "second_over_first":str(results[1]/results[0])}


def run():
    return {"round":2240,"independent_quarter_windows":stress_windows(),
            "static_angular_sampling_in_common_mass_units":angular_holdout(),
            "compensated_cross_source":compensated_interaction()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    data = json.dumps(run(),indent=2) + "\n"
    result = HERE / "results.json"
    if check:
        if result.read_text(encoding="utf-8") != data:
            raise SystemExit("2240 result mismatch")
    else:
        result.write_bytes(data.encode())
    print("2240 checked", hashlib.sha256(data.encode()).hexdigest()[:12])
