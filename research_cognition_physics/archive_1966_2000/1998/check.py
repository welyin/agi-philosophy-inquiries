"""Check a solar/laboratory transfer on Ga and the propagation used for that transfer."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def survival(s12, double13, beta):
    c = 1 - 2*s12
    sine = 2*math.sqrt(s12*(1-s12))
    s13 = (1-math.sqrt(1-double13))/2
    vacuum_projection = (1+c*(c-beta)/math.hypot(c-beta, sine))/2
    return s13**2 + (1-s13)**2*vacuum_projection


def check_spectrum(s12, double13):
    c = 1 - 2*s12
    sine = 2*math.sqrt(s12*(1-s12))
    s13 = (1-math.sqrt(1-double13))/2
    previous = 1.
    # Start matter eigenstates adiabatically and read the vacuum eigenstates in the electron port.
    for beta in (0., .01, .1, c, .6, 1., 3., 100.):
        _, eigenvectors = np.linalg.eigh([[beta-c, sine], [sine, c-beta]])
        two_flavor = np.dot(eigenvectors[0]**2, [1-s12, s12])
        probability = s13**2 + (1-s13)**2*two_flavor
        assert math.isclose(probability, survival(s12, double13, beta), abs_tol=1e-13)
        assert probability <= previous
        previous = probability


def interval(triple, width):
    center, down, up = triple
    return center-width*down, center+width*up


def calculate(config):
    rows = config["solar_rows"]
    rates = {name: flux*cross*1e-10 for name, cross, flux, _ in rows}
    assert all(abs(rates[name]-rate)<.04 for name, _, _, rate in rows)
    obs, theory, lab = [config[k] for k in ("solar_observed","solar_expected","artificial_ratio")]
    assert math.isclose(sum(row[3] for row in rows), theory[0])
    comparisons = {}
    for width in (1, 2):
        ol, oh = interval(obs, width)
        tl, th = interval(theory, width)
        al, ah = interval(lab, width)
        sl, sh = ol/th, oh/tl
        comparisons[str(width)] = {"solar_k": [sl, sh], "artificial_k": [al, ah],
                                   "intersection": [max(sl,al),min(sh,ah)] if max(sl,al)<=min(sh,ah) else None}
    assert comparisons["1"]["intersection"] is None and comparisons["2"]["intersection"]
    central = obs[0]/theory[0]
    coverage = (1-central)/(1-lab[0])
    loose_coverage = (1-comparisons["1"]["solar_k"][0])/(1-comparisons["1"]["artificial_k"][1])
    assert math.isclose(1-coverage*(1-lab[0]),central)

    luminosity, _ = config["irradiance_in_1e10_MeV_cm-2_s-1"]
    Q = config["fusion_Q_MeV"]
    pp_factor = .980*(1-.088*config["pep_to_pp"])
    fluxes = {row[0]: row[2]*1e-10 for row in rows}
    rest = .939*fluxes["Be7"] + .936*fluxes["CNO"] + .496*fluxes["B8"]
    pp = (2*luminosity/Q-rest)/pp_factor
    assert abs(pp-fluxes["pp"]) < .002
    variable = rows[0][3]+rows[1][3]
    boost = (obs[0]/lab[0] - (theory[0]-variable))/variable
    needed_pp = boost*fluxes["pp"]
    needed_luminosity = Q*(pp_factor*needed_pp+rest)/2
    assert math.isclose(lab[0]*(boost*variable + theory[0]-variable), obs[0])

    s12, e12 = config["sin2_theta12"]
    d13, e13 = config["sin2_double_theta13"]
    central_vacuum = survival(s12,d13,0.)
    rectangular_max = survival(s12-e12, d13-e13,0.)
    for x in (s12-e12, s12, s12+e12):
        for y in (d13-e13, d13, d13+e13):
            check_spectrum(x,y)
            assert survival(x,y,0.) <= rectangular_max
    min_printed = config["pp_survival_printed"][0]
    radicand_as_printed = (1-2*s12)**2-4*s12*(1-s12)
    assert radicand_as_printed < 0 and rectangular_max < min_printed
    pp_cross, e_cross = config["unoscillated_pp_cross_in_1e-45"]
    e_flux = config["pp_flux_error_in_1e10"]
    pp_caps = {}
    for width in (0,1,2):
        max_survival = survival(s12-width*e12,d13-width*e13,0.)
        pp_caps[str(width)] = 10*(pp_cross+width*e_cross)*(fluxes["pp"]+width*e_flux)*max_survival
    assert pp_caps["0"] < pp_caps["1"] < pp_caps["2"] < rows[0][3]
    return {
        "SNU_from_rounded_columns": rates,
        "common_factor_marginal_rectangles": comparisons,
        "maximum_same_window_solar_weight": {"central": coverage, "one_width":loose_coverage},
        "conditional_pp_and_pep_rescaling": {
            "pp_from_photon_luminosity_in_1e10": pp, "rate_multiplier": boost,
            "required_pp_in_1e10": needed_pp, "required_irradiance_in_1e10":needed_luminosity,
            "relative_irradiance_increase": needed_luminosity/luminosity-1},
        "propagation_audit": {
            "printed_radicand_at_zero":radicand_as_printed,
            "central_daytime_vacuum_upper":central_vacuum,"one_width_vacuum_upper":rectangular_max,
            "pp_SNU_ceiling_if_printed_pp_band_was_used": rows[0][3]*central_vacuum/min_printed,
            "pp_SNU_ceiling_one_width_same_kernel": rows[0][3]*rectangular_max/min_printed,
            "table5_same_spectrum_pp_SNU_upper_by_rectangle_width": pp_caps,
            "effective_pp_survival_implied_by_two_tables": rows[0][1]/(10*pp_cross)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    path = HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != output:
            raise SystemExit("Solar/Ga transfer changed")
    else:
        path.write_text(output,encoding="utf-8")
    print("1998",hashlib.sha256(output.encode()).hexdigest()[:12])
