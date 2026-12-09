"""Cross-path mechanical fluctuations in the finite 3755 mobile charge bridge."""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def old_bridge():
    spec = importlib.util.spec_from_file_location("mobile_bridge_3755", HERE / "../3755/check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def roundtrip(d):
    old = old_bridge()
    network, charge, m = [read(d[k]) for k in ("network", "pinned_calibration", "mobile")]
    mobile_check = read(d["mobile_nominal_results"])
    settings = read(d["pinned_settings"])
    temperatures = network["temperatures_K"]
    z = m["z"]
    dz = settings["variance_halfwidth_rad2"] / charge["face_variance_per_z"][1]
    h, kb = network["Planck_Js"], network["Boltzmann_J_per_K"]
    ell = network["length_unit_m"]
    slope = d["one_path_slope_Hz_per_x"]
    tau = d["cold_work_overlap"]
    gap = 2*kb*temperatures[0]/h*math.atanh(tau)
    force_one = h*slope/ell*1e18

    def at(zv, index):
        T = temperatures[index]
        b = h*1e9 / (kb*T)
        modes = [dict(old.spectrum(network, zv, s)[0]) for s in (0,1,-1)]
        direct, loop, reverse = modes
        for f in loop:
            assert abs(loop[f] - reverse[f]) < 1e-12
            assert loop[f] >= direct[f]-1e-13
        var = sum((u-direct[f])/math.tanh(b*f/2) for f, u in loop.items())
        assert math.isclose(var, zv*charge["face_variance_per_z"][index+1], rel_tol=2e-12)
        V = math.exp(-var/2)
        moments = [old.thermal(network, m, list(row.items()), T) for row in modes[:2]]
        K, L = [a["spring_softening_magnitude_pN_per_m"][0] for a in moments]
        if zv == z:
            for i, value in enumerate([K,L]):
                saved = mobile_check["rows"][i]["thermal"][index]["spring_softening_magnitude_pN_per_m"][0]
                assert math.isclose(value, saved, rel_tol=1e-9)
        errors = [a["absolute_quadrature_error_per_GHz_at_most"] for a in moments]
        factor = h*slope*slope/ell**2 * 1e3
        return V, K, L, [e*factor for e in errors]

    tables = []
    for i,T in enumerate(temperatures):
        V, K, L, err = at(z,i)
        markers = {"common":1., "degenerate_register":tau,
                   "gapped_register":math.tanh(h*gap/(2*kb*T)), "orthogonal_record":0.}
        rows = {}
        for name, v in markers.items():
            visibility = V*v
            phases = [math.pi*f for f in d["phase_radians_in_units_pi"]]
            var_phi = [2*force_one**2*(1 + visibility*math.cos(phi)) for phi in phases]
            stiffness = [K+L+2*visibility*K*math.cos(phi) for phi in phases]
            assert min(stiffness) > 0 and min(var_phi) > 0
            rows[name] = {
                "work_overlap":v,"equal_time_visibility":visibility,
                "extra_force_variance_aN2_0_90_180_270_deg":var_phi,
                "spring_softening_pN_per_m_0_90_180_270_deg":stiffness,
                "hot_or_cold_0_minus_pi_spring_pN_per_m":4*visibility*K,
                "thermal_spring_visibility":2*visibility*K/(K+L),
                "conditional_Bell_return_fidelity":(1+visibility)/2
            }
        endpoints = [at(zv,i) for zv in (z+dz,z-dz)]
        lower = 4*endpoints[0][0]*(endpoints[0][1]-endpoints[0][3][0])
        upper = 4*endpoints[1][0]*(endpoints[1][1]+endpoints[1][3][0])
        eps = d["example_relative_error_per_band_power_against_direct"]
        phase_error = d["example_phase_error_rad"]
        # Errors are independent deterministic absolute half-widths measured in
        # direct-band power. Allow an error also in the common denominator.
        def observed_range(v):
            return [(endpoints[0][0]*v*math.cos(phase_error)-eps/2)/(1+eps),
                    (endpoints[1][0]*v+eps/2)/(1-eps)]
        tables.append({"T_K":T, "face_variance":-2*math.log(V), "V":V,
                       "V_interval_from_cold_calibration":[endpoints[0][0],endpoints[1][0]],
                       "phase_rows":rows, "spring_phase_difference_interval_common": [lower,upper],
                       "finite_band_contrast_interval_marker_test":{
                           k:observed_range(v) for k,v in markers.items() if k != "orthogonal_record"},
                       "nominal_spring_error_0_or_pi_pN_per_m_at_most":(1+2*V)*err[0]+err[1]})
    c, g = "degenerate_register","gapped_register"
    assert math.isclose(tables[0]["phase_rows"][c]["equal_time_visibility"],
                        tables[0]["phase_rows"][g]["equal_time_visibility"])
    assert tables[1]["finite_band_contrast_interval_marker_test"][g][1] < tables[1]["finite_band_contrast_interval_marker_test"][c][0]
    return {"absolute_z_interval":[z-dz,z+dz], "marker_gap_Hz":gap, "thermal_rows":tables}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    def digits(x):
        if isinstance(x, dict):
            return {k:digits(v) for k,v in x.items()}
        if isinstance(x, list):
            return [digits(v) for v in x]
        return float(format(x, ".10g")) if isinstance(x, float) else x
    values = digits(roundtrip(read("inputs.json")))
    path = HERE / "results.json"
    if p.parse_args().check:
        if values != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("stored cross path test differs")
        print("3757: symmetry shells, flux visibility, two-temperature stiffness and register tests verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
