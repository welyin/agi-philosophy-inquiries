"""Plane-integrated first-pass displacement in an elastic mirror."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = 299792458.0


def acoustic_speeds(material):
    rho = material["density_kg_m3"]
    young = material["young_Pa"]
    nu = material["poisson"]
    shear = young / (2 * (1 + nu))
    bulk = young / (3 * (1 - 2 * nu))
    return math.sqrt((bulk + 4 * shear / 3) / rho), math.sqrt(shear / rho)


def thermal_check(depth, thickness, speed):
    # Unit-area normal stress integrated in the lateral plane, after a
    # sudden temperature rise on the front. Odd reflection enforces zero traction.
    def odd_load(z):
        magnitude = np.maximum(1 - abs(z) / depth, 0)
        return -np.sign(z) * magnitude

    # Relative to time L/c; midpoint cells avoid quadrature at the stress jump.
    step = depth / (2048 * speed)
    t = (np.arange(8192) - 4096 + .5) * step
    reduced_velocity = -odd_load(-speed * t)
    signed = np.sum(reduced_velocity) * step
    abs_area = np.sum(abs(reduced_velocity)) * step
    return {
        "relative_final_area": float(abs(signed) / abs_area),
        "single_lobe_fraction_of_absolute_area": float(np.sum(reduced_velocity[t < 0]) * step / abs_area),
        "first_heat_arrival_us": 1e6 * (thickness - depth) / speed,
    }


def run():
    d = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    slab = d["fused_silica_2018"]
    old = d["fused_silica_2015"]
    meter = d["force_meter_2024"]
    new = d["prospective_central_map"]
    cp, cs = acoustic_speeds(slab)
    impedance = slab["density_kg_m3"] * cp
    factor = meter["HALO_W"] / meter["thermal_W"]
    gain_lo = ((meter["HALO_W"] - meter["HALO_expanded_W"]) /
               (meter["thermal_W"] + meter["thermal_expanded_W"]))
    gain_hi = ((meter["HALO_W"] + meter["HALO_expanded_W"]) /
               (meter["thermal_W"] - meter["thermal_expanded_W"]))
    E, u, R = (slab[k] for k in ("pulse_energy_J", "energy_reported_half_width_J", "R"))
    # Forward escape or absorption in vacuum-equivalent external ports.
    beta_lo, beta_hi = 2 * R, 1 + R
    Jlo = (E-u) * beta_lo * gain_lo / C
    Jhi = (E+u) * beta_hi * gain_hi / C
    nominal_J = E * (beta_lo+beta_hi) / (2*C)
    zfrac = new["material_impedance_fraction"]
    area_lo = 2 * Jlo / (impedance * (1+zfrac))
    area_hi = 2 * Jhi / (impedance * (1-zfrac))
    error = new["readout_integrated_error_m3"] + new["all_other_integrated_nuisance_m3"]
    L = slab["thickness_m"]
    depth = new["max_front_heat_depth_m"]
    gate = new["gate_s"]
    lo_gate = (L+depth) / cp + slab["duration_s"]
    hi_gate = min((3*L-depth)/cp, (slab["radius_m"]-slab["laser_radius_m"])/cp)
    aperture = slab["laser_radius_m"] + math.sqrt((cp*gate)**2-(L-depth)**2)
    P_us = old["thickness_m"] * 1e6 / cp
    S_us = old["thickness_m"] * 1e6 / cs
    predicted = [P_us,S_us,3*P_us,2*P_us+S_us]
    heat = thermal_check(depth,L,cp)
    assert heat["relative_final_area"] < 1e-13
    assert abs(heat["single_lobe_fraction_of_absolute_area"]-.5) < 1e-12
    assert lo_gate < gate < hi_gate and aperture < slab["radius_m"]
    assert max(abs(x-y) for x,y in zip(predicted,old["reported_P_S_3P_2PS_us"])) < .005
    assert area_lo - error > .5 * area_hi + error
    return {
        "speeds_P_S_m_s": [cp,cs], "specific_impedance": impedance,
        "HALO_thermal_ratio_and_rectangle": [factor,gain_lo,gain_hi],
        "nominal_air_as_vacuum_impulse_nNs": nominal_J * 1e9,
        "conditionally_transferred_impulse_nNs": [Jlo * 1e9,Jhi * 1e9],
        "thin_mirror_ray_times_us":predicted,
        "thermal_peak_reduction_factor":old["initial_heat_al_pm"]*1000/old["residual_heat_tube_fm"],
        "P_to_residual_thermal_peak_ratio":old["longitudinal_peak_pm"]*1000/old["residual_heat_tube_fm"],
        "prospective_volume_without_NIST_gain_m3":2*nominal_J/impedance,
        "prospective_volume_rect_m3":[area_lo,area_hi],
        "prospective_full_response_measured_m3":[area_lo-error,area_hi+error],
        "prospective_half_response_measured_m3":[.5*area_lo-error,.5*area_hi+error],
        "minimal_separation_m3":(area_lo-error)-(.5*area_hi+error),
        "allowed_time_gate_us":[lo_gate*1e6,hi_gate*1e6],
        "central_map_radius_at_gate_mm":aperture*1000,
        "mean_surface_displacement_fm":2*nominal_J/impedance/(math.pi*aperture**2)*1e15,
        "normalized_heat_wave":heat,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = HERE / "results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        expected = json.loads(target.read_text(encoding="utf8"))
        assert result.keys() == expected.keys()
        for key in result:
            if isinstance(result[key], dict):
                assert result[key].keys() == expected[key].keys()
                for item,value in result[key].items():
                    assert math.isclose(value, expected[key][item], rel_tol=1e-12, abs_tol=1e-30)
            else:
                assert np.allclose(result[key], expected[key], rtol=1e-12, atol=1e-30), key
        print("3051 main checks passed")
