"""Calibrate a radial shift with unshifted tagged matter and compare stationary readouts."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def midpoint_simpson(function, low, high, panels):
    dx = (high-low)/panels
    return dx/6*math.fsum(
        function(low+i*dx) + 4*function(low+(i+.5)*dx) + function(low+(i+1)*dx)
        for i in range(panels)
    )


def source_rate(r, shell):
    return 1-shell["potential_length"]*(1/r-1/shell["source_radius"])


def metric(rate, model):
    local = math.sqrt((1-rate)*(1+rate))
    if model == "clock_only":
        lapse, beta = rate, 0.
    elif model == "retained_clock_coordinate_fall":
        lapse, beta = rate, -rate*local
    elif model == "unit_coordinate_fall":
        lapse, beta = 1., -rate*local
    elif model == "unit_local_fall":
        lapse, beta = 1., -local
    else:
        raise ValueError(model)
    time_component = (lapse-beta)*(lapse+beta)
    radial = lapse*lapse/time_component
    assert time_component > 0
    return lapse, beta, time_component, radial


def band_state(rate, mass, angle):
    co, si = math.cos(angle), math.sin(angle)
    soft = 2*(co-3*si)
    target = mass*math.sqrt((1-rate)*(1+rate))/rate
    def leg(k):
        return 2*(co*math.sin(k)-si*math.sin(3*k))
    low, high = 0., math.pi/4
    assert 0 <= target < leg(high)
    for _ in range(54):
        mid = (high+low)/2
        if leg(mid) < target:
            low = mid
        else:
            high = mid
    k = (high+low)/2
    deriv = 2*(co*math.cos(k)-3*si*math.cos(3*k))
    energy = math.hypot(mass, leg(k))
    assert abs(rate*energy/mass - 1) < 1.e-12
    normalized_speed = -rate*leg(k)*deriv/(soft*energy)
    return {"k_inward": -k, "v_over_c": normalized_speed, "local_kinetic": energy-mass,
            "available_capture_energy_at_outer_clock": rate*(energy-mass)}


def model_outputs(shell, model, panels):
    low, high = shell["flight_inner"], shell["flight_outer"]
    def coefficients(r):
        return metric(source_rate(r, shell), model)
    def outward(r):
        lapse, beta, _, _ = coefficients(r)
        return 1/(lapse+beta)
    def inward(r):
        lapse, beta, _, _ = coefficients(r)
        return 1/(lapse-beta)
    lo_A, hi_A = coefficients(low)[2], coefficients(high)[2]
    out_time = midpoint_simpson(outward, low, high, panels)
    in_time = midpoint_simpson(inward, low, high, panels)
    symmetric = midpoint_simpson(lambda r: 2*coefficients(r)[0]/coefficients(r)[2], low, high, panels)
    assert math.isclose(in_time + out_time, symmetric, rel_tol=1.e-12)
    return {"inward_shift_time": in_time, "outward_shift_time": out_time,
            "round_trip_on_outer_station_clock": math.sqrt(hi_A)*symmetric,
            "inner_over_outer_fixed_clock": math.sqrt(lo_A/hi_A)}


def finite_release(cfg, original, shell):
    # Original axial slice at zero transverse sine momentum, in a real staggered gauge.
    import numpy as np
    scale = cfg["sites_per_radius"]
    x = np.arange(scale*cfg["left_edge"], scale*cfg["right_edge"])/scale
    sites = np.arange(x.size)
    envelope = np.exp(-((x-shell["source_radius"])*scale)**2/(4*cfg["packet_sigma_sites"]**2))
    orbital = envelope*np.cos(np.pi*sites/2)
    orbital /= np.linalg.norm(orbital)
    soft = math.sqrt(original["squared_matter_speed"])
    angle = original["angle"]
    rows = []
    for driven in (False, True):
        rate = np.ones_like(x)
        if driven:
            rate = 1-shell["potential_length"]*(1/np.maximum(x,cfg["core_radius"])-1/shell["source_radius"])
        for mass in original["masses"]:
            block = np.diag(mass*rate*(1-2*(sites%2)))
            for arm, length in ((math.cos(angle),1),(math.sin(angle),3)):
                lower = sites[:-length]
                block[lower,lower+length] = block[lower+length,lower] = arm*np.sqrt(rate[:-length]*rate[length:])
            levels, vec = np.linalg.eigh(block)
            overlaps = vec.T @ orbital
            occupied = levels < 0
            success = float(np.sum(overlaps[~occupied]**2))
            # A local creation pulse on a full negative sea projects out occupied orbitals.
            addition = overlaps[~occupied]/math.sqrt(success)
            times = np.array(cfg["read_times"])
            evolved = vec[:,~occupied] @ (addition[:,None]*np.exp(-1j*np.outer(levels[~occupied],times*scale/soft)))
            assert np.max(np.abs(np.sum(abs(evolved)**2,axis=0)-1)) < 2.e-11
            rows.append({"rate_source_on": int(driven), "mass": mass, "addition_spectral_weight": success,
                         "mean_added_energy": float(np.sum(levels[~occupied]*addition**2)),
                         "inside_receivers_by_time": [np.sum(abs(evolved[x<rad])**2,axis=0).tolist()
                                                       for rad in cfg["read_radii"]]})
    return rows


def calculate(cfg):
    original = json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    solar = json.loads((HERE/cfg["solar_calibration"]).read_text(encoding="utf8"))
    shell = cfg["shell"]
    masses, angle = original["masses"], original["angle"]
    samples = []
    for r in shell["receivers"]:
        n = source_rate(r, shell)
        drop = [band_state(n, m, angle) for m in masses]
        samples.append({"radius": r, "rate": n, "continuum_v_over_c": -n*math.sqrt(1-n*n),
                        "band_heavy_light": drop, "metrics": {
                            name: dict(zip(["lapse","shift","A","B"], metric(n,name)))
                            for name in cfg["reference_models"]}})
    quadratures = []
    low, high = shell["flight_inner"], shell["flight_outer"]
    for panels in cfg["quadrature_panels"]:
        band_flights = [midpoint_simpson(lambda r: -1/band_state(source_rate(r, shell), m, angle)["v_over_c"],
                                         low, high, panels) for m in masses]
        def soft_inverse(r):
            n = source_rate(r, shell)
            return 1/(n*math.sqrt(1-n*n))
        soft_time = midpoint_simpson(soft_inverse, low, high, panels)
        quadratures.append({"panels": panels, "flight_heavy_light": band_flights,
                            "flight_continuum": soft_time,
                            "models": {name: model_outputs(shell, name, panels) for name in cfg["reference_models"]}})
    scale = shell["length_scale_in_lattice_sites"]/math.sqrt(original["squared_matter_speed"])
    point = quadratures[-1]["flight_heavy_light"]
    gamma, width = solar["cassini_nine_parameter_gamma_minus_one"]
    return {"units_time_in_native_lattice_units": scale, "spatial_samples": samples,
            "quadratures": quadratures, "heavy_minus_light_flight_in_native_units": scale*(point[0]-point[1]),
            "finite_quantum_release": finite_release(cfg["finite_quantum_release"], original, shell),
            "conditional_solar_test": {"same_calibrated_gm_kept_lapse_fraction_of_gr": .75,
                                       "reported_amplitude_vs_gr": 1+gamma/2, "reported_width": width/2,
                                       "dynamical_gm_multiplier_to_repair_heldout": (1+gamma/2)/.75}}


def verify(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            verify(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for x, y in zip(left, right):
            verify(x, y)
    else:
        assert math.isclose(left, right, rel_tol=5.e-10, abs_tol=1.e-12), (left,right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    table = calculate(cfg)
    target = HERE/"results.json"
    if args.check:
        verify(table, json.loads(target.read_text(encoding="utf8")))
        print("3430 two tagged bands, clock transfers and radial echoes verified")
    else:
        target.write_text(json.dumps(table, indent=2)+"\n", encoding="utf8")
