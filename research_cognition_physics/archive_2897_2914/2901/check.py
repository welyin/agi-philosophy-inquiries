"""From independent velocity readings to a returning clock receipt, in hbar=1 units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["old_clock"])
    old_data = read(cfg["old_clock_receipts"])
    mass = sum(old["ground_rest_energies"]) + old["gap"]
    c = cfg["guide_speed"]
    a = cfg["hopping_length"]
    strength = cfg["additional_hopping_strength"]
    p = cfg["impulse"]
    sigma = cfg["momentum_sigma"]
    tau = cfg["dwell"]
    h = cfg["velocity_grid_step"]
    stop = cfg["velocity_grid_endpoint"]
    err = cfg["calibration_velocity_error"]
    curv = cfg["differential_velocity_curvature_bound"]
    recoil_clock = cfg["reference_gap_zero_error"]
    rx = cfg["receiver_halfwidth"]
    delta = cfg["shuttle_width"]
    eta = cfg["ramp_duration"]
    rail = cfg["actuator_cutoff"]
    inertia = cfg["shuttle_inertia"]
    assert old["hbar"] == cfg["reference_hbar"] == 1 and 0 < p < stop
    assert abs(round(p/h)*h - p) < 1e-15 and strength*a**3 <= curv

    grid = np.arange(round(stop/h)+1)*h
    vel = strength*a*np.sin(a*grid)
    nodes = round(p/h)
    area = h*(sum(vel[1:nodes])+(vel[0]+vel[nodes])/2)
    phi = 2*tau*area
    phase_table_error = 2*tau*(recoil_clock + p*(err+h*h*curv/12))
    # Interpolation and adjacent secants bound the value and derivative on the measured interval.
    max_velocity_difference = max(abs(vel)) + err + curv*h*h/8
    slope_bound = max(abs(np.diff(vel)))/h + 2*err/h + curv*h/2
    excluded = math.erfc((stop-p)/(math.sqrt(2)*sigma))
    phase_packet_error = tau*slope_bound*sigma**2 + 2*excluded
    smooth_phase_error = (delta+3*eta)*(recoil_clock+stop*max_velocity_difference)+2*excluded

    # Heisenberg x moments in the ideal linear clock under spatially uniform impulses.
    total_time = 2*tau + 3*eta + delta
    vmax = c + strength*a
    accel_p = c*c/mass + strength*a*a
    xnorm = 1/(2*sigma) + total_time*vmax
    x2norm = (math.sqrt(3)/(4*sigma*sigma) + 2*total_time*vmax/(2*sigma)
              + (total_time*vmax)**2 + total_time*accel_p)
    missed = (xnorm/rx)**2
    rail_error = 4*p*x2norm/rail
    # For the clipped autonomous Hamiltonian, V is bounded with two bounded z derivatives.
    fmax = 4*p/eta
    v1 = rail*2*p*math.tau/eta**2
    v2 = rail*2*p*math.tau**2/eta**3
    z1 = math.tau/(math.sqrt(3)*delta)
    z2 = math.tau**2/(math.sqrt(3)*delta**2)
    shuttle_error = total_time*(z2+total_time*(2*v1*z1+v2)+total_time**2*v1**2)/(2*inertia)
    # Relativistic shuttle biased to group speed 1, curvature bounded by 1/inertia.
    clock_start_energy = inertia*old["c"]**2/math.sqrt(1-1/old["c"]**2)
    external_error = cfg["preparation_readout_probability_error"]
    phase_total = phase_table_error + phase_packet_error + smooth_phase_error
    prob_error = phase_total/2 + missed + rail_error + shuttle_error + external_error

    # Held-out direct quadrature, using the actual dispersions of this witness.
    # The point-data estimator above used velocity samples only.
    phase_integrand = lambda k: 2*tau*strength*(1-np.cos(a*p)*np.cos(a*k))
    def wave_integral(order):
        points, weights = np.polynomial.hermite.hermgauss(order)
        return np.dot(weights, np.exp(-1j*phase_integrand(math.sqrt(2)*sigma*points)))/math.sqrt(math.pi)
    z = wave_integral(48)
    assert abs(z - wave_integral(80)) < 1e-13
    gh, weights = np.polynomial.hermite.hermgauss(64)
    zcounter = np.dot(weights, np.exp(-2j*tau*strength*(1-np.cos(a*math.sqrt(2)*sigma*gh))))/math.sqrt(math.pi)
    rng = np.random.default_rng(2901)
    for k in rng.uniform(-1,1,20):
        kinetic = lambda u: np.hypot(mass,c*u)
        left = lambda u: kinetic(u) + strength*(1-np.cos(a*u))
        direct = tau*((left(k+p)-kinetic(k+p))+(left(k-p)-kinetic(k-p)))
        assert abs(direct-phase_integrand(k)) < 5e-14
    centre = [(1+math.cos(phi))/2, (1+math.sin(phi))/2]
    ideal = [(1+z.real)/2, (1-z.imag)/2]
    assert all(abs(x-y)<prob_error for x,y in zip(centre,ideal))
    old_phase = old_data["cargo_only_free_phase_difference"] + old_data["reference_only_free_phase_difference"]
    assert abs(old_phase) < 1e-13 and old_data["whole_free_phase_difference"] == 0
    assert abs(old_data["total_energy"]-mass/math.sqrt(1-(old["speed"]/old["c"])**2))<1e-13
    return {"common_rest_energy":mass,"old_total_free_phase":old_phase,
            "old_total_energy":old_data["total_energy"],"momentum_grid":grid.tolist(),
            "velocity_difference_table":vel.tolist(),"phase_central_trapezoid":phi,
            "errors":{"phase_table":phase_table_error,"finite_momentum_coherence":phase_packet_error,
                      "smooth_pulses_and_extra_dwell":smooth_phase_error,"missed_receiver_probability":missed,
                      "cutoff_state_norm":rail_error,"finite_shuttle_state_norm":shuttle_error,
                      "detector_and_prep":external_error,"total_probability_halfwidth":prob_error},
            "shuttle_carrier_energy":clock_start_energy,
            "shuttle_energy_spread_mean_excess_upper":z1*z1/(2*inertia),"potential_lower_bound":-fmax*rail,
            "duration":total_time,"reference_centres_cos_sin":centre,"direct_ideal_receipts":ideal,
            "all_start_intervals":[[max(0,x-prob_error),min(1,x+prob_error)] for x in centre],
            "conserving_translation_counterexample_port_ideal_line":
                [(1+zcounter.real)/2,(1-zcounter.imag)/2]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    obj = calculate()
    if check:
        compare(obj,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("2901 mechanical calibration, local receipt and finite autonomous control passed")
