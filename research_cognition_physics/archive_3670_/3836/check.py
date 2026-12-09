"""Finite-baseline weak-field gravimeter for a rotor selected by two retained receipts."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def acceleration(config, z_observer, layers):
    n = config["angle_bins_per_turn"]
    theta = 2*np.pi*np.arange(n)/n
    phi = theta[:, None] + np.arange(4)*np.pi/2
    a = config["slot_radius_m"]
    x, y = a*np.cos(phi), a*np.sin(phi)
    net = np.zeros((n, 3))
    for h, contrast in zip(config["heights_m"], layers):
        mass = config["mass_per_slot_mean_kg"] * (1+contrast*np.array([1,-1,1,-1]))
        for weight, probe in zip([1,-1], config["probe_x_m"]):
            d = np.stack([x-probe, y, np.full_like(x, h-z_observer)], axis=-1)
            net += weight*np.sum(d*mass[None, :, None]/np.linalg.norm(d, axis=2)[:, :, None]**3, axis=1)
    return net*config["G_m3_kg_s2"]


def spectrum(samples):
    n = len(samples)
    return 2*np.cos(4*np.pi*np.arange(n)/n) @ samples/n


def calculate(c):
    m, a = c["mass_per_slot_mean_kg"], c["slot_radius_m"]
    z_a, z_b = c["equatorial_z_m"], c["heldout_z_m"]
    fixed, indexed = c["common_quartet_mean_contrast"], c["index_quartet_mean_contrast"]
    assert np.isclose(fixed[0]+indexed[0], 1) and fixed[0]>abs(fixed[1]) and indexed[0]>abs(indexed[1])
    high, low = fixed[1]+indexed[1], fixed[1]-indexed[1]
    contrast = np.array([high,low])
    def ports(q):
        eq = spectrum(acceleration(c, z_a, q))
        return np.array([eq[0],eq[2],spectrum(acceleration(c, z_b, q))[0]])
    assert np.max(np.abs(ports([0,0])))<1e-23
    matrix = np.column_stack([ports([1,0]),ports([0,1])])
    a_x, a_z, b_x = matrix
    even, odd = ports(contrast), ports(contrast[::-1])
    assert np.max(np.abs(even-matrix@contrast))<1e-23
    assert np.max(np.abs(acceleration(c, z_a,contrast)[:,0]-acceleration(c,z_a,contrast[::-1])[:,0]))<1e-23
    assert abs(a_x[0]-a_x[1])+abs(a_z[0]+a_z[1])<1e-23
    transfer = np.linalg.solve(matrix[:2].T,b_x)
    for q in [[-.29,.4],[.01,-.95],[1,1],[-1,1],contrast,contrast[::-1]]:
        v=ports(q)
        assert abs(transfer@v[:2]-v[2])<1e-23
    omega = 2*np.pi*c["frequency_Hz"]
    inertia = 8*m*a*a
    readings = json.loads((ROOT/c["previous"]).read_text(encoding="utf8"))["all_starts"]["tables_in_00_01_10_11_order"]
    def measured_mean(row, col):
        return (row[0]+row[3])*even[col]+(row[1]+row[2])*odd[col]
    assert all(abs(sum(p)-1)<1e-8 for p in readings.values())
    eps = c["absolute_error_each_acceleration_harmonic_m_s2"]
    def rnd(v):
        return float(f"{v:.10g}")
    def series(row):
        return [rnd(x) for x in row]
    s = high+low
    # Physical loading constraint |q_j|<=1, and a perfect equatorial x calibration of s.
    plus_range = [max(-1,s-1),min(1,s+1)]
    b_bounds = sorted(b_x[0]*q1+b_x[1]*(s-q1) for q1 in plus_range)
    return {"ports_order":["A_x","A_z","B_x"],
            "columns_per_unit_upper_and_lower_contrast_m_s2":[series(row) for row in matrix],
            "even_ports_m_s2":series(even), "odd_ports_m_s2":series(odd),
            "B_x_if_only_sum_known_and_abs_contrasts_at_most_one_m_s2":series(b_bounds),
            "B_from_A_x_and_A_z_dimensionless":series(transfer),
            "B_prediction_error_given_A_ports_m_s2":rnd(eps*sum(abs(transfer))),
            "B_comparison_error_including_heldout_port_m_s2":rnd(eps*(1+sum(abs(transfer)))),
            "full_launch_B_means_m_s2":{k:rnd(measured_mean(row,2)) for k,row in readings.items()},
            "B_joint_0_minus_pi_m_s2":rnd(measured_mean(readings["joint_at_0"],2)-measured_mean(readings["joint_at_pi"],2)),
            "B_even_minus_odd_m_s2":rnd(even[2]-odd[2]),
            "equal_source_and_flywheel_I_kg_m2":rnd(inertia),
            "opposite_angular_momentum_magnitudes_kg_m2_s":rnd(inertia*omega),
            "spinup_total_kinetic_energy_J":rnd(inertia*omega**2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf8")))
    out=ROOT/"results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf8"))
    else:
        with out.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("3836 finite-baseline response and closed-source tests passed")


if __name__=="__main__":
    main()
