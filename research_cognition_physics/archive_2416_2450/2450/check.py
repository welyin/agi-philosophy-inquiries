"""Compare stress-blind preparations and a bounded, calibrated two-port readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def entropy(rho):
    eig = np.linalg.eigvalsh(rho)
    return -sum(float(x)*math.log(x) for x in eig if x > 0)


def divergence_to_product(rho, reference):
    values, vectors = np.linalg.eigh(reference)
    log_reference = (vectors*np.log(values)) @ vectors.T
    return -entropy(rho)-float(np.trace(rho @ log_reference))


def test_finite(cfg):
    prob, theta = cfg["population_low"], math.pi*cfg["rotation_radians_over_pi"]
    ref = np.diag([prob, 1-prob])
    co, si = math.cos(theta/2), math.sin(theta/2)
    rot = np.array([[co,-si],[si,co]])
    pairs = [r@ref@r.T for r in (rot, rot.T)]
    bar = (pairs[0]+pairs[1])/2
    shared = sum(np.kron(b,b) for b in pairs)/2
    separate = np.kron(bar,bar)
    reference = np.kron(ref,ref)
    assert np.allclose(np.diag(shared), np.diag(separate))
    mutual = divergence_to_product(shared,separate)
    gap = entropy(separate)-entropy(shared)
    relative_gap = divergence_to_product(shared,reference)-divergence_to_product(separate,reference)
    expect_x = np.array([[0,1],[1,0]])
    correlation = float(np.trace(shared@np.kron(expect_x,expect_x)))
    assert abs(gap-mutual)<1e-12 and abs(gap-relative_gap)<1e-12
    assert abs(correlation-((2*prob-1)*math.sin(theta))**2)<1e-12
    assert gap>=binary_information(correlation)>0
    return dict(information_gap_nats=round(gap,12),
                shared_sign_correlation=round(correlation,12),
                stress_analogue_joint_populations=[round(float(x),12) for x in np.diag(shared)])


def binary_information(correlation):
    return ((1+correlation)*math.log1p(correlation)+(1-correlation)*math.log1p(-correlation))/2


def mixed_outputs():
    rows = []
    for angle in (0, 15, 45, -45):
        theta = math.radians(angle)
        co, si = math.cos(theta), math.sin(theta)
        coupler = np.array([[co,si],[-si,co]])
        data = {}
        for name, signs in (("shared",[(1,1),(-1,-1)]),
                            ("independent",[(1,1),(-1,1),(1,-1),(-1,-1)])):
            energies = np.array([(coupler @ pair)**2 for pair in signs])
            assert np.allclose(energies.sum(axis=1),2)
            expected_first = 1+math.sin(2*theta) if name=="shared" else 1
            assert abs(energies[:,0].mean()-expected_first)<1e-12
            data[name] = [round(float(v),12) for v in energies.mean(axis=0)]
        rows.append(dict(angle_degrees=angle, output_energy_per_single_pulse=data))
    return rows


def calculate(cfg):
    data = cfg["packet"]
    length = data["cube_side"]
    center = data["nearest_x"]+length/2
    spatial_integral = (3*length/8)**3
    x = np.linspace(0,length,1001)
    trapezoid_integral = np.sum(np.sin(math.pi*x/length)**4)*length/(len(x)-1)
    measured_first_moment = np.sum((x+data["nearest_x"])*np.sin(math.pi*x/length)**4)*length/(len(x)-1)
    assert abs(trapezoid_integral**3-spatial_integral)<1e-12
    assert abs(measured_first_moment*trapezoid_integral**2-center*spatial_integral)<1e-12
    readout = cfg["readout"]
    t = readout["normalized_weyl_coupling"]
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    windows = []
    for d in readout["normalized_shift"]:
        v = math.exp(-t*t/2)*math.sin(t*d)
        direct = float(np.dot(weights,np.sin(t*(math.sqrt(2)*nodes+d)))/math.sqrt(math.pi))
        assert abs(direct-v)<1e-12
        correlation = v*v
        info = binary_information(correlation)
        needed = math.ceil(8*math.log(1/readout["max_wrong_decision_probability"])/correlation**2)
        assert 0<info<math.log(2) and math.exp(-needed*correlation**2/8)<=readout["max_wrong_decision_probability"]
        windows.append(dict(d=d,sign_correlation=round(correlation,12),
                            match_shared=round((1+correlation)/2,12),
                            match_independent=0.5,information_lower_bound_nats=round(info,12),
                            iid_trials_sufficient_for_one_percent=needed))
    return dict(round=2450, one_field_energy_per_A_squared=round(spatial_integral/2,12),
                two_field_vacuum_modular_energy_per_A_squared=round(2*math.pi*center*spatial_integral,12),
                readouts=windows, mixed_output_holdouts=mixed_outputs(),
                bounded_system_crosscheck=test_finite(cfg["finite_example"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if path.exists() or check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("2450 primary", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
