"""Solve the individual paid edge contacts, the full work rectangle and the ramp dynamics."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def contact_check(cfg):
    seed_dir = HERE.parents[2]/"猜想"/"知行闭环的分化与物质生成猜想"/"闭环分化验证"
    sys.path.insert(0, str(seed_dir))
    try:
        gate = importlib.import_module("quantum_recursive_ports").ENCODE
    finally:
        sys.path.pop(0)
    frame = np.array([[1, 1], [1j, -1j]])/np.sqrt(2)
    born = np.kron(frame, frame).conj().T @ gate @ frame @ (np.ones(2)/np.sqrt(2))
    assert np.allclose(born, [0, 1/np.sqrt(2), 1/np.sqrt(2), 0])
    spec = cfg["two_path_contact"]
    report = {}
    for label, goal in (("edge", cfg["edge_stiffness"]), ("joint", cfg["joint_stiffness"])):
        j0, j1 = spec[label+"_amplitudes"]
        k = j0*j1/(j0+j1)
        assert np.isclose(k, goal)
        theta = spec["maximum_angle_rad"]
        for phase in (0, theta, -theta):
            z = j0+j1*np.exp(1j*phase)
            h = np.array([[0, -z], [-z.conjugate(), 0]])
            eigen = np.linalg.eigvalsh(h)
            assert np.allclose(eigen, [-abs(z), abs(z)])
            if phase == 0:
                assert np.allclose(h@born[[1,2]], -(j0+j1)*born[[1,2]])
        torque = j0*j1*np.sin(theta)/abs(j0+j1*np.exp(1j*theta))
        fractional = abs(1-torque/(k*theta))
        assert j0 == j1 and fractional <= theta**2/24
        step = 1e-3
        energies = abs(j0+j1*np.exp(1j*np.array([0., step])))
        beta = spec["test_inverse_temperature"]
        free_energies = -np.logaddexp(beta*energies, -beta*energies)/beta
        assert np.isclose(2*np.diff(free_energies)[0]/step**2,
                          k*np.tanh(beta*(j0+j1)), rtol=1e-6)
        # With a single path the entire spectrum is phase independent.
        assert np.isclose(abs(j1*np.exp(1j*theta)), j1)
        report[label] = {"zero_temperature_stiffness": k,
                         "two_level_Gibbs_stiffness": k*np.tanh(spec["test_inverse_temperature"]*(j0+j1)),
                         "maximum_angle_torque_relative_error": fractional}
    return report


def paired_work(stiffness, forces):
    # Project away the common translation; every applied edge load sums to zero.
    inverse = np.linalg.pinv(stiffness, hermitian=True)
    response = forces.T @ inverse @ forces
    energies = {}
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        loading = forces @ [i, j]
        position = inverse @ loading
        assert np.linalg.norm(stiffness @ position - loading) < 1e-11
        energies[i, j] = position @ stiffness @ position / 2 - loading @ position
    rectangle = energies[1, 1]-energies[0, 1]-energies[1, 0]+energies[0, 0]
    assert np.isclose(-rectangle, response[0, 1])
    return response


def ramp_compliance(eigenvalue, mass, duration):
    # Work done turning on a linear force; includes residual displacement and kinetic energy.
    phase = np.sqrt(eigenvalue / mass) * duration
    end = (1 - np.sin(phase)/phase)/eigenvalue
    velocity = (1 - np.cos(phase))/(duration*eigenvalue)
    work = (eigenvalue*end**2 + mass*velocity**2)/2-end
    analytic = (1-np.sinc(phase/(2*np.pi))**2)/eigenvalue
    assert np.isclose(-2*work, analytic)
    return analytic


def calculate(cfg):
    n = cfg["stations"]
    k, joint, mass = [cfg[key] for key in ("edge_stiffness", "joint_stiffness", "uniform_mass")]
    incidence = np.eye(n) - np.roll(np.eye(n), -1, axis=1)
    ring = incidence.T @ incidence
    rotation = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    def stiffness(couplers):
        j = np.diag(couplers)
        return np.block([[k*ring+j, -j], [-j, k*ring+j]])

    def measure(mode, couplers):
        bond = np.sqrt(2/n)*np.cos(2*np.pi*mode*np.arange(n)/n)
        load = incidence.T @ bond
        lam = 4*np.sin(np.pi*mode/n)**2
        assert abs(np.sum(load)) < 1e-13 and np.isclose(load@load, lam)
        forces = np.kron(np.eye(2), load[:,None])
        table = paired_work(stiffness(couplers), forces)
        collective = rotation.T @ table @ rotation
        assert abs(collective[1,0]) < 1e-11
        return lam, table, np.diag(collective)

    cfg_old = json.loads((HERE/cfg["sample_inventory"]).read_bytes())
    supply = cfg_old["heat_inventory"]["initial_tag_only"]["one_pair_per_trial"]
    assert set(supply) == {"00", "01", "10", "11"}
    result = {"original_minimum_ready_fraction": min(supply.values()), "local_contacts": contact_check(cfg)}
    values = []
    for mode in (cfg["training_mode"], cfg["heldout_mode"]):
        lam, table, strengths = measure(mode, np.full(n, joint))
        assert np.allclose(strengths, [1/k, lam/(k*lam+2*joint)])
        values.append((lam, strengths[1]/strengths[0]))
        result[f"mode_{mode}"] = {"lambda": lam, "material_response": table.tolist(),
                                  "relative_second_response": values[-1][1]}
    (l0, ratio0), (l1, ratio1) = values
    predicted = 1/(1+(l0/l1)*(1/ratio0-1))
    assert np.isclose(ratio1, predicted)
    result["heldout_ratio_from_one_training_mode"] = predicted
    result["heldout_interval_given_training_error_0.01"] = [
        r/(r+(l0/l1)*(1-r)) for r in [ratio0-.01, ratio0+.01]]
    dynamic = {}
    for duration in (cfg["fast_ramp_time"], cfg["slow_ramp_time"]):
        modes = [l1*ramp_compliance(h, mass, duration) for h in (k*l1, k*l1+2*joint)]
        dynamic[str(duration)] = {"common_work": modes[0], "difference_work": modes[1],
                                  "relative_second_response": modes[1]/modes[0]}
    result["finite_time_work"] = dynamic
    # Ground-state variances in the harmonic comparison, with hbar = 1.
    all_lam = 4*np.sin(np.pi*np.arange(n)/n)**2
    common_omega = np.sqrt(k*all_lam[1:]/mass)
    relative_omega = np.sqrt((k*all_lam+2*joint)/mass)
    rail_variance = (np.sum(all_lam[1:]/common_omega)
                     +np.sum(all_lam/relative_omega))/(4*mass*n)
    rung_variance = np.mean(1/relative_omega)/mass
    result["harmonic_ground_state_bond_angle_rms_hbar_one"] = {
        "edge": np.sqrt(rail_variance), "joint": np.sqrt(rung_variance)}
    stride = cfg["sparse_spacing"]
    couplers = np.zeros(n)
    couplers[::stride] = joint
    lam, table, strengths = measure(cfg["heldout_mode"], couplers)
    floor = min(joint/stride, k/(2*stride**2))
    min_eig = np.linalg.eigvalsh(k*ring+np.diag(2*couplers))[0]
    assert min_eig >= floor and strengths[1]/strengths[0] < k*lam/floor
    result["distributed_joints"] = {"lower_bound_difference_stiffness": floor,
        "exact_minimum": min_eig, "relative_response": strengths[1]/strengths[0],
        "upper_bound": k*lam/floor}
    weak = []
    for size in (16, 32, 64, 128):
        lam = 4*np.sin(np.pi/size)**2
        shrinking_joint = k*lam/2
        weak.append(k*lam/(k*lam+2*shrinking_joint))
    assert np.allclose(weak, .5)
    result["connected_but_weakening_joint_ratios"] = weak
    return result


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.10g}")
    return value


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    opts = args.parse_args()
    result = clean(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    wire = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if opts.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("1945 paid local elastic response", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire, end="")
