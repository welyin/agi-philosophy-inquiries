"""Two independent ports on the three-dimer device. Oscillator cutoff errors are bounded in proof.md."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def native(config):
    path = (HERE / config["material"]).parent / read(config["material"])["original_operator"]
    spec = importlib.util.spec_from_file_location("material967", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, mat, _, basis, h, q, _, _, _ = mod.load()
    return h, q, basis.T @ mat["hop"] @ basis


def at(op, site, dimensions):
    product = np.ones((1, 1))
    for j, d in enumerate(dimensions):
        product = np.kron(product, op if j == site else np.eye(d))
    return product


def evolve(h, t):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * t * e)) @ v.T


def mean(state, op):
    return float(np.vdot(state, op @ state).real)


def solve(cfg):
    drive, fixture, spacing = (read(cfg[k]) for k in ("drive", "fixture", "spacing"))
    h, q, hop = native(cfg)
    x = spacing["zero_spacing"]
    r = drive["radius"]
    arm = read(cfg["old_interactions"])[str(r)]["arm_interaction"]
    derivative = math.sqrt(r*r - (x/2)**2)
    slope = derivative * spacing["slope_at_zero"]
    omega = float(np.linalg.eigvalsh(h)[-2] - np.linalg.eigvalsh(h)[0])
    k = omega/cfg["light_speed"]
    z = k * fixture["endpoint_insulating_ball_radius"]
    form = 3 * (math.sin(z) - z * math.cos(z)) / z**3
    g = fixture["dipole_endpoint_separation_d"] * math.sqrt(
        2*math.pi * fixture["coulomb_energy_length_C"] * omega / cfg["mode_volume"])
    n = cfg["fock_levels"]
    a = np.diag(np.sqrt(np.arange(1,n)), 1)
    number = np.diag(np.arange(n))
    click = np.diag(np.r_[0, np.ones(n-1)])
    gate = cfg["gate_duration"]
    data = {}
    for phi in cfg["phases"]:
        arg = k*np.array([-x/2, x/2, 0]) + phi
        weights = form*np.cos(arg)
        dweights = form*k*derivative/2 * np.array([np.sin(arg[0]), -np.sin(arg[1]), 0])
        totals = {}
        for active in itertools.product((False, True), repeat=3):
            dims = [3 if b else 1 for b in active]
            zeros = np.zeros((1, 1))
            charges = np.array([at(q if active[j] else zeros, j, dims) for j in range(3)])
            center_hop = at(hop if active[2] else zeros, 2, dims)
            H = sum(at(h if b else zeros, j, dims) for j,b in enumerate(active))
            H += arm*(charges[0]+charges[1]) @ charges[2]
            torque = -slope * charges[0] @ charges[1]
            eye = np.eye(len(H))
            osc_eye = np.eye(n)
            N = np.kron(eye, number)
            hit = np.kron(eye, click)
            matter_h = np.kron(H, osc_eye)
            meter = np.kron(torque, osc_eye)
            D = np.tensordot(weights, charges, axes=1)
            dD = np.tensordot(dweights, charges, axes=1)
            coupling = g*np.kron(D, a+a.T) + g**2/omega*np.kron(D@D, osc_eye)
            loaded = meter - g*np.kron(dD, a+a.T) - 2*g**2/omega*np.kron(D@dD, osc_eye)
            energies, vectors = np.linalg.eigh(matter_h + omega*N + coupling)
            diff = energies[:,None] - energies[None,:]
            averaged = (vectors.T@loaded@vectors).T * np.exp(-0.5j*gate*diff)*np.sinc(gate*diff/(2*math.pi))
            phases = np.exp(-1j*gate*energies)
            e, v = np.linalg.eigh(H)
            delay = evolve(H, cfg["delay"])
            pulse = evolve(H-drive["extra_tunnel"]*center_hop, drive["pulse_duration"])
            for temp in drive["temperatures"]:
                base = v*np.sqrt(3**active.count(False)*np.exp(-e/temp))
                for kind, start in (("pulse",delay@pulse@base),("sham",base)):
                    initial = np.zeros((len(H)*n,len(H)),complex)
                    initial[::n] = start
                    spec = vectors.T @ initial
                    final = vectors @ (phases[:,None]*spec)
                    fields = dict(weight=float(np.vdot(base,base).real),
                        pulse_work=mean(start,H)-mean(base,H),
                        gate_on=mean(initial,coupling), gate_off=-mean(final,coupling),
                        matter_gain=mean(final,matter_h)-mean(initial,matter_h),
                        photons=mean(final,N), click=mean(final,hit), force=mean(final,meter),
                        occupied_force=mean(final,meter@hit), photon_force=mean(final,meter@N),
                        mean_loaded_torque=float(np.sum((spec@spec.conj().T)*averaged).real),
                        field_x=mean(final,np.kron(eye,a+a.T)),
                        field_y=mean(final,np.kron(eye,1j*(a.T-a))))
                    group = totals.setdefault((str(temp),kind),{})
                    for name,value in fields.items():
                        group[name] = group.get(name,0) + value
        for group in totals.values():
            weight = group.pop("weight")
            for key in group:
                group[key] /= weight
            group["click_force_covariance"] = group["occupied_force"] - group["click"]*group["force"]
            group["photon_force_covariance"] = group["photon_force"] - group["photons"]*group["force"]
            assert abs(group["gate_on"]+group["gate_off"]-group["matter_gain"]-omega*group["photons"]) < 2e-12
            assert max(abs(group[k]) for k in ("field_x","field_y")) < 3e-12
        phase_data = {}
        for temp in drive["temperatures"]:
            pulse, sham = [totals[str(temp),kind] for kind in ("pulse","sham")]
            old = read(cfg["previous_signal"])["temperatures"][str(temp)]
            assert abs(pulse["pulse_work"]-old["finite_tunnel_work"]["work_input"]) < 2e-12
            phase_data[str(temp)] = dict(pulse=pulse, sham=sham,
                difference={key:pulse[key]-sham[key] for key in sham},
                ungated_torque_difference=old["finite_tunnel"]["window"]["8:12"])
        data[str(phi)] = phase_data
    s = gate*g*3*abs(form)
    error = math.exp(s*s/2)*s**n/math.sqrt(math.factorial(n))
    return dict(omega=omega, g=g, sphere_form=form, torque_scale=slope,
                fock_vector_error=error, bounded_joint_error=2*slope*error, phases=data)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,atol=3e-12,rtol=5e-8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--check",action="store_true")
    values = solve(read("inputs.json"))
    if p.parse_args().write:
        with (HERE/"results.json").open("x",encoding="utf8") as f:
            json.dump(values,f,indent=2)
            f.write("\n")
    else:
        compare(values,read("results.json"))
        print("2978 thermal source, field, loaded mechanical port and switching work verified.")
