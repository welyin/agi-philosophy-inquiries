"""Use the two real spin/store blocks as the travelling ancilla and audit an intervening record."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
EYE2 = np.eye(2)
Z = np.diag([1., -1.])
X = np.array([[0., 1.], [1., 0.]])


def load_source(cfg):
    spec = importlib.util.spec_from_file_location("source2197", HERE / cfg["preparation"])
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    inputs = json.loads((HERE / cfg["spin_model"]).read_bytes())
    pa, pb, re, im = inputs["printed_preparation_rows"][cfg["row"]]
    weights = np.kron([1-pa, pa], [1-pb, pb])
    a, b = weights[1:3]
    x = original.minimum_branch_transfer(a, b, abs(complex(re, im)))
    t1, t2 = np.arcsin(np.sqrt(x/a)), -np.arcsin(np.sqrt(x/b))
    low_sign = np.kron(np.eye(4), np.diag([-1., 1., 1.]))
    prep = low_sign @ original.common_pulse((t2-t1)/2) @ low_sign @ original.common_pulse((t2+t1)/2)
    adjust = np.diag(np.repeat([1, 1, -np.exp(-1j*np.angle(re+1j*im)), -np.exp(-1j*np.angle(re+1j*im))], 3))
    prep = adjust @ prep
    ready = prep @ np.diag(np.kron(weights, [0, 1, 0])) @ prep.conj().T
    return original.common_pulse, ready, weights, re


def control(bus, bit):
    target = [EYE2, EYE2]
    target[bit] = np.diag([0., 1.])
    yes = np.kron(*target)
    return np.kron(np.eye(12), np.eye(4)-yes) + np.kron(bus, yes)


def evolve(u, rho):
    return u @ rho @ u.conj().T


def mean(effect, rho):
    return float(np.trace(effect @ rho).real)


def digits(x):
    return round(float(x), 9)


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    rotate, source, weights, alpha = load_source(cfg)
    n_a = np.repeat([0, 0, 1, 1], 3)
    n_b = np.repeat([0, 1, 0, 1], 3)
    store = np.tile(np.arange(3), 4)
    gaps = json.loads((HERE/cfg["laboratory_gaps"]).read_bytes())["approximate_larmor_Hz"]
    spectrum = gaps[0]*n_a + gaps[1]*n_b + (gaps[0]-gaps[1])*store
    active = np.diag(np.isin(np.arange(12), [4, 6, 5, 7]).astype(float))
    quiet = np.eye(12) - active
    z = np.diag(1-2*n_a)
    r = rotate(np.pi/4)
    x = r @ z @ r.T
    for u in (z, x, r):
        assert np.max(abs(u*(spectrum[:, None]-spectrum[None, :]))) < 1e-6
    cz = np.diag([1., 1., 1., -1.])
    first, second = control(z, 0), control(x, 1)
    pre = second @ first
    gate = pre @ pre
    expected = np.kron(active, cz) + np.kron(quiet, np.eye(4))
    np.testing.assert_allclose(gate, expected, atol=2e-14)
    # The same one-bit contact, with the other input clamped to one,
    # yields a coherent membership flag without resolving either doublet.
    np.testing.assert_allclose(gate.reshape(12,2,2,12,2,2)[:,:,1,:,:,1].reshape(24,24),
                               np.kron(active,Z)+np.kron(quiet,EYE2), atol=2e-14)
    lam = mean(active, source)
    good = active @ source @ active / lam
    np.testing.assert_allclose(lam, sum(weights[1:3]), atol=1e-14)
    # Two independent maximally entangled data/partner pairs in D1,D2,R1,R2 order.
    bells = np.eye(4).reshape(-1) / 2
    data = np.outer(bells, bells)
    target = evolve(np.kron(cz,np.eye(4)), data)
    sign = np.kron(np.kron(Z,X), np.kron(EYE2,X))
    assert np.isclose(mean(sign,target),1) and np.isclose(mean(sign,data),0)
    output = lam*target + (1-lam)*data
    np.testing.assert_allclose(mean(target,output),(1+3*lam)/4)
    plus = np.ones(4)/2
    graph = cz @ plus
    graph_input = np.outer(plus,plus)
    plain_out = lam*evolve(cz,graph_input)+(1-lam)*graph_input
    graph_f = float(graph @ plain_out @ graph)
    # In the accepted source, explicitly put a nondestructive n_A probe after two visits.
    identity_r = np.eye(4)
    front, back = np.kron(pre, identity_r), np.kron(second@first, identity_r)
    n_leftover = rotate(np.pi*cfg["thermal_analysis_angle_over_pi"]).T @ np.diag(n_b) @ rotate(np.pi*cfg["thermal_analysis_angle_over_pi"])
    local_z = np.kron(z,np.eye(16))
    data_z = np.kron(np.eye(12), np.kron(np.kron(EYE2,Z), identity_r))
    before = np.kron(good,data)
    midpoint = evolve(front,before)
    ideal = evolve(back,midpoint)
    np.testing.assert_allclose(ideal,np.kron(good,target),atol=2e-13)
    stayed = np.kron(n_leftover,sign)
    rows = {}
    for v in cfg["visibilities"]:
        err = (1-v)/2
        # Real pointer states of inner product v. Its Lüders channel has the
        # random-unitary representation below after tracing the physical pointer.
        observed = evolve(back,(1-err)*midpoint+err*evolve(local_z,midpoint))
        split = (1-err)*ideal+err*evolve(local_z,ideal)
        independent = (1-err)*split+err*evolve(data_z,split)
        def reductions(state):
            a = state.reshape(12,16,12,16)
            return np.trace(a,axis1=1,axis2=3), np.trace(a,axis1=0,axis2=2)
        rho_bus, rho_business = reductions(observed)
        alt_bus, alt_business = reductions(independent)
        np.testing.assert_allclose(rho_bus,alt_bus,atol=2e-13)
        np.testing.assert_allclose(rho_business,alt_business,atol=2e-13)
        carbon = weights[3]+lam*mean(n_leftover,rho_bus)
        stab = lam*mean(sign,rho_business)
        common, independent_read = (lam*mean(stayed,item) for item in (observed,independent))
        np.testing.assert_allclose([carbon,stab,common,independent_read],
            [weights[3]+lam/2+v*alpha,lam*v,lam*v/2+alpha,lam*v/2+v*v*alpha],atol=2e-13)
        rows[str(v)] = {"carbon_probability_including_spectators":digits(carbon),
                        "client_stabilizer_including_zeros":digits(stab),
                        "joint_midpoint_record":digits(common),
                        "joint_independent_phase_controls":digits(independent_read)}
    return {"ready_active_probability":digits(lam),"graph_fidelity_all_sources":digits(graph_f),
            "active_fixed_old_carrier_and_client_choi_fidelity":1,
            "active_carbon_after_no_record":digits(mean(n_leftover,good)),
            "source_weight_11":digits(weights[3]),"partial_records":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("2199 verified two-shell catalytic gate, its material acceptance and heat/partner joint holdout")
    else:
        print(json.dumps(result,indent=2))

