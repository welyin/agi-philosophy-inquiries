"""Inclusive emission and retained spin information of one local four-port source."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EYE = np.eye(2, dtype=complex)
PAULI = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])


def amplitude(qhat, form, weight, matrices=PAULI):
    return (np.sqrt(weight)*EYE
            + 1j*np.sqrt(1-weight)*np.einsum("i,ijk->jk", qhat*form, matrices))


def mode_weight(wave, cfg):
    a = cfg["lattice_spacing"]
    qvec = 2*np.sin(wave*a/2)/a
    q = np.linalg.norm(qvec)
    gap = cfg["internal_frequency"]
    i0, ib = cfg["inertia"], cfg["internal_inertia"]
    # Mass-normalized physical TT block; diagonalize without using the 3130 formula.
    arm = cfg["arm"]*q*np.sqrt(ib/i0)
    matrix = np.array([[cfg["stiffness"]*q**4/i0 + gap**2*arm**2, -gap**2*arm],
                       [-gap**2*arm, gap**2]])
    _, modes = np.linalg.eigh(matrix)
    return qvec/q, float(modes[0,0]**2), np.cos(wave*a/2)


def study():
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    cfg = json.loads((HERE/inputs["medium"]).read_text(encoding="utf8"))
    past = json.loads((HERE/inputs["axis_measure"]).read_text(encoding="utf8"))
    channel = []
    slopes = []
    for point in past["axis_modes"]:
        n, z, form = mode_weight(np.array([0, 0, point["k"]]), cfg)
        m = amplitude(n, form, z)
        prob = z+(1-z)*np.linalg.norm(n*form)**2
        assert np.allclose(m.conj().T @ m, prob*EYE, atol=1e-13)
        up = np.array([1, 1])/np.sqrt(2)
        yspin = (up @ m.conj().T @ PAULI[1] @ m @ up).real/prob
        backwards = amplitude(-n, form, z)
        assert np.allclose(backwards, m.conj().T)
        slopes.append(point["emission_per_solid_angle"]*prob/z)
        # Keep the recoil direction unobserved but pair the two equally likely rays.
        phi = np.eye(2).reshape(4)/np.sqrt(2)
        rho = np.zeros((4,4), dtype=complex)
        for branch in (m, backwards):
            out = np.kron(branch,EYE) @ phi
            rho += np.outer(out, out.conj())/(2*prob)
        assert abs(phi @ rho @ phi - z/prob) < 1e-12
        nx,zx,fx = mode_weight(np.array([point["k"], 0, 0]), cfg)
        along_x = amplitude(nx, fx, zx)
        overlap = np.vdot(np.kron(along_x,EYE) @ phi, np.kron(m,EYE) @ phi)/prob
        assert abs(overlap - z/prob) < 1e-12
        channel.append({"k":point["k"],"port_factor":prob,
                        "partner_state_fidelity_x_versus_z":abs(overlap)**2,
                        "rotation_angle_deg":math.degrees(2*math.acos(math.sqrt(z/prob))),
                        "spin_y_for_plus_z_outgoing":yspin,
                        "uncorrected_partner_entanglement_fidelity":z/prob})
    worst = 0.
    for direction in ([8,0,0],[0,8,0],[5,5,0],[3,4,9],[-7,8,11]):
        n,z,form = mode_weight(np.array(direction,dtype=float),cfg)
        m = amplitude(n,form,z)
        worst = max(worst,np.linalg.norm(m.conj().T@m-(z+(1-z)*sum((n*form)**2))*EYE))
    assert worst < 1e-13
    # Both choices individually pass all three axial tests. Only an oblique ray sees the duplication.
    bad = PAULI.copy()
    bad[1] = bad[0]
    n = np.array([1., 1., 0.])/np.sqrt(2)
    balanced = .5
    m = amplitude(n,np.ones(3),balanced,bad)
    enhanced = np.trace(m.conj().T @ m).real/2
    lower = amplitude(n*np.array([1,-1,1]),np.ones(3),balanced,bad)
    suppressed = np.trace(lower.conj().T @ lower).real/2
    assert np.allclose([enhanced,suppressed],[1.5,.5])
    return {"axis":channel, "second_to_first_rate":slopes[1]/slopes[0],
            "old_bare_port_rate_ratio":past["emission_ratio"],
            "oblique_duplicate_operator_design":[enhanced,suppressed]}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return float(format(x,".8g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = tidy(study())
    if args.check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8")) == data
        print("3133 main OK")
    else:
        print(json.dumps(data,indent=2))
