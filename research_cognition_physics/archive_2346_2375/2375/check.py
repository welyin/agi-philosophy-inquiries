"""Project the paid relational read on one clock-tagged energy shell."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = 2/27
IDENTITY = np.eye(3)
ALIGNED = np.diag([1., 0., 0.])
M0 = np.sqrt(P)*IDENTITY/3
M2 = np.sqrt(P)*(ALIGNED-IDENTITY/3)
BUSINESS = np.array([1., 1., 0.])/np.sqrt(2)


def partial_transpose(rho):
    return rho.reshape(3,2,3,2).transpose(0,3,2,1).reshape(6,6)


def analyse(chi, delta, ground):
    h0 = np.ones(2)/np.sqrt(2)
    h2 = np.exp(1j*delta)*np.array([1., np.exp(1j*chi)])/np.sqrt(2)
    t = np.vdot(h0,h2)
    # The accepted operator is an isometry branch on an arbitrary qutrit input,
    # with the two-address clock still available. Tracing it is a separate step.
    k0, k2 = np.kron(M0,h0[:,None]), np.kron(M2,h2[:,None])
    state0, state2 = k0 @ BUSINESS, k2 @ BUSINESS
    vector = state0+state2
    unnormalised = np.outer(vector,vector.conj())
    prob = np.trace(unnormalised).real
    assert np.isclose(prob, (7+2*t.real)/243)
    rho = unnormalised/prob
    negativity = -np.minimum(np.linalg.eigvalsh(partial_transpose(rho)),0).sum()
    expected = 3*np.sqrt(max(0., 1-abs(t)**2))/(7+2*t.real)
    assert abs(negativity-expected)<2e-8
    assert np.isclose((ground*prob*negativity)**2,(ground/81)**2*(1-abs(t)**2))
    # Classical source measurement followed by the two calibrated clock rotations.
    measured = np.outer(state0,state0.conj())+np.outer(state2,state2.conj())
    classical_negativity = -np.minimum(np.linalg.eigvalsh(partial_transpose(measured)),0).sum()
    assert abs(classical_negativity)<1e-13
    if abs(t)<1e-12:
        # Equality of the reduced accepted Choi matrices means every old partner
        # is covered, not only this particular source-state preparation.
        def reduced_choi(ops):
            operators = [k.reshape(3,2,3)[:,j,:].ravel() for k in ops for j in range(2)]
            return sum(np.outer(a,a.conj()) for a in operators)
        assert np.allclose(reduced_choi([k0+k2]), reduced_choi([k0,k2]))
    return prob*ground, negativity, t


def clean(value):
    return float(f"{float(value):.11g}") if abs(value)>1e-14 else 0.


def geometry(inputs):
    g = inputs["weak_field_example"]
    x = np.array(g["source_locations_m"])
    y = np.array(g["clock_locations_m"])
    inverse_r = 1/abs(x[:,None]-y[None,:])
    signs = np.array([1., -1.])
    contrast = signs @ inverse_r @ signs
    rate = (2*np.pi*g["G_SI_approx"]*g["h_J_s"]*g["source_gap_hz"]*g["clock_gap_hz"]
            *contrast/g["c_m_s"]**4)
    assert np.isclose(contrast,4/3)
    return {"inverse_distance_contrast_per_m": clean(contrast),
            "absolute_phase_rad_per_s":float(f"{abs(rate):.10g}"),
            "seconds_for_pi_at_fixed_inputs":float(f"{np.pi/abs(rate):.10g}")}


def compute():
    inputs = json.loads((HERE/"inputs.json").read_bytes())
    calibration = json.loads((HERE/inputs["calibrated_paid_heat"]).read_bytes())
    g = inputs["paid_thermal_ground_probability"]
    assert g == calibration["heat_bath_initial_ground_probability"]
    original = json.loads((HERE/inputs["calibrated_source_read"]).read_bytes())
    assert original["successful_business_weight"] == "2/27"
    assert np.isclose(np.linalg.norm(M0+M2)**2, P)
    cases = []
    for chi in inputs["illustrative_phase_radians"]:
        # A fixed nuisance phase can be unknown when the fringe is measured.
        phases = [0., np.pi/2, np.pi, 3*np.pi/2]
        heat = np.array([analyse(chi, phase+.37, g)[0] for phase in phases])
        visibility = 243/(4*g)*np.hypot(heat[0]-heat[2], heat[3]-heat[1])
        assert np.isclose(visibility, abs(np.cos(chi/2)))
        success_heat, ent, t = analyse(chi, 0., g)
        cases.append({"chi_rad": clean(chi), "four_phase_visibility":clean(visibility),
                      "heat_and_true_herald_at_zero_offset":clean(success_heat),
                      "source_clock_negativity_given_heat":clean(ent),
                      "orthogonal_clock_countermodel_tested":bool(abs(t)<1e-12)})
    return {"example_conditions_are_model_inputs":True, "cases":cases,
            "weak_field_scale_only":geometry(inputs)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output = (json.dumps(compute(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if output != path.read_bytes():
            raise ValueError("Stored joint results changed")
    else:
        with path.open("xb") as out:
            out.write(output)
    print("2375",hashlib.sha256(output).hexdigest()[:12])
