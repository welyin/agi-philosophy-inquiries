"""Two-time quantum heat instrument and source-work correlations, independent of main code."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
P = 1 / 3
THERMAL = np.diag([1 - P, P])


def gap(radius, layout):
    shell = json.loads((HERE.parent / "2918" / "inputs.json").read_bytes())
    clock = json.loads((HERE.parent / "2917" / "inputs.json").read_bytes())
    h = shell["radial_fractional_half_thickness"]
    gm = shell["G"] * shell["shell_mass"]
    lapse = 1 - gm * np.arctanh(h) / (h * radius)
    e = layout * gm * np.array([1, 1, -2]) / (5 * radius**3 * (1 - h**2)**2)
    shifts = [np.sum(e / (np.sqrt(w*w + e) + w)) / 2 for w in clock["omega"]]
    return lapse * (clock["flat_carrier"] + shifts[1] - shifts[0])


def heat_law(c, eta, coherence):
    joint = np.diag([1 - 2*P+c, P-c, P-c, c]).astype(complex)
    joint[1, 2] = (P-c) * coherence
    joint[2, 1] = joint[1, 2].conjugate()
    assert min(np.linalg.eigvalsh(joint)) > -1e-14
    # Isometry transfers the first thermal label to the shell clock, carrying old
    # correlations along. Attach a separate Bell data slot (data + old partner).
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    ticket = np.zeros((2, 3))
    u = np.eye(4, dtype=complex)
    u[1:3, 1:3] = [[np.sqrt(1-eta), -1j*np.sqrt(eta)],
                    [-1j*np.sqrt(eta), np.sqrt(1-eta)]]
    transport = np.kron(np.eye(2), u)
    for kin in (0, 1):
        fresh = np.zeros((2, 2))
        fresh[kin, kin] = THERMAL[kin, kin]
        rho = transport @ np.kron(joint, fresh) @ transport.conj().T
        for kout in (0, 1):
            for tag in (0, 1):
                inds = [4*tag + 2*b + kout for b in (0, 1)]
                prob = np.trace(rho[np.ix_(inds, inds)]).real
                ticket[tag, 1+kout-kin] += prob
    joint_reference = np.kron(ticket.ravel(), np.outer(bell, bell).reshape(-1))
    np.testing.assert_allclose(joint_reference.reshape(6, 4, 4).sum(axis=0),
                               np.outer(bell, bell), atol=3e-15)
    return ticket


def observables(law, span):
    # Subtract the shared load before taking expectations. Units are those of the
    # common stationary accounting time. The subtraction uses a separate zero run.
    state_work = np.array([0., span])
    sign = np.array([-1., 0., 1.])
    mass = law.sum(axis=0)
    signed_average = np.dot(state_work, law @ sign)
    covariance = signed_average - (state_work @ law.sum(axis=1)) * (mass @ sign)
    conditional = (state_work @ law[:, 2] / mass[2] -
                   state_work @ law[:, 0] / mass[0])
    return float(covariance), float(conditional)


def run():
    start, final, middle = .125, .15, .1375
    def work(r):
        return (gap(start, 1) - gap(r, 1)) - (gap(start, 0) - gap(r, 0))
    span = work(final)
    middle_span = work(middle)
    values = []
    for c in (0., P*P, 1/6, P):
        law = heat_law(c, .8, .7+.5j)
        np.testing.assert_allclose(law, heat_law(c, .8, 0), atol=1e-15)
        cov, short = observables(law, middle_span)
        long = observables(law, span)[1]
        np.testing.assert_allclose([cov, short], [.8*middle_span*(c-P*P),
            middle_span*(c-P*P)/(P*(1-P))], rtol=1e-12, atol=1e-20)
        assert abs(short - middle_span * long / span) < 2e-18
        values.append({"joint_excitation":c, "midpoint_covariance":cov,
                       "midpoint_conditional_difference":short,
                       "end_conditional_difference":long,
                       "label_and_heat_sign_probabilities":law.tolist()})
    np.testing.assert_allclose([sum(np.array(row["label_and_heat_sign_probabilities"])[:, 0])
                                 for row in values], .8 * P * (1-P), atol=2e-15)
    return {"radii":[start,middle,final], "eta":.8,"calibrated_full_stroke":span,
            "independent_mid_stroke":middle_span, "cases":values}


def match(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            match(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            match(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-19)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if opts.check:
        match(data, json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
