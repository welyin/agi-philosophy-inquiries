"""Check the labelled-thermal correction against the material gate from round 1935."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
ALPHA = math.pi / 3
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
PLUS = np.ones(2) / math.sqrt(2)


def blocks(api, theta, scalar):
    gate = api["gate"](api["Z"], 2, theta)
    indices = [api["LABELS"].index((spin, rf, 1-rf, 0))
               for spin in (0, 1) for rf in (0, 1)]
    reverse_control = np.kron(X, I)
    gate = reverse_control @ gate[np.ix_(indices, indices)] @ reverse_control
    gate = np.kron(np.diag([1, np.exp(-1j*scalar)]), I) @ gate
    conditional = []
    for sign in (-1, 1):
        basis = np.array([1, sign])[:, None] / math.sqrt(2)
        encoding = np.kron(I, basis)
        d = encoding.conj().T @ gate @ encoding
        np.testing.assert_allclose(gate @ encoding, encoding @ d, atol=1e-12)
        conditional.append(d)
    return conditional


def antisymmetric_probability(a, b):
    return (1 - abs(np.vdot(a, b))**2) / 2


def calculate():
    old = HERE.parent / "../archive_1930_1965/1935"
    params = json.loads((old/"inputs.json").read_bytes())
    p1 = params["probability_excited_B"]
    assert p1 == .25 and params["angles_rad"]["A"] == "pi/3"
    p0 = 1-p1
    api = runpy.run_path(str(old/"check.py"))
    cases = []
    for shift, scalar in [(0., 0.), (.08, 0.), (0., .10), (.08, -.12)]:
        d0, d1 = blocks(api, ALPHA+shift, scalar)
        five = np.linalg.matrix_power(d1, 5)
        # For +gX and a positive time (2π−α)ħ/(2g), the RELATIVE
        # phase of the higher static level is exp(+iα).
        sandwiched = np.exp(1j*ALPHA) * X @ d1 @ X
        if not shift and not scalar:
            np.testing.assert_allclose(d0, sandwiched, atol=1e-12)
            np.testing.assert_allclose(d0, five, atol=1e-12)
        p_x = antisymmetric_probability(d0 @ PLUS, sandwiched @ PLUS)
        p_five = antisymmetric_probability(d0 @ PLUS, five @ PLUS)
        np.testing.assert_allclose([p_x, p_five],
                                   [.5*math.sin(scalar)**2,
                                    .5*math.sin(3*shift+2*scalar)**2], atol=1e-13)
        cases.append(dict(angle_error_rad=shift, scalar_rad=scalar,
                          odd_one_sandwich=p_x, odd_one_or_five=p_five))

    # Branch flag purification: B=0/1 and spectator with compensating
    # energy. The joint inverse preparation is tested, not a local population.
    test = np.array([math.sqrt(p0), -1j*math.sqrt(p1)])
    results = {}
    for label, overlap, phase in [("unrecorded_padded", 1., 0.),
                                  ("permanently_visible_duration", 0., 0.),
                                  ("single_pulse_no_dwell", 1., -ALPHA),
                                  ("incomplete_erasure", .8, 0.)]:
        rho = np.outer(test, test.conj())
        rho[1, 0] *= overlap*np.exp(1j*phase)
        rho[0, 1] = rho[1, 0].conj()
        f = float((test.conj() @ rho @ test).real)
        assert abs(f-(p0*p0+p1*p1+2*p0*p1*overlap*math.cos(phase))) < 1e-13
        results[label] = f
    assert abs(results["permanently_visible_duration"]-5/8) < 1e-13
    assert abs(results["single_pulse_no_dwell"]-13/16) < 1e-13
    return dict(absolute_label_bad_probability=p1, always_five_clock_slots=5,
                mean_active_pulses_labelled=p0+5*p1,
                phase_compensation_time_in_hbar_per_g=(2*math.pi-ALPHA)/2,
                heat_for_independent_degenerate_page_erasure_in_kBT=
                -p0*math.log(p0)-p1*math.log(p1),
                tested_pair_probabilities=cases, original_partner_fidelity=results)


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 10) or 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = rounded(calculate())
    contents = (json.dumps(result, indent=2) + "\n").encode()
    path = HERE/"independent_results.json"
    if check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Round 1986 independent check changed")
    else:
        path.write_bytes(contents)
    print("1986 independent", hashlib.sha256(contents).hexdigest()[:12])
