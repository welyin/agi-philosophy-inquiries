"""Two simultaneous lithium double wells, after the calibrated sector rotations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "independent_results.json"


def nround(value):
    return round(float(value), 10)


def verify_workbook(path):
    """Optional author workbook inspection; the joint phases are not columns."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "a2029463a7486ad6681dc2fcb06ac88ccf0d78aa50bc5998a654032509952c7a"
    with zipfile.ZipFile(path) as book:
        root = ET.fromstring(book.read("xl/workbook.xml"))
        names = [el.get("name") for el in root.findall(".//{*}sheet")]
        bounds = []
        for index in range(1, len(names) + 1):
            sheet = ET.fromstring(book.read(f"xl/worksheets/sheet{index}.xml"))
            bounds.append(sheet.find("{*}dimension").get("ref"))
    assert names == ["Fig5c", "Fig5d", "Fig5e", "Fig5e_simulation"]
    assert bounds == ["A1:G98", "A1:D73", "A1:G49", "A1:E89"]
    print("source", digest, names, bounds)


def material():
    # Use a singlet, a left doublon and a right doublon in each two-atom well.
    s, dl, dr = np.eye(3, dtype=complex)
    orbital = (dl + 1j * dr) / math.sqrt(2)
    zero = np.kron(orbital, s)
    one = np.kron(s, orbital)
    code = np.column_stack([zero, one])
    reference = np.eye(2)
    bell = (np.kron(zero, reference[0]) + np.kron(one, reference[1])) / math.sqrt(2)
    prep = (s + orbital) / math.sqrt(2)
    x = np.outer(orbital, s.conj()) + np.outer(s, orbital.conj())
    y = 1j * (np.outer(orbital, s.conj()) - np.outer(s, orbital.conj()))
    return code, bell, np.kron(prep, prep), x, y


def well_gate(common_phase, rotation_angle):
    c, s = math.cos(rotation_angle), math.sin(rotation_angle)
    gate = np.eye(3, dtype=complex)
    gate[1:, 1:] = np.exp(-1j * common_phase) * np.array([[c, -s], [s, c]])
    return gate


def cross_test(weights, phases):
    code, bell, probe, x, y = material()
    obs = [np.kron(left, right) for left, right in [(x, x), (y, y), (y, x), (x, y)]]
    readouts = np.zeros(4)
    fidelity, mean_coherence = 0., 0j
    alice, bob = 0j, 0j
    theta_a, theta_b = .29, -.13  # Known rotations folded into the phase budget.
    for weight, (a, b) in zip(weights, phases):
        gate = np.kron(well_gate(a - theta_a, theta_a), well_gate(b - theta_b, theta_b))
        assert np.max(np.abs(code.conj().T @ gate @ code - np.diag(np.exp(-1j*np.array([a,b]))))) < 1e-13
        out_bell = np.kron(gate, np.eye(2)) @ bell
        fidelity += weight * abs(np.vdot(bell, out_bell))**2
        state = gate @ probe
        readouts += weight * np.array([np.vdot(state, op @ state).real for op in obs])
        mean_coherence += weight * np.exp(-1j * (a - b))
        alice += weight * np.exp(-1j*a)
        bob += weight * np.exp(-1j*b)
    # Our Y convention uses |s> first, |d> second. The phase is e^{-i angle}.
    reconstructed = readouts[0] + readouts[1] + 1j*(readouts[2] - readouts[3])
    assert abs(reconstructed - mean_coherence) < 1e-13
    assert abs(2*fidelity - 1 - mean_coherence.real) < 1e-13
    assert abs(mean_coherence - alice*bob.conjugate()) <= math.sqrt(
        max(0., 1-abs(alice)**2)*max(0., 1-abs(bob)**2)) + 1e-13
    return {
        "marginal_phasors_real_imag": [[nround(z.real), nround(z.imag)] for z in (alice,bob)],
        "joint_phasor_real_imag": [nround(mean_coherence.real), nround(mean_coherence.imag)],
        "XX_YY_YX_XY": [nround(v) for v in readouts],
        "fixed_phase_Bell_return": nround(fidelity),
    }


def compute():
    angle = math.acos(.8)
    cases = {
        "common": cross_test([.5,.5], [(angle,angle),(-angle,-angle)]),
        "opposite": cross_test([.5,.5], [(angle,-angle),(-angle,angle)]),
        "complex_sign_control": cross_test([.2,.3,.5], [(.1,-.7),(.7,-.8),(-1.2,.4)]),
    }
    max_delta = 2*math.acos(math.sqrt(.99))
    return {
        "round": 2518,
        "conditional_model": cases,
        "fixed_phase_99_percent_deterministic_tolerance_radians": nround(max_delta),
        "cycles_99_percent": nround(max_delta/(2*math.pi)),
        "differential_Hz_for_assumed_one_millisecond": nround(max_delta/(.001*2*math.pi)),
        "illustrative_equal_point55_marginal_both_gate_interval": [.1,.55],
        "illustrative_independent_both_gate": .3025,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, help="official Figure 5 XLSX, optional")
    options = parser.parse_args()
    if options.source:
        verify_workbook(options.source)
    result = compute()
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if options.check:
        if result != json.loads(OUTPUT.read_text(encoding="utf-8")):
            raise SystemExit("2518 independent replay mismatch")
    else:
        OUTPUT.write_text(text, encoding="utf-8")
    print("2518 independent", hashlib.sha256(text.encode()).hexdigest()[:12])
