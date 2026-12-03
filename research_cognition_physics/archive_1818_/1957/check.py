"""Recursive matter on independently surveyed patches, from the original two-column isometry."""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def binary_entropy(r):
    return -sum(x*math.log(x) for x in (r,1-r) if x > 0)


def extend(arms, local, axes):
    """Replace a single old slot with both daughters, retaining labelled order."""
    front = np.moveaxis(arms, axes, 0)
    after = np.tensordot(local.reshape(2,2,2), front, axes=(2,0))
    return np.moveaxis(after, (0,1), (axes,axes+1))


def native_tree(count, gate, mixer, root):
    # First two anchors; repeatedly split site zero, leaving the other anchor last.
    arms = (gate @ root).reshape(2,2)
    for _ in range(count):
        interim = extend(arms, gate, 0)
        rotated = np.tensordot(mixer, interim, axes=(1,1)).swapaxes(0,1)
        arms = extend(rotated, gate, 1)
    left = [0] + list(range(1, 2*count, 2))
    right = [2*count+1] + list(range(2,2*count+1,2))
    return arms.transpose(left + right).reshape(2**(count+1), -1)


def calculate(cfg):
    sys.path.insert(0, str(SOURCES))
    try:
        raw = importlib.import_module(cfg["seed"]).ENCODE
    finally:
        sys.path.pop(0)
    basis = np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    gate = np.kron(basis,basis).conj().T @ raw @ basis
    phase = np.diag([1, np.exp(1j*math.pi/3)])
    mixer = basis.conj().T @ phase @ basis
    x = np.array([[0,1],[1,0]])
    angle = math.pi/6
    equal(mixer, np.exp(1j*angle)*(math.cos(angle)*np.eye(2)-1j*math.sin(angle)*x))
    g = cfg["root_plus_prob"]
    root = np.array([math.sqrt(g), 1j*math.sqrt(1-g)])
    entropy = binary_entropy(.25)
    entropies = {}
    for count in range(5):
        for label, pulse, expected in [("bare",np.eye(2),0),("old_phase",mixer,entropy)]:
            matrix = native_tree(count, gate, pulse, root)
            local_probs = np.real(np.diag(matrix @ matrix.conj().T))
            equal(matrix @ matrix.conj().T, np.diag(local_probs))
            actual = -sum(q*math.log(q) for q in local_probs if q > 1e-13)
            equal(actual, binary_entropy(g)+count*expected)
            entropies[f"{label}_{count}"] = round(actual,10)
    matrix = native_tree(2, gate, mixer, root)
    # Address exchange at each station, retaining only runs with unequal new signs.
    permuted = np.arange(8).reshape(2,2,2).swapaxes(1,2).ravel()
    mask = np.array([(word & 1) != ((word >> 1) & 1) for word in range(8)])
    crossed = matrix[np.ix_(permuted, permuted)]
    witness = np.sum(matrix[mask,:].conj()*crossed[mask,:]).real
    equal(witness, 2*.25*.75)
    # All-diagonal mixture has identical occupations and zero off-diagonal exchange.
    equal(np.sum(np.diag(matrix @ matrix.conj().T)[mask]).real, witness)
    areas = json.loads((HERE/cfg["mechanical_areas"]).read_bytes())
    original = areas["old_total_area"]
    density = 4*entropy/original
    six = areas["per_label_measured_six_area"]
    discrepancy = [6*entropy-density*value for value in six]
    equal(sum(discrepancy)/len(six),0)
    threshold = areas["error_six_minus_three_halves_four"]*density
    face_error = areas["error_per_triangle_for_frozen_shape"] + 5e-11
    area_four_error, area_six_error = 4*face_error, 6*face_error
    ratio_error = density*(area_six_error + max(six)/original*area_four_error)/(1-area_four_error/original)
    assert min(map(abs,discrepancy)) > ratio_error > threshold
    en = json.loads((HERE/cfg["funded_birth"]).read_bytes())["energies"]
    charge_cost = 2*en["C"]-en["N"]
    additional_pair = en["N"] + charge_cost
    return {"phase_flip_probability":.25,"relative_entropy_nat_per_pair":round(entropy,10),
            "verified_cut_entropies_with_anchor":entropies,
            "two_pair_exchange_with_opposite_local_signs":{"coherent":round(witness,10),"fully_dephased":0.0},
            "shape_area_four":original, "four_fitted_nat_per_area":round(density,10),
            "relative_entropy_four_six_nats":[round(n*entropy,10) for n in [4,6]],
            "six_entropy_minus_fitted_area_nats":[round(t,10) for t in discrepancy],
            "mean_residual_nat":0.0, "geometry_linear_null_test_error_nats":round(threshold,10),
            "including_refitted_four_face_denominator_error_nats":round(ratio_error,10),
            "rest_energy_paid_for_four_six_cells_plus_anchor":[charge_cost+n*additional_pair for n in (4,6)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    wire = json.dumps(result,indent=2)+"\n"
    target = HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_bytes()) == result
    else:
        target.write_text(wire,encoding="utf8")
    print("1957 primary",hashlib.sha256(wire.encode()).hexdigest()[:12])
