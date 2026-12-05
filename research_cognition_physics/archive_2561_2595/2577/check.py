"""Heralded gate from the 2|4 or 3|3 split of the same six material leaves."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def parity(word):
    inversions = sum(x > y for i, x in enumerate(word) for y in word[i+1:])
    return -1 if inversions % 2 else 1


def prepared_charts(m):
    """Amplitudes in the 1+5 Hodge frame after the physical identity or one SWAP."""
    first = np.zeros(6)
    second = np.zeros(6)
    amplitude = 1 / math.sqrt(math.factorial(m) * math.factorial(6-m))
    for left in itertools.permutations(range(m)):
        for right in itertools.permutations(range(m, 6)):
            word = list(left+right)
            split_amplitude = amplitude * parity(left) * parity(right)
            for swapped, chart in ((False, first), (True, second)):
                dims = word.copy()
                if swapped:
                    dims[0], dims[m] = dims[m], dims[0]
                # The sign of the labelled six-word is exactly the coefficient sign of the complement.
                chart[dims[0]] += split_amplitude*parity(dims)/math.sqrt(math.factorial(5))
    return first, second


def algebra_dimension(rays):
    dimension = len(rays[0])
    generators = []
    for ray in rays:
        v = np.array(ray, dtype=complex)
        generators.append(1j*np.outer(v,v.conj())/np.vdot(v,v))
    matrices = []
    vectors = []

    def insert(matrix):
        vector = np.concatenate((matrix.real.ravel(),matrix.imag.ravel()))
        for other in vectors:
            vector -= np.dot(vector,other)*other
        norm = np.linalg.norm(vector)
        if norm < 1e-9:
            return
        vector /= norm
        vectors.append(vector)
        width=dimension**2
        normalized=(vector[:width]+1j*vector[width:]).reshape(dimension,dimension)
        matrices.append(normalized)
    for generator in generators:
        insert(generator)
    index = 0
    while index<len(matrices):
        for generator in generators:
            a = matrices[index]
            insert(a@generator-generator@a)
        index+=1
    return len(matrices)


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    cases = []
    # Complex, nonmaximal target-reference input. Rotate the material frame to test transposition conventions.
    h = np.arange(6)
    frame = np.exp(2j*np.pi*np.outer(h,h)/6)/math.sqrt(6)
    target_reference = np.exp(1j*np.outer(h+1,[.31,.52,.77]))*(h[:,None]+1)
    target_reference /= np.linalg.norm(target_reference)
    for m in cfg["rank_of_polarization"]:
        n=6-m
        count=math.comb(6,m)
        first,second=prepared_charts(m)
        expect=math.sqrt(6/count)
        assert np.allclose(first,expect*np.array([1/m]*m+[0]*n))
        assert np.allclose(second,-expect*np.array([0]*m+[1/n]*n))
        phi=cfg["neutral_split_phase_rad"]
        theta=math.atan2(n,m)
        amplitudes=[
            ((m*first-n*np.exp(1j*phi)*second)/6,phi,1/count),
            (math.cos(theta)*first-1j*math.sin(theta)*second,math.pi/2,36/(count*(m*m+n*n)))
        ]
        probabilities=[]
        for chart, angle, expected_success in amplitudes:
            norm=np.vdot(chart,chart).real
            assert abs(norm-expected_success)<1e-13
            unitary=frame@np.diag([1]*m+[np.exp(1j*angle)]*n)@frame.conj().T
            # Contract input and five Hodge leaves against the original six-leaf singlet.
            operator=frame@np.diag(chart)@frame.conj().T/math.sqrt(6)
            got=operator@target_reference
            assert np.linalg.norm(got-math.sqrt(norm)/6*unitary@target_reference)<1e-13
            probabilities.append(float(f"{norm/(36*count):.12g}"))
        cases.append({"m":m,"root_split_denominator":count,
                      "registered_phase_one_start_denominator":36*count**2,
                      "plain_partial_swap_one_start_denominator":count**2*(m*m+n*n),
                      "numeric_all_start_rates":probabilities,
                      "fixed_partial_swap_theta_rad":round(theta,12),
                      "dephased_paths_Bell_fidelity":round((m*m+n*n)/36,12),
                      "state_independent_business_pass_given_program":"1/36",
                      "returned_original_six_leaves_on_final_nondemolition_pass":True})
    dims=[algebra_dimension(cfg[key]) for key in ("calibration_color_axes","calibration_weak_axes")]
    assert dims==[9,4]
    return {"programs":cases,"generated_lie_dimensions_including_central_phase":dims,
            "orientation_free_quarter_phase_test_fidelity_max":0.5,
            "one_each_two_prepared_programs_business_pass_denominator":36**2,
            "one_each_separate_single_start_phase_gate_denominator":8100*14400}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    output=json.dumps(calculate(),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    target=HERE/"results.json"
    if options.check:
        if target.read_text(encoding="utf-8")!=output:
            raise SystemExit("stored results differ")
    else:
        target.write_text(output,encoding="utf-8")
    print("2577",hashlib.sha256(output.encode("utf-8")).hexdigest()[:12])
