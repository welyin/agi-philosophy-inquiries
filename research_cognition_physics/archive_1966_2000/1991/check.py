"""Multiplicity, finite pulse network and recorded two-height return for a fixed-weight source."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def capacity(a, b, weight):
    mult = {j: math.comb(a, weight-j)*math.comb(b, j)
            for j in range(max(0, weight-a), min(weight, b)+1)}
    frontier = {}
    for dimension in sorted(set(mult.values())):
        allowed = [j for j, count in mult.items() if count >= dimension]
        frontier[str(dimension)] = max(allowed)-min(allowed)
    return {"sector_ranks": list(mult.values()), "max_fringe_order_by_dimension": frontier}


def encode(word):
    """Apply H on a clean page, six controlled complements and the B-parity unload."""
    assert (word//8).bit_count() == 2 and (word%8).bit_count() == 1
    output = []
    for branch in (0,1):
        encoded = word ^ (63 if branch else 0)
        page = branch ^ 1 ^ ((encoded%8).bit_count()%2)
        assert page == 0 and encoded.bit_count() == 3
        decoded_branch = 1 ^ ((encoded%8).bit_count()%2)
        decoded = encoded ^ (63 if decoded_branch else 0)
        assert (decoded,decoded_branch) == (word,branch)
        output.append(encoded)
    return output


def returned_operators(phi_a, phi_b, mask_fault=0.0):
    words = [w for w in range(64) if (w//8).bit_count()==2 and (w%8).bit_count()==1]
    # Each matrix is a diagonal return Kraus operator, ordered by sign then by payload.
    returned = np.zeros((2,2,len(words)),dtype=complex)
    for index, word in enumerate(words):
        encoded = encode(word)
        for si, sign in enumerate((-1,1)):
            arms = []
            for state in encoded:
                a, b = state//8, state%8
                fault = mask_fault*((b & 3).bit_count()%2)
                phase = a.bit_count()*phi_a+b.bit_count()*phi_b+fault
                waiting = sum((-1.5*local_phi)%(2*math.pi) for local_phi in (phi_a,phi_b))
                arms.append(np.exp(-1j*sign*(phase+waiting)))
            returned[0,si,index] = (arms[0]+arms[1])/2
            returned[1,si,index] = (arms[0]-arms[1])/2*np.exp(-1j*sign*math.pi/2)
    return returned


def frozen_number(number):
    return round(float(number), 11)


def calculate(data):
    source = json.loads((HERE/data["source"]).read_bytes())
    material_path = HERE/data["thermal_interface"]
    material = json.loads(material_path.read_bytes())
    contact = json.loads((material_path.parent/material["material_pulse"]).read_bytes())
    static = json.loads((HERE/data["static_clock"]).read_bytes())["static"]
    assert source["pulse_theta_in_pi"] == [1,3] and contact["angles_rad"]["A"] == "pi/3"
    a,b = data["slots"]
    weight = data["total_weight"]
    assert (a,b,weight)==(3,3,3)
    K = static["K"]
    phi_a = data["inner_interval_gT_over_hbar_in_pi"]*math.pi
    phi_b = K*phi_a
    difference = phi_b-phi_a
    ferr = frozen_number
    bright = {}
    for name, phis in {"same_height": (phi_a,phi_a), "unequal": (phi_a,phi_b),
                       "twice": (2*phi_a,2*phi_b), "gap_compensated": (phi_a,phi_b/K)}.items():
        out = returned_operators(*phis)
        diff = phis[1]-phis[0]
        np.testing.assert_allclose(out[0],math.cos(diff/2),atol=5e-13)
        np.testing.assert_allclose(out[1],math.sin(diff/2),atol=5e-13)
        bright[name] = ferr(abs(out[0,0,0])**2)
    np.testing.assert_allclose(bright["twice"],(2*bright["unequal"]-1)**2,atol=1e-10)
    faulty = returned_operators(phi_a,phi_b,math.pi)
    ideal = returned_operators(phi_a,phi_b)
    np.testing.assert_allclose(abs(faulty),abs(ideal),atol=1e-12)
    # Within the first A vacancy, B excitations at address 1 and 3 see opposite payload phases.
    np.testing.assert_allclose(faulty[:,:,0],-faulty[:,:,2],atol=1e-12)
    difference_bound = phi_a*(data["working_budgets"]["K_absolute"]
        + (K + data["working_budgets"]["K_absolute"])*data["working_budgets"]["outer_to_inner_proper_g_ratio_absolute"])
    words = math.comb(3,2)*math.comb(3,1)
    source_rate = Fraction(words*3**3,4**6)
    high_rate = source_rate*Fraction(3,4)**2
    return {"fixed_weight_3_plus_3":capacity(3,3,3),"fixed_weight_4_plus_4":capacity(4,4,4),
            "source_raw_six_ready_batch":str(source_rate), "in_full_weight_three":str(Fraction(words,20)),
            "two_independent_single_click_confirmations_if_required":str(high_rate),
            "K":K,"phase_delay_radians":ferr(difference),"clock_bright":bright,
            "K_and_rate_budget_radian":ferr(difference_bound),
            "probability_budget_one_T":ferr(difference_bound/2),
            "single_slot_nonuniform_coherent_error_bound":data["working_budgets"]["each_slot_extra_phase_radian"]*weight,
            "payload_superposition_pass_clean_and_parasitic":[1,0],
            "ideal_clock_completed_branches_on_arbitrary_material_sign_and_payload":[
                ferr(math.cos(difference/2)),ferr(math.sin(difference/2))]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    arguments = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    content = (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    destination = HERE/"results.json"
    if arguments.check:
        if json.loads(destination.read_bytes())!=result:
            raise SystemExit("1991 receipt mismatch")
    else:
        destination.write_bytes(content)
    print("1991 main",hashlib.sha256(content).hexdigest()[:12])
