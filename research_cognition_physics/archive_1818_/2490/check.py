"""Explicit address swaps, shell filters and inherited count benchmark."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def pair_materials(n, unknown_sign, align, theta):
    """On the odd physical pair code, encode the positive sign on the second site as 1."""
    witness_a = unknown_sign
    neutral = witness_a if align else 0
    before = [unknown_sign] * n
    aligned = [a ^ neutral for a in before]
    neutral ^= witness_a if align else 0
    assert neutral == 0 and witness_a == unknown_sign
    # Bare swap is exp(-i theta X). The same A-local phase makes aligned amplitudes real.
    amplitudes = []
    for word in range(1 << n):
        value = 1 + 0j
        for j, start in enumerate(aligned):
            bit = (word >> j) & 1
            value *= (math.cos(theta) if bit == start else -1j * math.sin(theta)) * (1j ** bit)
        amplitudes.append(value)
    assert abs(sum(abs(v)**2 for v in amplitudes) - 1) < 3e-14
    return amplitudes


def shells(amplitudes, n):
    return [sum(abs(amp)**2 for word, amp in enumerate(amplitudes) if word.bit_count() == k)
            for k in range(n+1)]


def binomial(n, w):
    return [math.comb(n,k)*w**k*(1-w)**(n-k) for k in range(n+1)]


def matmul(a, b):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)) for i in range(2))


def rotation_z(angle):
    return ((cmath.exp(-.5j*angle), 0), (0, cmath.exp(.5j*angle)))


def exchange(angle):
    return ((math.cos(angle), -1j*math.sin(angle)), (-1j*math.sin(angle), math.cos(angle)))


def check_compiled_angle(theta):
    product = rotation_z(math.pi/2)
    for gate in (exchange(math.pi/4), rotation_z(2*theta), exchange(-math.pi/4), rotation_z(-math.pi/2)):
        product = matmul(product, gate)
    expected = exchange(theta)
    assert max(abs(product[i][j]-expected[i][j]) for i in range(2) for j in range(2)) < 1e-14


def one_test(n, w):
    theta = math.asin(math.sqrt(w))
    check_compiled_angle(theta)
    al0, al1 = [pair_materials(n, s, True, theta) for s in (0, 1)]
    assert max(abs(a-b) for a,b in zip(al0,al1)) < 1e-14
    assert max(abs(a.imag) for a in al0) < 1e-14
    raw0, raw1 = [pair_materials(n, s, False, theta) for s in (0, 1)]
    pk, qk = shells(raw0,n), shells(raw1,n)
    analytic = binomial(n,w)
    assert max(abs(a-b) for a,b in zip(pk,analytic)) < 1e-14
    assert max(abs(a-b) for a,b in zip(qk,reversed(analytic))) < 1e-14
    # Project the actual pure outputs. The complex relative phase depends only on k.
    bridges = [sum(a.conjugate()*b for word,(a,b) in enumerate(zip(raw0,raw1))
                   if word.bit_count()==k) for k in range(n+1)]
    for k in range(n+1):
        assert abs(abs(bridges[k])-math.sqrt(pk[k]*qk[k])) < 1e-14
    deterministic_return = (1+sum(abs(v) for v in bridges))/2
    assert abs(deterministic_return - (1+(2*math.sqrt(w*(1-w)))**n)/2) < 2e-14
    # All-start exact reversal has an explicit success operator on each occupied shell.
    filtered = []
    for a,b in zip(pk,qk):
        scaled = min(a,b)
        assert 0 <= scaled/a <= 1 and 0 <= scaled/b <= 1
        filtered.append(scaled)
    # A Bell root has equal prior. This test uses only the deposited A material.
    mixture = [(a+b)/2 for a,b in zip(pk,qk)]
    mean = sum(k*v for k,v in enumerate(mixture))
    variance = sum((k-mean)**2*v for k,v in enumerate(mixture))
    assert abs(variance - (n*w*(1-w)+n*n*(1-2*w)**2/4)) < 2e-13
    joint_aligned_root_and_original_pair_partner_return = sum(x*x for x in analytic)
    return {
        "w": w, "theta_radians": theta, "beta_Delta": math.log((1-w)/w),
        "aligned_root_return": 1, "aligned_count_mean": n*w, "aligned_count_variance": n*w*(1-w),
        "aligned_joint_old_root_and_new_pair_return_after_public_K": joint_aligned_root_and_original_pair_partner_return,
        "aligned_exact_root_on_all_inputs": 1,
        "unaligned_root_Bell_optimum_given_K": deterministic_return,
        "unaligned_unknown_root_exact_filter_success_all_starts": sum(filtered),
        "unaligned_Bell_input_count_mean": mean, "unaligned_Bell_input_count_variance": variance,
        "unaligned_two_distinct_sites_covariance_Bell_input": (1-2*w)**2/4,
        "one_unseen_total_pi_control_phase_aligned_Bell": math.cos(math.pi/2)**2,
        "p_k": analytic
    }


def tidy(a):
    if isinstance(a,dict):
        return {k:tidy(v) for k,v in a.items()}
    if isinstance(a,list):
        return [tidy(v) for v in a]
    if isinstance(a,float):
        return float(f"{a:.11g}") if abs(a)>1e-14 else 0.0
    return a


def result():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    n = inp["number_of_delivered_pairs"]
    return tidy({"round":2490,"n":n,"material_upper_budget":{
        "temporary_witness_pairs":1,"forward_Ugen":n+1,"inverse_Ugen":1,"birth_or_reverse_contacts":4*(n+2),
        "maximum_blank_slots_for_the_2035_production_line":2*n+3,"net_new_signed_C":2*n,
        "controlled_physical_pair_swaps":n,"neutral_xor_writes_including_erasure":2,
        "fixed_length_count_page_bits":math.ceil(math.log2(n+1))},
        "benchmarks":[one_test(n,w) for w in inp["target_bright_probabilities"]]})


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    verify = arg.parse_args().check
    data = (json.dumps(result(),sort_keys=True,indent=2) + "\n").encode("utf-8")
    target = HERE/"results.json"
    if verify:
        if target.read_bytes()!=data:
            raise SystemExit("2490 mismatch")
    else:
        target.write_bytes(data)
    print("2490", hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
