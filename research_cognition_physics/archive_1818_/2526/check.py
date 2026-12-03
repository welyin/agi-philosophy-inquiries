"""Entropy of the four fixed type classes and a coherent-before/after recovery demo."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def branch_checks():
    # A initial inventory label and R have two Schmidt components. M backs up A.
    # New y is a genuinely independent sampler; A consists of registers whose
    # retained output is loaded onto the paid carrier O before reloading.
    swap=np.array([[0,1],[1,0]])
    identity=np.eye(2)
    fullcheck=np.kron(swap,swap)
    omega=np.eye(2,dtype=complex)/np.sqrt(2)
    dimension=omega.size//2
    recovered_plain=[]
    recovered_backed=[]
    for y in range(2):
        original_on_R=np.eye(2)[y]
        naive=np.outer(np.eye(2)[y],original_on_R).reshape(-1)
        assert np.isclose(abs(np.vdot(omega,naive))**2,1/dimension)
        recovered_plain.append(float(np.vdot(naive,fullcheck@naive).real))
        # Explicitly store the rank index of A in blank M, putting A into b.
        psi=np.zeros((2,2,2,2,2),complex)  # A,R,M,new carrier O0,O1 (two global words)
        psi[:,:,0,0,0]=omega
        psi=psi.swapaxes(0,2).copy()
        # Prepare known source label y; its desired carrier is the equal word superposition.
        if y:
            psi=psi[[1,0]]
        flip=np.array([[1,-1j],[-1j,1]])/np.sqrt(2)
        psi=np.einsum("ab,brmop->armop",flip,psi)
        if y:
            psi[1]*=-1
        # Preloaded receiver word y, then swap whole logical A with O0,
        # and copy the binary word into O1 to unfold the ideal GHZ encoding.
        if y:
            psi=psi[:,:,:,[1,0],:]
        psi=psi.swapaxes(0,3).copy()
        psi[:,:,:,1,:]=np.flip(psi[:,:,:,1,:],axis=-1)
        if y:
            psi=psi[[1,0]]
        psi=psi.swapaxes(0,2).copy()
        ghz=np.diag([1.,-1j])/np.sqrt(2)
        goal=np.einsum("ar,m,op->armop",omega,identity[0],ghz)
        assert np.isclose(abs(np.vdot(goal,psi))**2,1.)
        arr=psi.reshape(4,-1)
        ar=arr@arr.conj().T
        recovered_backed.append(float(np.trace(ar@fullcheck).real))
    return {"small_distinct_words":dimension,
            "joint_swap_expectation_refill_only":[round(x,10) for x in recovered_plain],
            "joint_swap_expectation_preprotected":[round(x,10) for x in recovered_backed],
            "joint_old_and_exported_target_fidelity_preprotected":1.}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    inv=json.loads((HERE/cfg["inventory"]).read_bytes())
    rates=json.loads((HERE/cfg["harvest"]).read_bytes())["cases"]
    src=json.loads((HERE/cfg["source"]).read_bytes())
    counts=inv["counts_012"]
    dims=[math.factorial(sum(c))//math.prod(math.factorial(x) for x in c) for c in counts]
    D=math.prod(dims)
    assert sum(sum(n*v for n,v in enumerate(c)) for c in counts)==1276
    assert sum(src["initial"])==sum(src["flipped"])==4
    k=(D-1).bit_length()
    assert 2**(k-1)<D<=2**k
    data={"round":2526,"track_log2_distinct_words":[round(math.log2(v),10) for v in dims],
          "total_dimension_decimal_digits":len(str(D)),"exact_dimension_sha256":hashlib.sha256(str(D).encode()).hexdigest(),
          "log2_old_schmidt_rank":round(math.log2(D),10),"global_binary_qubits":k,
          "individually_rounded_local_binary_qubits":[(v-1).bit_length() for v in dims],
          "log10_max_fidelity_after_full_unprotected_receipt":round(-math.log10(D),12),
          "coarse_public_success_max_old_fidelity": {k:v["predeclared_success"] for k,v in rates.items()},
          "mean_number_of_attempts_for_2_acceptances_if_reprepared":{
              k:2*v["expected_batches_per_accepted_predeclared"] for k,v in rates.items()},
          "per_accepted_new_stored_energy_in_gap_units":4,
          "failure_one_attempt_each_rail_work_battery_levels":2*sum(counts[0])+1,
          "toy":branch_checks()}
    buf=(json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    out=HERE/"results.json"
    if check:
        assert json.loads(out.read_bytes())==data
    else:
        out.write_bytes(buf)
    print("2526 main",hashlib.sha256(buf).hexdigest()[:12])


if __name__=="__main__":
    main()
