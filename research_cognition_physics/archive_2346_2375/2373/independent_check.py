"""Lift the old physical triplet pulses into a fixed total-energy shell."""
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "independent_results.json"
OLD = runpy.run_path(str(HERE.parent/"2361"/"check.py"))
I = np.eye(3)


def normed(x):
    return float(f"{float(x):.10g}")


def clean(x):
    return float(np.max(np.abs(x))) < 3e-8


def encode(sectors, ancillary_dim):
    energies = (0,1,3)
    return sum(np.kron(np.kron(proj,np.eye(ancillary_dim)), np.eye(4)[:,[3-e]])
               for e,proj in zip(energies,sectors))


def run():
    pulses = json.loads((HERE.parent/"2355"/"results.json").read_text(encoding="utf8"))
    t = math.pi/math.sqrt(7)
    mid = pulses["pulse_times_Jt_over_hbar"][1]
    spin = OLD["exchange_matrices"]
    expm = OLD["propagator"]
    traceless = OLD["tensor_basis"]()
    singlet = I.ravel()/math.sqrt(3)
    swap = np.eye(9).reshape(3,3,9).swapaxes(0,1).reshape(9,9)
    p0 = np.outer(singlet,singlet)
    p1 = (np.eye(9)-swap)/2
    p2 = np.eye(9)-p1-p0
    sectors = [p0,p1,p2]
    e_ham = p1+3*p2
    wallet_ham = np.diag(np.arange(4))
    code = encode(sectors,1)
    bare = np.kron(e_ham,np.eye(4))+np.kron(np.eye(9),wallet_ham)
    assert clean(code.T @ code-np.eye(9)) and clean(bare@code-3*code)
    code_a = np.kron(I,code)
    x, z = spin(3,0,1), spin(3,1,2)
    h = 2*x+z
    blank = np.kron(I,singlet[:,None])
    half = expm(h,t/2) @ blank
    midway_j1 = np.linalg.norm(np.kron(I,p1)@half[:,0])**2
    assert midway_j1 > .05
    W = expm(h,t) @ expm(z,mid) @ expm(h,t) @ blank
    h_lift = code_a @ h @ code_a.T
    initial = code_a @ blank
    obtained = expm(h_lift,t) @ expm(code_a@z@code_a.T,mid) @ expm(h_lift,t) @ initial
    assert clean(obtained-code_a@W)
    assert clean(np.kron(I,bare)@h_lift-h_lift@np.kron(I,bare))
    Wphys = obtained.reshape(3,9,4,3)
    V = W.reshape(3,9,3)
    c0 = np.trace(np.einsum("e,aei->ai",singlet,V))/3
    c2 = np.vdot(traceless[0],np.einsum("e,aei->ai",traceless[0].ravel(),V))
    phase = c2/abs(c2) * c0.conjugate()/abs(c0)
    s0 = np.kron(singlet,singlet)
    s2 = sum(np.kron(T.ravel(),T.ravel()) for T in traceless)/math.sqrt(5)
    ep = encode(sectors,9)
    rel = ep @ (math.sqrt(2/27)*s0 + 5/math.sqrt(27)*phase*s2)
    output_blank = ep @ s0
    bare_ep = np.kron(np.kron(e_ham,np.eye(9)),np.eye(4))+np.kron(np.eye(81),wallet_ham)
    assert clean(bare_ep@rel-3*rel) and clean(bare_ep@output_blank-3*output_blank)
    old_read = json.loads((HERE.parent/"2361"/"results.json").read_text(encoding="utf8"))
    read_z = spin(4,0,1)
    read_r = expm(2*spin(4,2,0)+read_z,t)
    prep = read_r.copy()
    for j, duration in enumerate(old_read["relative_phases_forward_dwell_Jt_over_hbar"]):
        prep = expm(read_z,duration) @ prep
        if j < 2:
            prep = read_r @ prep
    restored = ep @ (prep.conj().T @ (ep.T @ rel))
    assert abs(np.vdot(output_blank,restored))**2 > 1-1e-12
    for axis in ([1,0,0], [2,-3,5], [1,1,1]):
        u = np.array(axis)/np.linalg.norm(axis)
        program = np.kron(u,u)
        k = np.einsum("epn,aenj,p->aj",rel.conj().reshape(9,9,4),Wphys,program)
        assert clean(k-(c0/abs(c0))*math.sqrt(2/27)*np.outer(u,u))
        # Input A is half of a maximally entangled pair with isolated history R.
        y = np.einsum("aenr,p->arepn",Wphys,program).reshape(9,324)/math.sqrt(3)
        yes = y@rel.conj()
        rejected = y-np.outer(yes,rel)
        assert clean(y@y.conj().T - rejected@rejected.conj().T - np.outer(yes,yes.conj()))
        joint = yes.reshape(3,3)
        normalized_r = joint.T@joint.conj()/np.vdot(yes,yes)
        assert clean(normalized_r-np.outer(u,u))
        assert abs(np.vdot(yes,yes).real-2/81)<1e-9
    # Full midpoint superoperator on a Bell test.
    links = Wphys.transpose(0,1,3,2).reshape(81,4)/math.sqrt(3)
    ideal = V.ravel()/math.sqrt(3)
    actual = links@links.conj().T
    delta = np.outer(ideal,ideal.conj())-actual
    trace_dist = np.abs(np.linalg.eigvalsh(delta)).sum()/2
    fid = np.vdot(ideal,actual@ideal).real
    assert abs(trace_dist-math.sqrt(2)/3)<1e-8 and abs(fid-5/9)<1e-8
    # Original wallet is now the payment, the bath has gap 3 in J_E units.
    pay = np.eye(8)
    pay[[6,1]] = pay[[1,6]]
    hpay = np.diag([b+3*t for b in range(4) for t in range(2)])
    assert clean(pay@hpay-hpay@pay)
    hist = {q:0. for q in (0,3)}
    for old_t, prior in enumerate((.75,.25)):
        end = np.argmax(pay[:,6+old_t])
        new_b, new_t = divmod(end,2)
        heat = 3*(new_t-old_t)
        assert new_b-3 == -heat
        hist[heat] += prior
    # Print only analytic central numbers checked with physical unitaries.
    return {"old_pulse_times":"2355/results.json; first and last pi/sqrt(7)",
            "J_P":0, "wallet_initial_energy_in_JE":3, "wallet_initial_energy_coherence":0,
            "four_wallet_levels_in_JE":[0,1,2,3],"old_intermediate_probability_j1":normed(midway_j1),
            "max_business_success_coefficient":normed(2/27),
            "distance_from_independent_standalone_V":normed(math.sqrt(2)/3),
            "pure_input_midpoint_projection_back_on_V":normed(5/9),
            "joint_pointer_wallet_read_keeps_the_old_partner_in_the_exact_business_branch":True,
            "aligned_positive_heat_per_all_ready":normed(hist[3]*2/27),
            "Bell_all_ready_flags_yes_heat_yes_zero_no_zero":[normed(hist[3]*2/81),normed(hist[0]*2/81),normed(1-2/81)],
            "complete_which_sector_record_fixed_read_orthogonal_positive_heat":normed(hist[3]*4/243),
            "reset_then_pay_only_on_success":"failure keeps its actual pointer, program, and wallet",
            "scope":"requires common coherent access to pointer and the same named wallet; no independent time phase"}


if __name__ == "__main__":
    data = (json.dumps(run(), indent=2) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == data
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
