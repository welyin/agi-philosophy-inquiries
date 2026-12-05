"""Two matter-local feedback steps, with one shared excitation per local return register."""
import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0,1],[1,0]],dtype=complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1,-1])
ZERO,ONE=I
SINGLET=np.array([0,1,-1,0])/sqrt(2)


def kron(*ops):
    result=np.array([[1]])
    for op in ops:
        result=np.kron(result,op)
    return result


def expect(psi,op):
    return float(np.real_if_close(psi.conj()@op@psi))


def clean(value):
    approx=Fraction(float(value)).limit_denominator(4096)
    assert abs(float(approx)-value)<1e-11
    return str(approx)


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def gates():
    # One fermion per named site. The well-mode ordering in 2109 fixes its local spin signs.
    I4=np.eye(4)
    H=(X+Z)/sqrt(2)
    Ry=np.array([[1,-1],[1,1]])/sqrt(2)
    n=np.diag([0,1])
    exchange=np.outer(np.eye(4)[1],np.eye(4)[2])+np.outer(np.eye(4)[2],np.eye(4)[1])
    ex=(I4+(np.cos(pi/4)-1)*(exchange@exchange)-1j*np.sin(pi/4)*exchange)
    orbital_phase=kron(np.diag([1,1j]),I)
    hret=kron(I,orbital_phase@ex@orbital_phase)
    hspin=kron(H,I,I)
    cz=np.eye(8)-2*kron(n,n,I)
    ret_controls_spin=hspin@cz@hspin
    spin_controls_ret=hret@cz@hret
    no_feedback=spin_controls_ret@kron(Ry,I,I)
    complete=no_feedback@ret_controls_spin
    halfquanta=kron(I,n,I)+kron(I,I,n)
    for gate in (hret,hspin,cz,ret_controls_spin,spin_controls_ret,no_feedback,complete):
        same(gate.conj().T@gate,np.eye(8))
        same(halfquanta@gate,gate@halfquanta)
    # Derive code gates from full material unitaries and check their phases.
    register=I4[:,[1,2]]
    code=kron(I,register)
    same(code.T@hret@code,kron(I,H))
    same(code.T@ret_controls_spin@code,kron(I,np.diag([1,0]))+kron(X,n))
    same(code.T@spin_controls_ret@code,kron(np.diag([1,0]),I)+kron(n,X))
    same(complete@code,code@(code.T@complete@code))
    c_code=code.T@cz@code
    same(abs(c_code),I4)
    graph=c_code@(np.ones(4)/2)
    k1,k2=kron(X,Z),kron(Z,X)
    same((I4+k1)@(I4+k2)/4,np.outer(graph,graph))
    assert [clean(expect(graph,o)) for o in (k1,k2)]==["1","1"]
    leaked=kron(I,Z)@graph
    assert [clean((expect(graph,o)+expect(leaked,o))/2) for o in (k1,k2)]==["1","0"]
    return code.T@complete@code,code.T@no_feedback@code


def measured_spin(psi):
    return np.trace(np.trace(np.outer(psi,psi.conj()).reshape(2,2,2,2,2,2,2,2),
                             axis1=3,axis2=7),axis1=1,axis2=4).reshape(4,4)


def bank_histogram(psi):
    weights=abs(psi.reshape(2,2,2,2))**2
    # Physical m=1-r at each site; order 00,01,10,11 is in bank occupations.
    return [clean(weights[:,1-l,:,1-r].sum()) for l,r in product((0,1),repeat=2)]


def run():
    data=json.loads((HERE/"inputs.json").read_bytes())
    material=json.loads((HERE/data["physical_source"]).read_bytes())
    old=json.loads((HERE/data["original_feedback_results"]).read_bytes())
    eps=Fraction(str(material["packet_gap"]))
    delta=Fraction(str(material["orbital_gap"]))
    assert eps==2*delta==Fraction(5,2)
    assert data["return_states_n_m"]==[[0,1],[1,0]]
    assert Fraction(data["exchange_angle_pi_fraction"])==Fraction(1,4)
    assert Fraction(data["phase_pulse_pi_fraction"])==Fraction(1,2)
    complete,without=gates()
    embed=kron(I,ZERO[:,None],I,ZERO[:,None])
    first=kron(complete,complete)@embed
    first_state=first@SINGLET
    M=kron(X,X)
    B=kron(X,I)
    D=kron(Z,Z)
    same(M@D,D@M)
    same(B@D,-D@B)
    eye=np.eye(4)
    results={}
    for cut_a,cut_b in product((0,1),repeat=2):
        local_a=without if cut_a else complete
        local_b=without if cut_b else complete
        state=kron(local_a,local_b)@first_state
        stats=[clean(expect(state,o)) for o in (kron(M,eye),kron(eye,M),kron(M,M))]
        results[f"{cut_a}{cut_b}"]=stats
        assert [int(Fraction(x)) for x in stats[:2]]==old[
                "local_action_expectations_after_feedback_cuts"][f"cut_{cut_a}{cut_b}"]
    assert results=={"00":["1","1","1"],"01":["1","0","0"],
                     "10":["0","1","0"],"11":["0","0","-1"]}
    second=kron(complete,complete)@first
    psi=second@SINGLET
    encoded=[]
    for o in (kron(B,B),kron(D,D)):
        encoded.append(clean(expect(psi,o)))
    assert encoded==["-1","-1"]
    local_blank=kron(I,ZERO[:,None])
    local_code=complete@complete@local_blank
    same(kron(X,I)@local_code,local_code@Z)
    same(D@local_code,-local_code@X)
    same(M@local_code,local_code)
    same(local_code.conj().T@local_code,I)
    # Same one-site histories and even the first and last full energy distributions.
    # After the common Ry x Ry, a singlet has antisymmetric Z outcomes; these local
    # outcomes are exactly what an unread first occupancy record selects.
    branch1=np.eye(16)[:,3]
    branch2=np.eye(16)[:,12]
    same(abs(np.vdot(branch1,first_state))**2,0.5)
    same(abs(np.vdot(branch2,first_state))**2,0.5)
    trajectories=[kron(complete,complete)@b for b in (branch1,branch2)]
    def competitor(o):
        return sum(expect(s,o) for s in trajectories)/2
    fake=[clean(competitor(o)) for o in (kron(B,B),kron(D,D),kron(M,eye),kron(eye,M))]
    assert fake==["0","-1","1","1"]
    # A later which-X copy on the left atom is equivalent to this unread dephasing.
    spin_dephase=kron(B,eye)
    latter=[clean((expect(psi,o)+expect(spin_dephase@psi,o))/2)
            for o in (kron(B,B),kron(D,D),kron(M,eye),kron(eye,M))]
    assert latter==["-1","0","1","1"]
    assert bank_histogram(spin_dephase@psi)==bank_histogram(psi)
    # Which encoded parity is lost is computed from the actual first record.
    for cut_a,cut_b in product((0,1),repeat=2):
        step=kron(without if cut_a else complete,without if cut_b else complete)
        for j,o in enumerate((kron(M,eye),kron(eye,M),kron(M,M))):
            v=sum(expect(step@s,o) for s in (branch1,branch2))/2
            assert clean(v)==results[f"{cut_a}{cut_b}"][j]
            final=step@first_state
            same(expect(final,o),expect(spin_dephase@final,o))
    fake_bins=[sum(Fraction(bank_histogram(s)[i]) for s in trajectories)/2
               for i in range(4)]
    hist=[bank_histogram(first_state),bank_histogram(psi)]
    assert hist==[["0","1/2","1/2","0"],["1/4"]*4]
    assert list(map(str,fake_bins))==hist[1]
    bare=[clean(np.real(SINGLET.conj()@measured_spin(s)@SINGLET)) for s in (first_state,psi)]
    assert bare==["1/2","1/2"]
    same(np.linalg.matrix_power(complete,6),-eye)
    forward_four=np.linalg.matrix_power(complete,4)
    same(kron(forward_four,forward_four)@second,embed)
    max_ent=np.eye(4).reshape(-1)/2
    with_partner=kron(kron(forward_four,forward_four)@second,np.eye(4))@max_ent
    same(with_partner,kron(embed,np.eye(4))@max_ent)
    # An address-oriented X or Y on the logical return is a phase-referenced,
    # energy-conserving exchange. Flip the intervening local return before beat 2.
    receipt_flip={}
    for a,b in product((0,1),repeat=2):
        pulse=kron(I,Y if a else I,I,Y if b else I)
        out=kron(complete,complete)@pulse@first_state
        receipt_flip[f"{a}{b}"]=[clean(expect(out,o)) for o in (kron(M,eye),kron(eye,M),kron(B,B))]
        assert receipt_flip[f"{a}{b}"]==[str((-1)**a),str((-1)**b),"-1"]
    def var(bins):
        w=list(map(Fraction,bins))
        m=[0,1,1,2]
        return sum(p*n*n for p,n in zip(w,m))-sum(p*n for p,n in zip(w,m))**2
    return {"energy_J":{"separation":str(eps),"initial_half_bank_each":str(delta),
                        "combined_above_low":str(2*eps)},
            "per_original_quartet":material["buffer_and_routing"],
            "pulse_levels":{"full_exchange_action_over_hbar":"pi/2",
                            "exchange_for_local_return_H":"pi/4","conditional_phase_action_over_hbar":"pi"},
            "spin_return_phase_gate_calibration":{"basis_preparations":4,"independent_plus_plus":1,
                "XZ_ZX_target_expectations":[1,1],"unread_return_copy_expectations":[1,0]},
            "local_M_A_M_B_product_under_cut":results,
            "blind_return_Y_pulse_M_A_M_B_old_ZZ":receipt_flip,
            "encoded_old_ZZ_XX_ideal":encoded,
            "after_undisclosed_first_berth_measurement_BB_DD_MA_MB":fake,
            "after_undisclosed_final_spin_X_measurement_BB_DD_MA_MB":latter,
            "bare_singlet_return_after_one_and_two":bare,
            "both_bank_occupations_after_one_and_two_00_01_10_11":hist,
            "both_bank_total_variances_in_half_quanta_squared":[str(var(z)) for z in hist],
            "both_bank_total_mean_in_half_quanta":"1",
            "six_identical_beats_restore_spins_both_full_banks_and_reference":True,
            "local_encoded_isometry_with_arbitrary_spin_reference":True}


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    obj=run()
    raw=(json.dumps(obj,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.parse_args().check:
        if target.read_bytes()!=raw:
            raise SystemExit("2111 paired feedback mismatch")
    else:
        target.write_bytes(raw)
    print("2111 two physical local feedback cycles",hashlib.sha256(raw).hexdigest()[:12])
