"""Partner return and two cross-pair reverse-pulse receipts in the paid dimer."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(2)
BASIS = np.eye(4)
S = (BASIS[1]-BASIS[2])/sqrt(2)
P = np.outer(S,S)
T = np.eye(4)-P


def rational(value):
    approximate = F(float(np.real_if_close(value))).limit_denominator(100000)
    assert abs(value-float(approximate)) < 5e-13
    return str(approximate)


def regroup(matrix):
    """Order A1,B1,A2,B2 becomes A1,A2,B1,B2 (fixed one particle per mode)."""
    return matrix.reshape((2,)*8).transpose(0,2,1,3,4,6,5,7).reshape((16,16))


def reports(rho):
    vals=[rational(np.trace(np.kron(i,j)@rho)) for i in (P,T) for j in (P,T)]
    assert sum(map(F,vals))==1
    return vals


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    source=json.loads((HERE/cfg["kinetic_calibration"]).read_bytes())
    inventory=json.loads((HERE/cfg["inventory_readout"]).read_bytes())
    gap=F(str(source["tagged_kinetic"]))-F(str(source["low_kinetic"]))
    assert gap==F(5,2) and cfg["double_wells"]==4
    # Input bright/dark basis; left doublon changes sign under exp(i pi nL/2).
    bright=np.array([1,1])/sqrt(2)
    dark=np.array([1,-1])/sqrt(2)
    phase=np.diag([-1,1])
    assert np.allclose(phase@dark,-bright)
    assert np.allclose(np.diag(np.exp(1j*np.pi*np.array([2,0]))),np.eye(2))
    # Successful outgoing states are the same spin singlet for either time.
    # Retaining the time label gives a dephasing channel after its public copy.
    f_by_echo={}
    for overlap in (F(0),F(1,2),F(1)):
        ch=np.array([[1,0,0,float(overlap)], [0,0,0,0],
                     [0,0,0,0], [float(overlap),0,0,1]])/2
        max_ent=(BASIS[0]+BASIS[3])/sqrt(2)
        f_by_echo[str(overlap)]=rational(max_ent@ch@max_ent)
        assert F(f_by_echo[str(overlap)])==(1+overlap)/2
    # Any constant qubit output gives F_e=1/4 even if the two separated spins remain in S.
    ref_output=np.kron(EYE/2,np.array([[.6,.1j],[-.1j,.4]]))
    assert rational(max_ent@ref_output@max_ent)=="1/4"

    two_singlets=regroup(np.kron(P,P))
    fresh_mixed=np.eye(16)/16
    local_memory=np.kron(P,P)/4+3*np.kron(T/3,T/3)/4
    assert reports(two_singlets)==reports(local_memory)==["1/4","0","0","3/4"]
    assert reports(fresh_mixed)==["1/16","3/16","3/16","9/16"]
    opposite_mixture=np.diag([0,.5,.5,0])
    assert reports(regroup(np.kron(opposite_mixture,opposite_mixture)))[0]=="1/8"
    for pair in (0,1):
        single=np.trace(regroup(local_memory).reshape(4,4,4,4),axis1=pair,axis2=pair+2)
        assert np.allclose(single,np.eye(4)/4)
    # The second pair can instead be an independently prepared pure singlet reference.
    reference_effect=regroup(np.kron(P,P)) @ np.kron(np.eye(4),P)
    assert np.allclose(np.trace(reference_effect.reshape(4,4,4,4),axis1=1,axis2=3),P/4)
    for num in range(21):
        singlet_fraction=F(num,20)
        rho=float(singlet_fraction)*P+float((1-singlet_fraction)/3)*T
        measured=F(reports(regroup(np.kron(rho,rho)))[0])
        expected=(singlet_fraction**2+(1-singlet_fraction)**2/3)/4
        assert measured==expected
        if num <= 10:
            assert measured <= F(1,12)
    both={}
    for source_name in ("fixed_kinetic_offsets","enabled_two_packet_kinetic_exchange"):
        data=inventory[source_name]
        high_two=F(data["kinetic_high_count_0_1_2_from_two_meters"][2])
        both[source_name]={"two_paid_and_separated_after_retry":str(high_two),
                           "detected_two_local_energy_rises_ideal":str(high_two/4),
                           "detected_two_local_energy_rises_fully_mixed":str(high_two/16)}
    return dict(early_late_max_partner_echo=f_by_echo,spins_only_partner_echo="1/4",
                joint_reverse_receipts_SS_ST_TS_TT=dict(ideal=reports(two_singlets),
                    independent_unpolarized=reports(fresh_mixed),correlated_local_memories=reports(local_memory)),
                independent_SU2_invariant_separable_coincidence_upper="1/12",
                independent_identical_separable_coincidence_upper="1/8",
                common_mean_credited_energy_each_station_J=str(gap/4),
                two_source_trials=both)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.parse_args().check:
        if raw!=dest.read_bytes():
            raise SystemExit("2108 independent reverse-pulse results changed")
    else:
        dest.write_bytes(raw)
    print("2108 independent reverse receipts",hashlib.sha256(raw).hexdigest()[:12])
