"""Translation echo across a real capture, its shell filter, and missing seam coherence."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent
FEEDBACK=ARCHIVE.parent.parent/"猜想/知行闭环的分化与物质生成猜想/闭环分化验证/public_choice_quantum_return.py"


def same(a,b):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)


def x_reader():
    sys.path.insert(0,str(FEEDBACK.parent))
    try:
        native=runpy.run_path(str(FEEDBACK))
    finally:
        sys.path.pop(0)
    def read(a,b):
        state=np.zeros((2,2,2,2)+a.shape,complex)
        state[0,0,0,0]=a/math.sqrt(2)
        state[0,1,0,0]=b/math.sqrt(2)
        out=native["issue_reading"](state,0.,0,(2,3))
        same(np.linalg.norm(out[:,:,1,0])+np.linalg.norm(out[:,:,0,1]),0.)
        norm=sum(np.linalg.norm(out[:,:,v,v])**2 for v in (0,1))
        minus=np.linalg.norm(out[:,:,1,1])**2
        return norm,1-2*minus/norm
    return read


def wire_half_turn(n):
    # One occupied rail, alternating disjoint nearest-neighbour resonant swaps.
    eye=np.eye(n)
    pipe=eye.copy()
    for step in range(n//2):
        gates=eye.copy()
        for j in range(step%2,n,2):
            k=(j+1)%n
            gates[[j,k]]=eye[[k,j]]
        pipe=gates@pipe
    same(pipe,np.roll(eye,n//2,axis=0))
    return pipe


def main():
    config=json.loads((ARCHIVE/"1845"/"inputs.json").read_bytes())
    bare=config["receiver_rest_mass"]
    omega=math.hypot(*config["old_mass_and_abs_momentum"])
    by_k=[]
    for k in range(1,7):
        mu=math.sqrt((bare+k*omega)**2-k*k)
        critical=k*bare/(mu-bare)
        assert 1 < critical < 8
        def detuning(n):
            return math.hypot(bare,n)+k*omega-math.hypot(mu,n+k)
        candidates=(-1,1,8,9)
        closest=min(candidates,key=lambda n:abs(detuning(n)))
        same(detuning(0),0.)
        same(detuning(2*bare*omega),0.)
        by_k.append({"k":k,"nearest_off_resonant_integer":closest,
                     "minimum_absolute_detuning":round(abs(detuning(closest)),10)})
    nsite=24
    grid=np.arange(nsite)
    fourier=np.exp(2j*np.pi*np.outer(grid,grid)/nsite)/math.sqrt(nsite)
    half=wire_half_turn(nsite)
    read=x_reader()
    # Attain the tight tradeoff between localization and the post-only visibility.
    localized=np.eye(nsite)[:,0]
    s=.01
    phased=np.sqrt(1-s)*localized+math.sqrt(s)*half@localized
    _,v=read(phased,half@phased)
    same(v,2*math.sqrt(s*(1-s)))
    # Three admitted initial momenta and their shared entangled spectator. The
    # final internal mass stores n; tracing it does not change the recorded bit.
    ns=np.array([-1,0,1])
    unit=np.eye(3)
    initial=np.einsum("jn,na->ja",fourier[:,ns],unit)/math.sqrt(3)
    response=np.sqrt([.55,.9,.75])
    for k in range(7):
        energies=np.hypot(bare,ns)+k*omega
        masses=np.sqrt(energies**2-(ns+k)**2)
        same(np.hypot(masses,ns+k),energies)
        # k=0 is the empty, identity passage, which needs no offered energy.
        polar=np.ones(3) if k==0 else response
        def capture(state):
            amp=fourier[:,ns].conj().T@state
            return np.einsum("jn,na,n->jna",fourier[:,ns+k],amp,polar)
        direct=capture(initial)
        for steps in (4,8,12):
            moved=np.roll(initial,steps,axis=0)
            echoed=np.roll(capture(moved),-steps,axis=0)
            same(echoed,direct*np.exp(2j*np.pi*steps*k/nsite))
            success,character=read(direct,echoed)
            same(success,np.mean(polar**2))
            same(character,math.cos(2*np.pi*steps*k/nsite))
    # Always successful k=6 capture at two translated sites with a physically
    # retained local record. k=6 arrives with identical scalar energy in both.
    k=6; sectors=[]
    for seam in (1,2,3):
        direct=np.eye(3,dtype=complex)[:,0]
        other=np.eye(3,dtype=complex)[:,seam%3]*np.exp(1j*k*math.pi*seam/3)
        success,tagged=read(direct,other)
        same(success,1.)
        sectors.append(tagged)
    same(sectors,[0.,0.,1.])
    bath=json.loads((ARCHIVE/"1847/independent_results.json").read_bytes())[
        "angles_by_transition_probability"]
    low=bath["shared_1.0"]["bath_heat_over_gap"]
    mean=bath["fresh_1.0"]["bath_heat_over_gap"]
    high=2*mean-low
    same([low,high],[-.2,.5])
    meter=low+(high-low)*(1-np.array(sectors))/2
    inferred=(.2+meter[0]+meter[1]-meter[2])/1.05
    same(inferred,2/3)
    return {
        "single_mass_line_in_original_ring_each_k":by_k,
        "all_registered_k_nonzero_initial_integer_detuning_floor":
            min(row["minimum_absolute_detuning"] for row in by_k),
        "half_turn_adjacent_layers_one_rail_24_sites":nsite//2,
        "both_controlled_half_turns_layers":nsite,
        "post_only_visibility_upper_at_99pct_semicircle":round(v,10),
        "best_post_only_parity_success_under_plain_ramsey_at_99pct_semicircle":
            round((1+v)/2,10),
        "covariant_multiline_capture_probability_for_test_input":round(np.mean(response**2),10),
        "same_three_tags_k6_echo_character_at_pi_over_3_two_pi_over_3_and_pi":
            np.round(sectors,8).tolist(),
        "native_bath_reads_with_the_tags":np.round(meter,8).tolist(),
        "apparent_two_or_four_probability_k6":round(inferred,10),
        "actual_two_or_four_probability_k6":0
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=main()
    out=HERE/"independent_results.json"
    if args.check:
        if data!=json.loads(out.read_bytes()):
            raise SystemExit("1850 independent receipt differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("1850 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
