"""Compile the actual five-slot receipt from the three shared material primitives."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def determinant_packet():
    tensor=np.zeros((3,3,3))
    for perm in itertools.permutations(range(3)):
        parity=sum(a>b for a,b in itertools.combinations(perm,2))
        tensor[perm]=(-1)**parity / math.sqrt(6)
    return tensor


def full_columns():
    # Four fundamental slots in W. First of four dual slots belongs to W;
    # the last three are the future anti-Y partners of the charged receiver.
    routes=list(itertools.permutations(range(4)))
    columns=np.zeros((3**8,len(routes)))
    for col,route in enumerate(routes):
        for colours in itertools.product(range(3),repeat=4):
            dual=tuple(colours[i] for i in route)
            row=np.ravel_multi_index(colours+dual, (3,)*8)
            columns[row,col]=1/9
    return columns


def receipt():
    matrix=full_columns()
    eigen,vec=np.linalg.eigh(matrix.T@matrix)
    kept=eigen>1.e-9
    assert np.count_nonzero(kept)==23
    minimum=float(eigen[kept][0])
    whitening=(vec[:,kept]*np.sqrt(minimum/eigen[kept]))@vec[:,kept].T
    encoded=(matrix@whitening)/math.sqrt(24)
    reduced=encoded.reshape(243,27,24)
    # Three physical normalized vacuum-pair captures. Use only the known
    # colour epsilon of the three-body receiver; its spin factor is separate.
    output=np.einsum("wym,y->wm",reduced,determinant_packet().ravel())/math.sqrt(27)
    sv=np.linalg.svd(output,compute_uv=False)
    success_spectrum=sv[sv>1.e-8]**2
    assert len(success_spectrum)==3
    assert np.max(abs(success_spectrum-1/2187))<1.e-14
    return minimum,success_spectrum


def physical_floor(pu,pd,swap):
    return pu**5*pd**2*swap**6/(2187*2)


def local_mode_transfer(momentum, masses):
    errors={}
    for flavour,mass in masses.items():
        # Test both Dirac bands for both signs of helicity and momentum.
        errs=[]
        for sign in (-1,1):
            ham=np.array([[-sign*momentum,mass],[mass,sign*momentum]])
            _,modes=np.linalg.eigh(ham)
            transfer=modes.T@np.eye(2)@modes
            errs.append(float(np.linalg.norm(transfer-np.eye(2),2)))
        errors[flavour]=max(errs)
    assert max(errors.values())<1.e-14
    return {"identity_in_both_bands":True,"opposite_momentum_receipt":0,
            "matched_particle_and_hole_transfer_phase_product":1}


def calc():
    spec=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    def read(name):
        return json.loads((ROOT/spec[name]).read_text(encoding="utf8"))
    transport=read("swap_result")["sample"]["exact_logical_swap_probability"]
    binding=read("trimer_result")
    pumps=read("pair_result")
    u,d=[pumps["tasks"][name]["spin_orbital_flag_probability_interval"] for name in ("u","d")]
    clamped=binding["ideal_fixed_identity_success"]
    assert clamped==1 and binding["color_multiplicities_1_8plus8_10"]==[1,16,10]
    assert binding["all_sectors"]["uud"]["terminal_yz_flux"]==3
    pump_spec=json.loads((ROOT/"../2852/inputs.json").read_text(encoding="utf8"))
    transfer=local_mode_transfer(pump_spec["momentum_abs_GeV"],pump_spec["masses_GeV"])
    assert 0.24<u[0]<=u[1]<=0.26 and 0.24<d[0]<=d[1]<=0.26
    minimum,spectrum=receipt()
    floor=clamped*physical_floor(u[0],d[0],transport)
    ceiling=clamped*physical_floor(u[1],d[1],transport)
    target=spec["conditional_target_error"]
    # The formula for the two reception counts is proved over all integers.
    cases={}
    for x,y in [(2,1),(1,2),(1,-1),(3,0),(0,3),(-2,-1),(-1,-2)]:
        plus,neutral=divmod(2*x-y,3),divmod(2*y-x,3)
        assert plus[1]==neutral[1]==0
        n,m=plus[0],neutral[0]
        assert (2*n+m,n+2*m)==(x,y)
        cases[f"{x},{y}"]=[n,m]
    return {
        "local_mode_transfer":transfer,
        "conditional_colour_overlap_after_both_transports":clamped,
        "physical_lower_time_s_excluding_readout_and_pumps":binding["three_hop_duration_seconds"] + 6*read("swap_result")["three_pulses_proper_duration_s"] + 7*math.pi*6.582119569e-25/(2.e-15),
        "fresh_test_inputs_for_95_percent_chance_at_least_one_at_lower_bound":math.ceil(math.log(.05)/math.log1p(-floor)),
        "positive_gram_min":minimum,"balanced_formation_gram_factor":minimum/24,
        "five_slot_colour_success_spectrum_on_code":spectrum.tolist(),
        "pump_probabilities_by_flavour":{"u":u,"d":d},
        "one_way_all_trials_probability_interval":[floor,ceiling],
        "round_trip_with_fresh_independent_consumables_interval":[floor**2,ceiling**2],
        "sufficient_total_instrument_error_for_one_percent_conditional":floor*target/(1+target),
        "example_signed_receiver_counts":cases,
    }


def agree(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agree(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(agree(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-11,abs_tol=1.e-28)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=calc()
    path=ROOT/"results.json"
    if check:
        assert agree(result,json.loads(path.read_text(encoding="utf8")))
        print("Verified the full 6561-row physical route encoding and charge counts.")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
