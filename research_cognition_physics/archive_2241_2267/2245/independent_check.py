"""Recoil accounting and a source interchange with the actual two delivered charges."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def read(name):
    return json.loads((STAGE/name).read_bytes())


def gibbs_interval(top, ratio, lower, upper):
    weights = [ratio**k for k in range(top+1)]
    return sum(weights[lower:upper+1])/sum(weights)


def two_run_stocks():
    matter = read("../archive_2198_2240/2225/inputs.json")
    rotors = read("../archive_2198_2240/2227/inputs.json")
    levels = matter["matter_levels"]
    costs = {}
    for start_field in (-1,1):
        for word in ((0,1),(1,0)):
            field, rotor, work, heat = start_field,0,0,0
            peak = 0
            for role in word:
                charge = 1 if role==0 else -1
                end_field = field+charge
                new_rotor = rotor+rotors["recoil_steps_for_early_and_late"][role]
                state = "daughter" if role==0 else "parent"
                work += (levels["B_"+state]-levels["A_"+state]
                         + new_rotor**2-rotor**2+2*(end_field**2-field**2))
                peak=max(peak,work)
                place = "A" if role==0 else "B"
                heat += levels[place+"_parent"]-levels[place+"_daughter"]
                rotor,field = new_rotor,end_field
            assert (field,rotor,work,heat)==(start_field,1,9,14)
            costs[f"{start_field}/{word[0]}{word[1]}"] = peak
    receipts = {}
    for kick in (4,8):
        lower = max(max(costs.values()),9+kick)
        wprob = gibbs_interval(20,F(*matter["gibbs_ratio_work"]),lower,20)
        hprob = gibbs_interval(32,F(*matter["gibbs_ratio_radiation"]),0,18)
        receipts[str(kick)] = {"initial_work_min":lower, "after_work_at_initial_20":20-9-kick,
            "conditional_probability_work_and_receiver":float(wprob*hprob),
            "if_otherwise_ready_and_independent_P0_one_third_j0_one_half":float(wprob*hprob/6)}
    return {"peak_first_or_final_work_by_field_and_word":costs,"kicks_in_units_Delta":receipts}


def source_kernel(distance,radius):
    return F(1,(distance-radius)**2)+F(1,(distance+radius)**2)


def mass_and_field():
    # gamma, gamma*beta and beta are checked separately for both observed endpoints.
    gammas = (F(5,3),F(17,15))
    betas = (F(4,5),F(8,17))
    reduced = [g*b for g,b in zip(gammas,betas)]
    assert all(g**2-p**2==1 for g,p in zip(gammas,reduced))
    r = [(g-1)/p for g,p in zip(gammas,reduced)]
    momentum = F(4)/sum(r)
    masses = [momentum/p for p in reduced]
    assert masses==[4,10] and momentum==F(16,3)
    assert sum(m*(g-1) for m,g in zip(masses,gammas))==4
    # Equal masses, same charged arrivals, same initial rest sum, same clock and work.
    alternative = [7,7]
    dp = alternative[0]*reduced[0]-alternative[1]*reduced[1]
    outgoing = sum(m*g for m,g in zip(alternative,gammas))
    block_after = F(41)+sum(alternative)+4-outgoing
    assert (dp,block_after)==(F(28,5),F(197,5))
    assert block_after**2 - dp**2 == 39**2
    # Untuned eight-cell pulse on a separately prepared pair.
    total = 8+sum(masses)
    ep = (total**2+masses[0]**2-masses[1]**2)/(2*total)
    em = total-ep
    psq = ep**2-masses[0]**2
    assert psq==em**2-masses[1]**2==F(8064,121)
    for paid in range(1,12):
        energy = sum(masses)+paid
        sorted_observations = []
        for first,second in (masses,masses[::-1]):
            e_first = (energy**2+first**2-second**2)/(2*energy)
            e_second = energy-e_first
            p2 = e_first**2-first**2
            sorted_observations.append(sorted((p2/e_first**2,p2/e_second**2)))
        assert sorted_observations[0]==sorted_observations[1]
    geometry = [source_kernel(d,2)-source_kernel(d,1) for d in (4,6)]
    masses_at_x = [[4,10,10,4],[10,4,4,10]]
    positions = [-2,-1,1,2]
    assert all(sum(m)==28 and sum(q*x for q,x in zip(m,positions))==0 for m in masses_at_x)
    acceleration = []
    for d in (4,6):
        reads=[sum(F(q,(d-x)**2) for q,x in zip(m,positions)) for m in masses_at_x]
        acceleration.append(reads[0]-reads[1])
    assert acceleration == [-6*k for k in geometry]
    return {"beta_at_four":[str(x) for x in betas],"rest_energies_in_Delta":[int(x) for x in masses],
            "absolute_momentum_times_c_in_Delta":str(momentum),
            "unsigned_speed_stock_tests_invariant_under_sign_exchange":11,
            "equal_mass_counterexample":{"rest_energies":[7,7],"initial_fixture_rest_energy":41,
              "final_fixture_rest_energy":39,"final_fixture_total_energy":str(block_after),
              "fixture_opposite_momentum_times_c":str(dp)},
            "blind_eight_cell_signed_carrier_speed_magnitudes_over_c":[round(sqrt(float(psq))/float(e),10) for e in (ep,em)],
            "even_source_kernel_difference_at_4L_6L":[str(x) for x in geometry],
            "signed_source_readings_for_matched_rest_energies":[str(x) for x in acceleration],
            "blind_far_over_near_scale":str(geometry[1]/geometry[0])}


def inverse_error():
    # A conservative interval enclosure, with physical nuisance and velocity bounds.
    betas = [.8,8/17]
    err = .002
    def ratio(b):
        return b/(1+sqrt(1-b*b))
    def inverse(b):
        return sqrt(1-b*b)/b
    rsmin = [ratio(b-err) for b in betas]
    rsmax = [ratio(b+err) for b in betas]
    ranges = []
    for i,b in enumerate(betas):
        other = rsmax[1-i]
        lo = inverse(b+err)*(3.9-.1*other)/sum(rsmax)
        hi = inverse(b-err)*(4.1+.1*other)/sum(rsmin)
        ranges.append([lo,hi])
    assert ranges[0][0]<4<ranges[0][1]<ranges[1][0]<10<ranges[1][1]
    return {"epsilon_beta":err,"abs_unbooked_energy_up_to":.1,"abs_unseen_momentum_times_c_up_to":.1,
            "mass_enclosure_in_Delta":[[round(x,9) for x in interval] for interval in ranges]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result={"inventory":two_run_stocks(),"calibration_and_holdouts":mass_and_field(),"robustness":inverse_error()}
    payload=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes())!=json.loads(payload):
            raise ValueError("2245 independent reconstruction changed")
    else:
        path.write_bytes(payload)
    print("2245 independent",hashlib.sha256(payload).hexdigest()[:12])
