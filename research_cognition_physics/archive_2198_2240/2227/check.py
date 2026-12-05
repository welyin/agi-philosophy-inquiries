"""Replay paid rotor recoils on the two descendants of the archived birth operation."""
import argparse
from collections import defaultdict
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
THERMAL = json.loads((HERE / CFG["thermal_and_matter"]).read_bytes())
KICKS = CFG["recoil_steps_for_early_and_late"]
LEVEL = THERMAL["matter_levels"]
PAY = (LEVEL["B_daughter"]-LEVEL["A_daughter"],LEVEL["B_parent"]-LEVEL["A_parent"])
EMIT = (LEVEL["A_parent"]-LEVEL["A_daughter"],LEVEL["B_parent"]-LEVEL["B_daughter"])


def source_digits():
    spec = spec_from_file_location("birth_reference", HERE / CFG["birth_code"])
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    birth = module.birth_encoder()
    digits = []
    for parent in range(2):
        column = birth[:,parent]
        code = int(np.argmax(abs(column)))
        assert np.allclose(column, np.eye(4)[:,code], rtol=0, atol=2e-14)
        digits.append(divmod(code,2))
    return digits


DIGITS = source_digits()


def word(depth, root):
    letters = [root]
    for _ in range(depth):
        letters = [child for i in letters for child in DIGITS[i]]
    return letters


def history(letters, initial_j, degree):
    j, cumulative, max_debit, max_credit, phase_sum = initial_j, 0, 0, 0, 0
    for s in letters:
        after = j + KICKS[s]
        debit = PAY[s] + after**2-j**2
        cumulative += debit
        max_debit = max(cumulative,max_debit)
        max_credit = max(-cumulative,max_credit)
        j = after
        phase_sum += j**degree
    return cumulative, max_debit, max_credit, sum(EMIT[s] for s in letters), j, phase_sum


def trace_steps(letters, initial_j, stock, receiver, loan):
    j, w, r = initial_j, stock, receiver
    for s in letters:
        m = LEVEL["A_parent"]
        before = j*j + w + r + m
        for operation in THERMAL["routes"][str(s)]:
            if operation.startswith("pay"):
                after = j+KICKS[s]
                trial = w-PAY[s]-(after*after-j*j)
                if not -loan <= trial <= THERMAL["work_top"]:
                    return None
                w,j,m = trial,after,m+PAY[s]
            else:
                if r+EMIT[s] > THERMAL["radiation_top"]:
                    return None
                r,m = r+EMIT[s],m-EMIT[s]
            assert m+w+r+j*j == before
        assert m == LEVEL["B_daughter"]
    return (j,w,r) if w >= 0 else None


def probability(top, ratio):
    raw = [Fraction(*ratio)**i for i in range(top+1)]
    return [float(w/sum(raw)) for w in raw]


def full_source(depth, loan, phase_coefficient, degree=2):
    pw = probability(THERMAL["work_top"],THERMAL["gibbs_ratio_work"])
    pr = probability(THERMAL["radiation_top"],THERMAL["gibbs_ratio_radiation"])
    delivered = common = unilateral = 0
    coherence_by_page = defaultdict(complex)
    pair = [word(depth,root) for root in (0,1)]
    for j,weight in CFG["initial_rotor_weights"]:
        a,b = [history(letters,j,degree) for letters in pair]
        assert (a[0],a[3],a[4]) == (b[0],b[3],b[4])
        for n, pn in enumerate(pw):
            for r, rs in enumerate(pr):
                prob = pn * rs * weight / 4
                end = [trace_steps(letters,j,n,r,loan) for letters in pair]
                ok = [e is not None for e in end]
                for valid, h in zip(ok,(a,b)):
                    assert valid == (n+loan>=h[1] and n>=h[0] and n+h[2]<=len(pw)-1
                                     and r+h[3]<=len(pr)-1)
                delivered += prob*sum(ok)/2
                if ok[0] and ok[1]:
                    assert end[0] == end[1]
                    common += prob
                    _,work_page,radiation_page = end[0]
                    coherence_by_page[work_page,radiation_page] += prob*np.exp(-1j*phase_coefficient*(a[5]-b[5]))
                elif any(ok):
                    unilateral += prob
    raw = sum(coherence_by_page.values())
    return {"delivered":round(delivered,10), "both_routes_eligible":round(common,10),
            "one_route_eligible":round(unilateral,10),
            "delivered_and_Bell_one_calibrated_phase":round((delivered+abs(raw))/2,10),
            "delivered_and_Bell_optimal_phase_given_final_accounts":round((delivered+sum(map(abs,coherence_by_page.values())))/2,10)}


def differential_polynomial(depth,j,power):
    # The shift of the second half is fixed by the actual equal numbers of the two letters.
    function = lambda pos: (pos+KICKS[0])**power - (pos+KICKS[1])**power
    for level in range(depth-1):
        shift = sum(KICKS)*(2**level)
        old = function
        function = lambda pos, earlier=old, distance=shift: earlier(pos)-earlier(pos+distance)
    return function(j)


def propagation_clock(length):
    # Use noncommuting unit-modulus links; dressing a bare chain must preserve its spectrum.
    x = np.array([[0,1],[1,0]],dtype=complex)
    z = np.diag([1.,-1.])
    dressed = np.zeros((2*(length+1),)*2,complex)
    gate_product = np.eye(2,dtype=complex)
    for t in range(length):
        angle = (t+1)/5
        g = np.cos(angle)*np.eye(2)-1j*np.sin(angle)*(x if t%2 else z)
        hop = .5*sqrt((t+1)*(length-t))*g
        start = 2*t
        dressed[start+2:start+4,start:start+2] = hop
        dressed[start:start+2,start+2:start+4] = hop.conj().T
        gate_product = g @ gate_product
    eig, vec = np.linalg.eigh(dressed)
    final = (vec*np.exp(-1j*eig*pi)) @ vec.conj().T
    assert np.allclose(final[-2:,:2],(-1j)**length*gate_product,atol=1e-13)
    assert np.allclose(final[:-2,:2],0,atol=1e-13)


def angular_calibration():
    phases = [pi*Fraction(*d) for d in CFG["angular_probe_offsets_in_units_of_pi"]]
    candidates = range(CFG["registered_single_transfer_range"][0],CFG["registered_single_transfer_range"][1]+1)
    measured = []
    # Build each paid pair from its actual allowed endpoints. Diagonal position-shift
    # generators act on the two different mechanical states, not on a logical label.
    for s in range(2):
        j,w = 1,17
        jp = j+KICKS[s]
        wp = w-PAY[s]-(jp**2-j**2)
        energies = [LEVEL["A_parent"] if s==1 else LEVEL["A_daughter"],
                    LEVEL["B_parent"] if s==1 else LEVEL["B_daughter"]]
        assert j*j+w+energies[0] == jp*jp+wp+energies[1]
        u = np.array([[0.,1.],[1.,0.]])
        state = np.array([1.,0.])
        signals = []
        for delta in phases:
            rot = np.diag(np.exp(1j*delta*np.array([j,jp])))
            signals.append(np.vdot(u@state,rot@u@rot.conj().T@state))
        fits = [k for k in candidates if np.allclose(signals,np.exp(1j*k*np.array(phases)))]
        assert fits == [KICKS[s]]
        measured.append([round(signals[0].real,8),round(signals[0].imag,8)])
    return measured


def inventory_phase_check():
    """Hold energy and both shallow marginal fringes fixed, while varying their pairing."""
    def single_phase(j,r,which):
        if j == 2 and 6 <= r <= 9:
            return (r-6)//2
        if j == 3 and 20 <= r <= 23:
            return (r-20)//2 if which=="same" else (r-20)%2
        return 0

    def fringe(depth,state,which):
        phases,ends = [],[]
        for root in (0,1):
            current,sign = state,1
            for s in word(depth,root):
                current = trace_steps([s],*current,loan=0)
                assert current is not None
                j,_,r = current
                sign *= (-1)**single_phase(j,r,which)
            phases.append(sign)
            ends.append(current)
        assert ends[0] == ends[1]
        return phases[0]*phases[1], ends[0]

    results = {}
    for arrangement in ("same","crossed"):
        first,second,held = [],[],[]
        for r0 in range(4):
            start = (0,20,r0)
            a,mid = fringe(1,start,arrangement)
            b,end = fringe(1,mid,arrangement)
            c,actual_end = fringe(2,start,arrangement)
            assert end == actual_end and c == a*b
            first.append(a)
            second.append(b)
            held.append(c)
        results[arrangement] = [sum(vals)/4 for vals in (first,second,held)]
    assert results == {"same":[0,0,1],"crossed":[0,0,0]}
    return results


def run():
    propagation_clock(CFG["example_clock_links"])
    contrast = {}
    for d in range(1,6):
        for power in range(1,7):
            values = []
            for j in range(-4,5):
                h = [history(word(d,b),j,power) for b in (0,1)]
                observed = h[0][5]-h[1][5]
                assert observed == differential_polynomial(d,j,power)
                values.append(observed)
            assert (len(set(values))==1) == (power<=d)
            assert (not any(values)) == (power<d)
        if d<=3:
            contrast[str(d)] = {str(p):[differential_polynomial(d,j,p) for j in (-1,0,1)]
                                for p in (2,3)}
    kappa = float(Fraction(*CFG["quadratic_phase_in_units_of_pi"]))*pi
    source = {}
    for d in (1,2):
        for loan in (0,1):
            for name,f in (("synchronous",0),("differential",kappa)):
                source[f"depth{d}_reserve{loan}_{name}"] = full_source(d,loan,f)
    assert source["depth1_reserve0_synchronous"]["one_route_eligible"] > 0
    assert source["depth1_reserve1_synchronous"]["one_route_eligible"] == 0
    for timing in ("synchronous","differential"):
        point = source[f"depth2_reserve0_{timing}"]
        assert point["delivered"] == point["delivered_and_Bell_one_calibrated_phase"]
    return {"positive_angle_complex_fringes_as_real_imag":angular_calibration(),
            "two_separately_averaged_shallow_fringes_and_deep_holdout":inventory_phase_check(),
            "relative_dwell_sums_at_three_initial_momenta":contrast,
            "terminal_clock_probability_at_registered_time":1,
            "full_source_end_measurements":source}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    out = run()
    if args.check:
        assert out == json.loads((HERE / "results.json").read_bytes())
        print("2227 verified paid rotation response, inherited recoil echo, public receipts and source denominators.")
    else:
        print(json.dumps(out,indent=2))
