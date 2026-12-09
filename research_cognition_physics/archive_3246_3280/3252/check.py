"""Two-site exchange clocks: use occupation to predict the response to a real barrier."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"inputs.json").read_bytes())


def fock_model(tunnel, onsite):
    # Ordering L-up,L-down,R-up,R-down; exactly one up and one down.
    states = [3, 6, 9, 12]
    double = np.array([1., 0., 0., 1.])
    h = np.diag(onsite*double)
    for col, bits in enumerate(states):
        for i,j in ((0,2),(2,0),(1,3),(3,1)):
            if not bits & (1<<j) or bits & (1<<i):
                continue
            cleared = bits ^ (1<<j)
            sign = (-1)**((bits & ((1<<j)-1)).bit_count() + (cleared & ((1<<i)-1)).bit_count())
            h[states.index(cleared^(1<<i)), col] -= tunnel*sign
    assert np.allclose(h,h.T)
    e,v=np.linalg.eigh(h)
    return e[1]-e[0], double @ abs(v[:,0])**2


def calculation():
    low,high=C["noninteracting_tunnel_calibrations_Hz"]
    a,b=C["matched_onsite_setpoints_Hz"]
    ratio=high/low
    results={}
    all_gaps=[]
    for name,onsite in (("A",a),("B",b)):
        gaps,doubles=map(np.array,zip(*(fock_model(t,onsite) for t in [low,high])))
        direct=np.array([8*t**2/(np.hypot(onsite,4*t)+onsite) for t in (low,high)])
        np.testing.assert_allclose(gaps,direct)
        # Integrate the independent occupation observable over barrier settings.
        nodes,weights=np.polynomial.legendre.leggauss(24)
        u=(nodes+1)*np.log(ratio)/2
        occ=[fock_model(low*np.exp(x),onsite)[1] for x in u]
        via_occupation=np.exp(np.log(ratio) * (weights @ (1-np.array(occ))))
        np.testing.assert_allclose(via_occupation,gaps[1]/gaps[0])
        results[name]={"gaps_Hz":gaps.tolist(),"double_occupancies":doubles.tolist(),
                       "rate_multiplier":via_occupation,"change_in_triplet_minus_singlet_work_over_h_Hz":gaps[1]-gaps[0],
                       "log_tunnel_sensitivities":(2*(1-doubles)).tolist()}
        all_gaps.append(gaps)
    occupation_log_variance_times_trials = 0.
    for record in results.values():
        d0,d1 = record["double_occupancies"]
        endpoint_multiplier = ratio * np.sqrt(d1*(1-d0)/(d0*(1-d1)))
        np.testing.assert_allclose(endpoint_multiplier, record["rate_multiplier"])
        occupation_log_variance_times_trials += 0.25 * (1/(d0*(1-d0)) + 1/(d1*(1-d1)))
    ga,gb=all_gaps
    inferred_b=ga[1]/ga[0]*gb[0]
    diff=inferred_b-gb[1]
    # The input beta expansion is a bound over the entire barrier interval.
    cap=C["separate_strong_repulsion_max_t_over_U"]
    max_double=(1-1/np.hypot(1.,4*cap))/2
    results["common_clock_test"]={"single_particle_multiplier":ratio,
            "strong_repulsion_leading_multiplier":ratio**2,
            "clock_B_inferred_from_A_Hz":inferred_b,"prediction_minus_B_Hz":diff,
            "independent_ideal_Ramsey_half_period_s":0.5/abs(diff),
            "relative_change_A_over_B":ga[1]/ga[0]*gb[0]/gb[1],
            "uniform_bound_for_separate_strong_regime_relative_to_leading":[ratio**(-2*max_double),1.]}
    cross_log_ratio = np.log(ga[1]/ga[0]) - np.log(gb[1]/gb[0])
    results["common_clock_test"]["ideal_independent_shots_each_for_two_widths"] = int(
        np.ceil(4*occupation_log_variance_times_trials/cross_log_ratio**2))
    widths=C["reported_tunnel_widths_Hz"]
    residuals=[]
    for old in (low-widths[0],low+widths[0]):
        for new in (high-widths[1],high+widths[1]):
            ratios = [fock_model(new,u)[0]/fock_model(old,u)[0] for u in (a,b)]
            residuals.append((ratios[0]-ratios[1])*fock_model(old,b)[0])
    results["common_clock_test"]["four_common_tunnel_calibration_corners_residual_range_Hz"]=[
        min(residuals),max(residuals)]
    return results


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    obj=calculation()
    dest=HERE/"results.json"
    if parser.parse_args().check:compare(obj,json.loads(dest.read_bytes()))
    else:dest.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    print("3252: two fermion sectors, double-occupation integral and cross-clock holdout verified")
