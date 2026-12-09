"""Recompute the first-order spin matrix elements and quasistatic Ramsey test."""
import argparse
import cmath
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def ladder(spin, m):
    return math.sqrt((spin-m)*(spin+m+1))


def family(spin, d, gain, voltage):
    levels = [-spin+i for i in range(int(2*spin)+1-d)]
    def coefficient(m):
        if d == 1:
            return abs((2*m+1)*ladder(spin,m))/2
        return ladder(spin,m)*ladder(spin,m+1)/4
    reference = coefficient(levels[-1])
    return [{"lower_m":m, "upper_m":m+d, "relative_Rabi_rate":coefficient(m)/reference,
             "phase_sign_from_IzIx":(0 if 2*m+1 == 0 else (1 if 2*m+1>0 else -1)) if d==1 else None,
             "flat_feed_rate_Hz":voltage*gain[0]*coefficient(m)/reference,
             "calibration_only_halfwidth_Hz":voltage*gain[1]*coefficient(m)/reference,
             "static_frequency_in_fQ_units":d*(m+d/2)}
            for m in levels]


def correlation_cost(r):
    k = r*r
    x = math.sqrt((9*k-25)/(k-4))
    c = 2*math.sqrt((k-4)*(9*k-25))/(6*k-20)
    assert 0 <= c < 1
    assert math.isclose((4*x*x+25-20*c*x)/(x*x+9-6*c*x),k,rel_tol=1e-10)
    return c,x


def triangle_probability(final_phase):
    state = [1+0j, 0j, 0j]
    for low, high, angle, phase in [(0,2,math.pi/2,0),(0,1,math.pi,0),
                                     (1,2,math.pi/2,final_phase)]:
        left, right = state[low], state[high]
        diagonal, transfer = math.cos(angle/2), -1j*math.sin(angle/2)
        state[low] = diagonal*left + transfer*cmath.exp(-1j*phase)*right
        state[high] = diagonal*right + transfer*cmath.exp(1j*phase)*left
    assert math.isclose(sum(abs(a)**2 for a in state),1)
    return abs(state[2])**2


def ramsey(first, second):
    t1,e1 = first
    t2,e2 = second
    def hz(t):
        return 1000/(math.sqrt(2)*math.pi*t)
    result = {}
    for k in (0,1,2):
        tlo,thi = t1-k*e1,t1+k*e1
        slo,shi = t2-k*e2,t2+k*e2
        r=tlo/shi
        c,x=correlation_cost(r)
        s1,s2 = hz(tlo),hz(shi)
        # Z-3Q = 6 Y2 - 11 Y1. At these ranges the difference stays positive.
        assert 6/shi > 11/tlo
        result[str(k)]={"predicted_second_ms":[tlo/2,thi*3/5],
                        "measured_second_ms":[slo,shi],
                        "smallest_measured_width_ratio":r,
                        "mirror_first_T2_ms_any_common_covariance":[
                            1/(6/slo+11/tlo),1/(6/shi-11/tlo)],
                        "minimum_abs_anticorrelation":c,"saturating_sigma_Z_over_Q":x,
                        "minimum_extra_independent_second_line_rms_Hz":math.sqrt(s2*s2-4*s1*s1)}
    c,x=correlation_cost(t1/t2)
    qscale=hz(t1)/math.sqrt(x*x+9-6*c*x)
    result["correlated_counterexample_Hz"]={"sigma_Z":x*qscale,"sigma_Q":qscale,"correlation":-c,
                                            "line1_RMS":hz(t1),"line2_RMS":hz(t2)}
    # If both noise sources remain unchanged, the opposite-sign quadrupole sensitivity
    # of the mirrored first-neighbour transition supplies a discriminatory readout.
    result["mirror_first_T2_ms_at_this_counterexample"]=1000/(
        math.sqrt(2)*math.pi*qscale*math.sqrt(x*x+9+6*c*x))
    return result


def compute(inputs):
    spin=inputs["spin"]
    orders=[family(spin,d,inputs[key],inputs["test_RF_peak_mV_by_order"][d-1])
            for d,key in [(1,"rf_gate_DFR_outer_neighbour_Hz_per_peak_mV"),
                          (2,"rf_gate_DFR_outer_second_neighbour_Hz_per_peak_mV")]]
    assert sum(row["flat_feed_rate_Hz"]>0 for row in orders[0])==6
    assert len(orders[1])==6 and all(row["flat_feed_rate_Hz"]>0 for row in orders[1])
    spectrum=inputs["quadrupole_adjacent_spacing_kHz_rounded"]/1000
    slope,err=inputs["published_scaled_slope_Hz_per_MHz_joint_fit"]
    high,low=inputs["field_comparison_T"]
    shift=2*inputs["gyromagnetic_magnitude_MHz_per_T"]*(low-high)
    fmag=orders[0][-1]["flat_feed_rate_Hz"]*ladder(spin,-.5)/ladder(spin,2.5)
    # pi/2 on a,c; pi on a,b; pi/2 on b,c.
    rates=[orders[1][-1]["flat_feed_rate_Hz"],orders[0][-2]["flat_feed_rate_Hz"],
           orders[0][-1]["flat_feed_rate_Hz"]]
    seq=[1000/(4*rates[0]),1000/(2*rates[1]),1000/(4*rates[2])]
    probabilities=[triangle_probability(phase) for phase in (math.pi/2,-math.pi/2)]
    assert abs(probabilities[0]-1)<1e-12 and probabilities[1]<1e-12
    return {"adjacent":orders[0],"second_neighbour":orders[1],
            "magnetic_dipole_centre_from_outer_Hz":fmag,
            "frequency_transfer":{"mirror_outer_splitting_MHz":10*spectrum,
              "scaled_rate_low_minus_high_frequency_Hz":-10*spectrum*slope,
              "scaled_rate_lowfield_minus_highfield_Hz":shift*slope,
              "lowfield_difference_MHz":shift,"quoted_slope_only_halfwidth_Hz":abs(shift)*err},
            "ramsey":ramsey(inputs["Ramsey_outer_neighbour_ms"],
                            inputs["Ramsey_outer_second_neighbour_ms"]),
            "proposed_phase_triangle":{"pulse_lengths_ms":seq,"total_drive_time_ms":sum(seq),
                                      "upper_state_prob_for_plus_minus_pi_over_2":probabilities}}


def round_tree(x):
    if isinstance(x,dict):
        return {k:round_tree(v) for k,v in x.items()}
    if isinstance(x,list):
        return [round_tree(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x,float) else x


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    inputs=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    output=round_tree(compute(inputs))
    path=ROOT/"results.json"
    if arg.parse_args().check:
        assert output==json.loads(path.read_text(encoding="utf-8"))
        print("3746: OK")
    else:
        path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
