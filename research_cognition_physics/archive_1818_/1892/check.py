"""Finite recoil and internal-clock audits on the same thermally identified carrier."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def energy(m, p, b=1.):
    return math.sqrt(m*m+b*p*p)


def gap(m, delta, p, b):
    return delta*(2*m+delta)/(energy(m+delta,p,b)+energy(m,p,b))


def infer(p1, p2, k1, k2):
    b = (k2-k1)/(p2*p2/k2-p1*p1/k1)
    return b, (b*p1*p1/k1-k1)/2


def overlap(phase):
    amp = cmath.exp(-1j*phase)
    return [amp.real, amp.imag]


def outer(train, works, ew, ep):
    p1,p2 = train
    k1,k2 = works
    den_lo = (p2-ep)**2/(k2+ew)-(p1+ep)**2/(k1-ew)
    den_hi = (p2+ep)**2/(k2-ew)-(p1-ep)**2/(k1+ew)
    assert den_lo > 0 and k2-k1 > 2*ew
    b_lo, b_hi = (k2-k1-2*ew)/den_hi, (k2-k1+2*ew)/den_lo
    m_lo = (b_lo*(p1-ep)**2/(k1+ew)-k1-ew)/2
    m_hi = (b_hi*(p1+ep)**2/(k1-ew)-k1+ew)/2
    return [b_lo,b_hi],[m_lo,m_hi]


def run():
    c = read("inputs.json")
    therm = read(c["qualified_heat_delivery"])
    delta = read(c["rest_gap"])["equation_of_state"]["gap"]
    m = c["complete_carrier_low_rest_energy_benchmark_in_KG"]
    b = c["candidate_squared_speed_in_lab_units"]
    mr = c["reaction_body_rest_energy"]
    t = c["hold_time_in_hbar_over_KG"]
    p1,p2,p = c["laboratory_momenta_in_KG_over_c"]
    ep = c["momentum_calibration_absolute_error"]
    ed = c["rest_gap_absolute_error"]
    works = [energy(m,q,b)-m for q in (p1,p2)]
    fit_b,fit_m = infer(p1,p2,*works)
    assert abs(fit_m-m)+abs(fit_b-b) < 1e-12
    bs,ms = outer([p1,p2],works,c["two_training_kick_work_absolute_error"],ep)
    pred = [gap(ms[0],delta-ed,p+ep,bs[1]),gap(ms[1],delta+ed,p-ep,bs[0])]
    predicted = gap(fit_m,delta,p,fit_b)
    ef = [energy(mi,p,b) for mi in [m,m+delta]]
    v = [b*p/e for e in ef]
    recoil_work = energy(mr,p)-mr
    debits = [ef[0]-m+recoil_work, ef[1]-m-delta+recoil_work]
    assert abs((predicted-delta)-(debits[1]-debits[0])) < 1e-13
    gl = 1/math.sqrt(1-v[0]*v[0]/b)
    common_v_p = [p,gl*(m+delta)*v[0]/b]
    comov = delta/gl
    assert abs((gl*delta-v[0]*(common_v_p[1]-p))-comov) < 1e-12
    # Check the three signed shifts with nonzero target and reaction momentum.
    packet = c["initial_packet_residual_momentum_bound"]
    checks = []
    for k in (-packet, 0., packet):
        r = .006
        for mass in (m,m+delta):
            baseline = energy(mass,k,b)+energy(mr,r)
            d1 = energy(mass,k+p,b)+energy(mr,r-p)-baseline
            d2 = energy(mass,k-p,b)+energy(mr,r+p)-baseline
            shifts = [d1,d2-d1,-d2]
            phase_from_kicks = sum(w*tau for w,tau in zip(shifts,(0,t/2,t)))
            expected = -(d1+d2)*t/2
            assert abs(sum(shifts)) < 1e-12 and abs(phase_from_kicks-expected)<1e-10
            checks.append(abs(phase_from_kicks-expected))
    # Equal recoil-free wavepacket support in the two clock blocks. The shared recoil phase cancels.
    kin_err = .5*t*bs[1]*packet**2*(1/ms[0]+1/(ms[0]+delta-ed))
    max_fit_err = t*max(predicted-pred[0],pred[1]-predicted)
    total_phase_error = kin_err+max_fit_err+c["other_phase_error_rad"]
    # Independent competing dispersion: exactly flat at rest and two training momenta.
    anchors = [0.,p1,p2]
    a = math.pi/8
    fs = lambda q: math.prod((math.cos(a*q)-math.cos(a*z))**2 for z in anchors)
    shape = lambda q: fs(q)/fs(p)
    for z in anchors:
        assert shape(z)==0 and abs(shape(z+1e-5)-shape(z-1e-5)) < 1e-10
    alpha = c["finite_range_competitor_holdout_energy"]
    assert alpha*t > 2*total_phase_error
    # On the narrow third packet prove a competitor correction uniformly by interval arithmetic.
    zrange = sorted([math.cos(a*(p-packet-ep)), math.cos(a*(p+packet+ep))])
    factors = [[min(abs(zr-math.cos(a*z)) for zr in zrange),max(abs(zr-math.cos(a*z)) for zr in zrange)] for z in anchors]
    assert all(not zrange[0] <= math.cos(a*z) <= zrange[1] for z in anchors)
    corr = [alpha*math.prod(row[i]**2 for row in factors)/fs(p) for i in (0,1)]
    assert corr[0]*t>2*total_phase_error and corr[1]*t<math.pi
    return {"eligibility_per_ready_trial":therm["delivery_prob_forward_reverse_any"],
            "low_block_training_work_after_recoil_subtraction":works,
            "inferred_squared_speed_and_rest_energy":[fit_b,fit_m],
            "training_boxes_squared_speed_and_rest_energy":[bs,ms],
            "third_equal_momentum_clock_gap":predicted,"third_gap_range":pred,
            "third_complete_carrier_energies_and_velocities":[ef,v],
            "midpoint_centroid_offsets_for_each_spectral_line":[vi*t/2 for vi in v],
            "third_reaction_energy_increase":recoil_work,"third_battery_withdrawals":debits,
            "equal_velocity_comparison_momenta":common_v_p,"equal_velocity_clock_gap":comov,
            "timed_reference_internal_Ramsey_Re_Im":overlap(t*predicted),
            "bare_reversible_store_internal_Ramsey_Re_Im":overlap(t*delta),
            "common_velocity_local_phase_Re_Im":overlap(t*comov),
            "phase_error_fit_packet_and_total":[max_fit_err,kin_err,total_phase_error],
            "competitor_extra_phase_center":t*alpha,"competitor_extra_phase_over_whole_packet":[q*t for q in corr],
            "competitor_clock_Re_Im":overlap(t*(predicted+alpha)),
            "work_store_joint_shift_max_residual":max(checks),
            "maximum_midflight_stationary_vs_shifted_work_wavepacket_isometry_error":
                math.sqrt(2/c["energy_bank_coherent_width_in_ladder_steps"]),
            "maximum_distance_between_two_distinct_one_axis_work_withdrawals":
                math.sqrt(2*(1-(1-1/c["energy_bank_coherent_width_in_ladder_steps"])**2))}


def tidy(x):
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, float):
        return 0. if abs(x)<1e-10 else float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    if args.check:
        assert result==read("results.json"),"Results changed"
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("1892",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
