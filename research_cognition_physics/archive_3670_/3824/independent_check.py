"""Relational signed charge by a returned cut-flux-square echo on the original torus."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def loop_state(length,r,m):
    # Cut normal to x at x=0. The two paths wind along x in neighboring y rows.
    edges=[[[0 for _ in range(length)] for _ in range(length)] for _ in range(length)]
    for x in range(length):
        edges[x][0][0]+=r
        edges[x][1][0]+=m
    plane=sum(sum(row) for row in edges[0])
    total_square=sum(val*val for plane_x in edges for row in plane_x for val in row)
    return plane,total_square


def mix(x):
    return x[0]-x[1]+x[2]-x[3]


def calc():
    a=read(HERE/"independent_inputs.json")
    prev=read(HERE/a["old"])
    dev=read(HERE/a["gap_and_geometry"])
    length=dev["cells_per_axis"]
    assert length==6 and prev["straight_path"]==["x"]*length
    f=dev["f0_Hz"]
    h,kb=dev["Planck_Js"],dev["Boltzmann_J_per_K"]
    r=a["reference_winding"]
    tau=a["plateau_duration_s"]
    chi=a["clock_gap_slope_Hz_per_flux_squared"]
    rows={}
    for m in a["charges_in_qstar_units"]:
        changes=[(0,0),(r,0),(r,m),(0,m)]
        angles=[]
        max_err=0.
        for p in range(-9,10):
            for shift in (0.,.3719):
                initial=p+shift
                plus=[(initial+x+y)**2 for x,y in changes]
                minus=[(initial-x-y)**2 for x,y in changes]
                assert abs(mix(plus)-2*r*m)<2e-13
                assert abs(mix(minus)-2*r*m)<2e-13
                assert abs(sum(plus+minus)-8*initial**2-(4*r*r+4*m*m+4*r*m))<1e-12
                phase=2*math.pi*chi*tau*(mix(plus)+mix(minus))
                max_err=max(max_err,abs(cmath.exp(1j*phase)-cmath.exp(1j*8*math.pi*chi*tau*r*m)))
                angles.append(phase)
        assert max_err<1e-12
        cut=[loop_state(length,x,y)[0] for x,y in changes]
        esums=[loop_state(length,x,y)[1] for x,y in changes]
        assert cut==[x+y for x,y in changes]
        assert mix(esums)==0
        rows[str(m)]={"indexed_cut_flux_for_initial_zero":cut,"total_squared_link_flux_mixed_difference":mix(esums),
                      "uniform_squared_flux_mixed_difference":mix([p*p for p in cut]),"clock_echo_phase_rad":sum(angles)/len(angles)}
    zrows={}
    for z in a["impedances"]:
        gamma=f*z/(2*length)
        noise={}
        for temp in a["temperatures_K"]:
            # For a checkerboard-sign error along y on one x-cut, k_y=pi, k_z=0.
            # Only the xy transverse vector contributes, weight 6 * 4/(l_x+4).
            var=0.
            for kx in range(length):
                lx=4*math.sin(math.pi*kx/length)**2
                s=math.sqrt(lx+4)
                var+=6*(4/(lx+4))*s/(2*z)/math.tanh(h*f*s/(2*kb*temp))
            noise[str(temp)]=a["alternating_row_pickup_error"]*math.sqrt(var)
        zrows[str(z)]={"uniform_frequency_coefficient_Hz":gamma,"cross_energy_over_h_Hz_for_positive":2*gamma*r,
                       "equal_each_energy_read_halfwidth_Hz_strict_max_for_three_sign_classification":gamma/4,
                       "peak_toron_energy_over_h_Hz_at_registered_flux_bound":gamma*(a["initial_abs_cut_flux_bound"]+2)**2,
                       "rms_flux_contamination_for_registered_row_gain_error":noise}
    maxphase=8*math.pi*chi*tau
    duration_err=2*math.pi*chi*tau*a["interval_fractional_tolerance"]*8*(a["initial_abs_cut_flux_bound"]+2)**2
    gerr=a["common_clock_gain_fractional_tolerance"]
    eps=duration_err*(1+gerr)+maxphase*gerr
    assert eps<math.pi/4
    shots=math.ceil(2*math.log(2/.05)/((math.cos(eps)-math.sin(eps))/2)**2)
    return {"qstar_in_positive_e_units":2,"sign_results":rows,"impedance_results":zrows,
            "clock":{"plateau_time_in_one_mirrored_pair_ns":8*tau*1e9,"distinct_windings":8,"clock_signal_one_unit_rad":maxphase,
                     "nonuniform_duration_phase_halfwidth_rad":duration_err,"gain_and_duration_phase_halfwidth_rad":eps,
                     "Y_for_positive_min":math.cos(eps),"Y_for_neutral_max_absolute":math.sin(eps),
                     "single_setting_shots_sufficient_5pct_under_independent_perfect_binary_read":shots,
                     "remaining_mean_time_per_individual_link_ns_if_200ns_window":(a["illustrative_total_window_s"]-8*tau)/(8*length)*1e9}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=calc()
    if args.check:
        assert same(out,read(HERE/"independent_results.json"))
        print("3824 cut energy, transverse leakage and mirrored conditional phase reproduced")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
