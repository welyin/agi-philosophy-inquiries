"""2309. Replay individual paid legs, compare matched material states and probe geometry."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def energy(state, levels):
    j,w,r,m = state
    return j*j+w+r+levels[m]


def operate(state, role, inverse, stocks, kicks):
    levels = stocks["matter_levels"]
    w_top = stocks["work_top"]
    r_top = stocks["radiation_top"]
    trace = [state]
    for name in (reversed(stocks["routes"][str(role)]) if inverse
                 else stocks["routes"][str(role)]):
        j,w,r,m = trace[-1]
        if name.startswith("pay"):
            left,right = ("A_daughter","B_daughter") if role == 0 else ("A_parent","B_parent")
            orig,dest = (right,left) if inverse else (left,right)
            assert orig==m
            jj = j + (-1 if inverse else 1)*kicks[role]
            result = (jj, w+levels[orig]-levels[dest]+j*j-jj*jj, r, dest)
        else:
            left,right = ("A_parent","A_daughter") if role==0 else ("B_parent","B_daughter")
            orig,dest = (right,left) if inverse else (left,right)
            assert orig==m
            result = (j,w,r+levels[orig]-levels[dest],dest)
        if not (0<=result[1]<=w_top and 0<=result[2]<=r_top):
            return trace,False
        assert energy(trace[-1],levels)==energy(result,levels)
        trace.append(result)
    return trace,True


def trajectory(start, inverse_role, stocks, kicks):
    first,ok = operate(start,inverse_role,True,stocks,kicks)
    assert ok
    second,success = operate(first[-1],1-inverse_role,False,stocks,kicks)
    steps = first + second[1:]
    if not success:
        # The registered refusal protocol reverses exactly the executed substeps.
        # These are reversible edges; none of the attempted out-of-window states exists.
        steps += list(reversed(steps[:-1]))
        assert steps[-1]==start
    return {"start":start, "paid_mid":first[-1], "success":success,
            "final_after_rejection_or_commit":steps[-1], "full_material_trace":steps}


def kernel(r,b):
    return 2*r/(r*r-b*b)**2


def direct_kernel(r,b):
    plus_accel = (.5/(r-b)**2-.5/(r+b)**2)
    minus_accel = -plus_accel
    return (plus_accel-minus_accel)/(2*b)


def field(coeff,radii,b):
    return sum(c*kernel(r,b) for c,r in zip(coeff,radii))


def window(coeff,radii,b,err):
    # k(r,b) decreases with r and increases with b for r>b>0.
    lo,hi = 0.,0.
    for c,r in zip(coeff,radii):
        low = kernel(r+err,b-err)
        high = kernel(r-err,b+err)
        lo += min(c*low,c*high)
        hi += max(c*low,c*high)
    return [lo,hi]


def gibbs(index,top,ratio):
    return ratio**index*(1-ratio)/(1-ratio**(top+1))


def calc(cfg):
    stocks = read(cfg["stock_model"])
    histories = read(cfg["joint_records"])["old_final_joint_by_shell"]
    calorimeter = read(cfg["old_calorimeter"])
    previous_geom = read(cfg["older_geometry"])
    prep = cfg["prior_preparation"]
    n1,r1 = cfg["calibration"]["old_w"],cfg["calibration"]["old_r"]
    n2,r2 = cfg["holdout"]["old_w"],cfg["holdout"]["old_r"]
    gap = calorimeter["gap_steps"]
    kin = prep["role_kicks"]
    ready_j = (0,n1-11,r1+14,"B_daughter")
    ready_n = (1,n2-9,r2+14,"B_daughter")
    pos = trajectory(ready_j,1,stocks,kin)
    neg = trajectory(ready_j,0,stocks,kin)
    target = trajectory(ready_n,0,stocks,kin)
    assert not pos["success"] and not neg["success"] and target["success"]
    source0 = pos["paid_mid"][:3]
    source1 = neg["paid_mid"][:3]
    assert source0==target["start"][:3] and source1==target["final_after_rejection_or_commit"][:3]
    assert pos["paid_mid"][3]==neg["paid_mid"][3]=="A_parent"
    assert target["start"][3]==target["final_after_rejection_or_commit"][3]=="B_daughter"
    delta = [source1[0]**2-source0[0]**2,source1[1]-source0[1],source1[2]-source0[2]]
    assert delta==[3,-5,2]
    top = stocks["radiation_top"]
    active = ((top+1)//(2*gap))*(2*gap)
    ratio = stocks["gibbs_ratio_work"][0]/stocks["gibbs_ratio_work"][1]
    rad_ratio = stocks["gibbs_ratio_radiation"][0]/stocks["gibbs_ratio_radiation"][1]
    active_mass = sum(gibbs(i,top,rad_ratio) for i in range(active))
    slots = []
    for ell in range(active):
        if ell%(2*gap)<gap:
            slots.append((ell,ell+gap))
    preparation = prep["initial_rotor_probability"]*prep["ready_singlet_fraction"][0]/prep["ready_singlet_fraction"][1]
    assignment = prep["three_random_settings"][0]/prep["three_random_settings"][1]
    opportunity = {}
    for key,n,r,sign,end,member in [("each_of_two_calibrations",n1,r1,1,1,0),
                                      ("future_completion",n2,r2,-1,0,1)]:
        heat_group = sum(gibbs(pair[member],top,rad_ratio) for pair in slots)
        source = preparation*gibbs(n,stocks["work_top"],ratio)*gibbs(r,top,rad_ratio)*heat_group
        counts = histories[f"{sign},{end},{prep['receipt']}"]
        opportunity[key] = {
            "thermal_group_given_active":heat_group/active_mass,
            "source_and_specified_source_stocks_unassigned":source,
            "given_matched_thermal_group_and_source_stocks":counts["success"],
            "whole_root_and_arm_and_registered_history":assignment*source*counts["success"],
            "and_original_Bell_if_source_read_adds_no_disturbance":assignment*source*counts["success_and_old_Bell"],
            "weights_over_actual_final_heat_levels":[gibbs(pair[member],top,rad_ratio)/heat_group for pair in slots]
        }
    lists = [entry["weights_over_actual_final_heat_levels"] for entry in opportunity.values()]
    assert max(abs(a-b) for a,b in zip(*lists)) < 1e-15
    geo = cfg["geometry"]
    rm,rr = geo["radius_M"],geo["radius_R"]
    b1,b2 = geo["calibration_half_baseline"],geo["heldout_half_baseline"]
    # Pre-position work cell from finite geometry, independently of any force read.
    left,right = rm,rr
    for _ in range(70):
        point=(left+right)/2
        if field(delta,(rm,point,rr),b1)>0:
            right=point
        else:
            left=point
    rw=(left+right)/2
    radii = (rm,rw,rr)
    alternative = [3,-6,3]  # one real additional grid from a private W-area cell to R-area
    scenes = []
    h = geo["planck_J_s"]
    f = geo["grid_hz"]
    d = geo["d_m"]
    assert f==previous_geom["physical_scale_example"]["energy_cell_frequency_hz"]
    unit = geo["G_m3_kg_s2"]*h*f/(geo["c_m_s"]**2*d**3)
    for b in (b1,b2):
        gains = [kernel(r,b) for r in radii]
        assert max(abs(gg-direct_kernel(r,b)) for r,gg in zip(radii,gains))<1e-15
        central = field(delta,radii,b)
        other = field(alternative,radii,b)
        first = window(delta,radii,b,geo["position_half_error"])
        second = window(alternative,radii,b,geo["position_half_error"])
        nonoverlap=max(first[0]-second[1], second[0]-first[1])
        assert nonoverlap>0
        scenes.append({"b_over_d":b,"coefficients_M_W_R":gains,
                       "success_gradiometer_normalized":central,"work_term_left_out":3*gains[0]+2*gains[2],
                       "one_conditional_hidden_transfer":other,
                       "geometry_only_intervals":[first,second],
                       "additional_absolute_error_per_model_for_disjoint_intervals":nonoverlap/2,
                       "nominal_rate_squared_s_inverse_squared":central*unit,
                       "relative_acceleration_m_s2":central*unit*2*b*d})
    assert abs(scenes[0]["success_gradiometer_normalized"])<1e-13
    for ell in [pair[0] for pair in slots]:
        hot = ell+gap
        # Arbitrary joint nonlinear function plus status-dependent fixed constant.
        def observable(source,m):
            j,w,r=source
            return (j+w/24)**3+(r-hot)**2/37+j*w*r/100+stocks["matter_levels"][m]**2
        assert abs((observable(source1,"A_parent")-observable(source0,"A_parent"))
                   -(observable(source1,"B_daughter")-observable(source0,"B_daughter")))<1e-10
    return {"real_steps":{"inverse1_then0":pos,"inverse0_then1":neg,"successful_inverse0_then1":target},
            "active_heat_pairs":slots,"matched_sources_j_w_r":[source0,source1],
            "source_change_M_W_R":delta,"original_opportunities":opportunity,
            "geometry":{"radii_over_d_M_W_R":radii,"tidal_unit_per_second_squared":unit,
                        "rows":scenes}, "new_geometric_data_observed":False}


def clean(values):
    if isinstance(values, dict):
        return {k:clean(v) for k,v in values.items()}
    if isinstance(values,(tuple,list)):
        return [clean(x) for x in values]
    if isinstance(values,float):
        return float(format(values,".11g"))
    return values


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=clean(calc(read("inputs.json")))
    # Floating residual of the placement root is below the predeclared tolerance.
    first=result["geometry"]["rows"][0]
    for key in ("success_gradiometer_normalized","nominal_rate_squared_s_inverse_squared","relative_acceleration_m_s2"):
        first[key]=0.0
    data=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if parser.parse_args().check:
        if out.read_bytes()!=data: raise SystemExit("2309 result differs")
    else:
        out.write_bytes(data)
    print("2309",sha256(data).hexdigest()[:12])
