"""Compare an electronic Rb-pair potential and an independently fitted late separation slope."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def input_box(meas, coeff, width):
    radius = meas["early_radius_um"]
    slope = meas["late_slope_m_s"]
    dr = width * meas["radius_fit_um"]
    dv = width * meas["slope_fit_m_s"]
    z = width * meas["magnification"][1]
    center, spread = coeff
    # The true magnification divided by the nominal one is shared by BOTH columns.
    return {"rlo": (radius-dr)*1e-6/(1+z), "rhi": (radius+dr)*1e-6/(1-z),
            "vlo": (slope-dv)/(1+z), "vhi": (slope+dv)/(1-z),
            "clo": (center-width*spread)*1e-58, "chi": (center+width*spread)*1e-58}


def mass_ratio_box(box, mu):
    return [2*box["clo"]/(mu*box["vhi"]**2*box["rhi"]**6),
            2*box["chi"]/(mu*box["vlo"]**2*box["rlo"]**6)]


def finite_upper(box, mu, mass_multiplier, time, start_speed):
    # A necessary test for a single representative radial trajectory. Early readings
    # precede all late readings; a positive-weight least-squares slope is a convex
    # combination of pairwise secants, so the true early velocity is <= vhi.
    radius_lower = box["rlo"] - time*box["vhi"]
    assert radius_lower > 0
    mass_min = mass_multiplier*mu
    for _ in range(32):
        max_displacement = time*start_speed + 3*box["chi"]*time**2/(mass_min*radius_lower**7)
        radius_lower = max(radius_lower, box["rlo"] - max_displacement)
    speed_upper = sqrt(start_speed**2+2*box["chi"]/(mass_min*radius_lower**6))
    return {"birth_radius_lower_um": radius_lower*1e6, "late_speed_upper_m_s":speed_upper,
            "observed_late_speed_lower_m_s":box["vlo"], "boxes_disjoint": speed_upper < box["vlo"]}


def dimensionless_route(t, steps, initial_velocity=0.0):
    # R''=3/R^7 in units birth radius and terminal speed; symplectic velocity Verlet.
    radius, velocity = 1.0, initial_velocity
    dt = t/steps
    for _ in range(steps):
        velocity += .5*dt*3/radius**7
        radius += dt*velocity
        velocity += .5*dt*3/radius**7
    assert abs(velocity**2+radius**-6-1-initial_velocity**2) < 1e-7
    return radius, velocity


def heldout_secant(radius, speed, waits, delay):
    estimates=[]
    for steps in (4096,8192):
        position=[]
        for wait in waits:
            elapsed = (wait+delay)*1e-6
            r,_ = dimensionless_route(elapsed*speed/radius,steps)
            position.append(radius*r)
        estimates.append((position[-1]-position[0])/((waits[-1]-waits[0])*1e-6))
    assert abs(estimates[0]-estimates[1]) < 5e-8
    return estimates[1]


def finite_competitor(mass, coefficient, meas):
    # Unknown positive fit weights are set equal in this admissible example.
    # Root finding identifies a witness, then direct forward evolution verifies it.
    delay=meas["pulse_us"]/2
    short=meas["wait_early_us"]
    lo,hi=min(meas["wait_late_us"]),max(meas["wait_late_us"])
    def positions(radius_um, speed, waits, steps):
        radius=radius_um*1e-6
        unit=sqrt(2*coefficient/(mass*radius**6))
        return [radius_um*dimensionless_route((t+delay)*1e-6*unit/radius,
                                               steps,speed/unit)[0] for t in waits]
    # Solve two independent observables using a short Newton iteration (units um, m/s).
    radius, speed=8.25,0.12
    def residual(r,u,steps):
        x,y,a,b=positions(r,u,[*short,lo,hi],steps)
        return (x+y)/2-meas["early_radius_um"],(b-a)/(hi-lo)-meas["late_slope_m_s"]
    for _ in range(6):
        f,g=residual(radius,speed,4096)
        fr,gr=residual(radius+1e-4,speed,4096)
        fv,gv=residual(radius,speed+1e-5,4096)
        a,b,c,d=(fr-f)/1e-4,(fv-f)/1e-5,(gr-g)/1e-4,(gv-g)/1e-5
        det=a*d-b*c
        radius += (-d*f+b*g)/det
        speed += (c*f-a*g)/det
    err_r,err_v=residual(radius,speed,8192)
    assert abs(err_r)<1e-6 and abs(err_v)<1e-6
    return {"initial_radius_um":radius,"outward_speed_m_s":speed,
            "early_equal_weight_radius_um":meas["early_radius_um"]+err_r,
            "late_equal_weight_slope_m_s":meas["late_slope_m_s"]+err_v}


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    meas, elec, const = data["measurement"],data["electronic"],data["constants"]
    mass = const["mass_85Rb_u"]*const["u_kg"]
    mu = mass/2
    c = elec["C6_in_1e_minus58_J_m6"][0]*1e-58
    r = meas["early_radius_um"]*1e-6
    v = meas["late_slope_m_s"]
    h = const["h_J_s"]
    v_inf = sqrt(2*c/(mu*r**6))
    finite = {}
    boxes = {}
    delay = meas["pulse_us"]/2
    tmax = (meas["pulse_us"]+max(meas["wait_early_us"]))*1e-6
    d = data["test"]["mass_multiplier"]
    for k in data["test"]["box_widths"]:
        box=input_box(meas, elec["C6_in_1e_minus58_J_m6"],k)
        boxes[str(k)] = mass_ratio_box(box,mu)
        finite[str(k)] = {str(s):finite_upper(box,mu,d,tmax,s)
                          for s in (0.0,data["test"]["fixed_outward_start_speed_test_m_s"])}
    assert finite["1"]["0.0"]["boxes_disjoint"] and not finite["2"]["0.0"]["boxes_disjoint"]
    box=input_box(meas, elec["C6_in_1e_minus58_J_m6"],1)
    low, high=0.,box["vhi"]
    for _ in range(50):
        mid=(low+high)/2
        if finite_upper(box,mu,d,tmax,mid)["boxes_disjoint"]:
            low=mid
        else:
            high=mid
    assert 0<low<box["vhi"]
    det, det_err=meas["laser_detuning_MHz"]
    kinetic=mu*v*v/2
    energy_unc=mu*v*meas["table_total_speed_m_s"][1]
    coeff_kin=kinetic*r**6
    rel_coeff_err=sqrt((8*meas["magnification"][1])**2 +
                       (2*meas["slope_fit_m_s"]/v)**2 +
                       (6*meas["radius_fit_um"]/meas["early_radius_um"])**2)
    return {
        "material":"85Rb 70S1/2 pair",
        "calibration_early_fit_radius_um":meas["early_radius_um"],
        "terminal_speed_prediction_m_s":v_inf,
        "energy_at_early_radius_over_h_MHz":c/r**6/h/1e6,
        "initial_repulsive_force_N_times_1e22":6*c/r**7*1e22,
        "kinetic_energy_over_h_MHz":kinetic/h/1e6,
        "kinetic_energy_linearized_error_over_h_MHz":energy_unc/h/1e6,
        "late_velocity_fit_c6_in_units_1e_minus58":coeff_kin/1e-58,
        "relative_uncertainty_motion_derived_c6":rel_coeff_err,
        "central_mass_multiplier_frozen_asymptotic":c/coeff_kin,
        "mass_multiplier_marginal_boxes_frozen_asymptotic":boxes,
        "secant_at_published_pulse_midpoint_20_to_40_us_m_s":
            heldout_secant(r,v_inf,[min(meas["wait_late_us"]),max(meas["wait_late_us"])],delay),
        "finite_window_double_inertia_tests":finite,
        "sup_start_speed_for_this_one_width_exclusion_m_s":low,
        "temperature_only_radial_component_std_for_independent_atoms_m_s":
            sqrt(const["kB_J_K"]*meas["temperature_microK"]*1e-6/mu),
        "narrow_resonant_pair_detuning_predicted_speed_m_s":
            [sqrt(2*h*2*q*1e6/mu) for q in (det-det_err,det,det+det_err)],
        "double_inertia_initial_speed_match_asymptotic_central_m_s":
            sqrt(v**2-v_inf**2/2),
        "double_inertia_with_a_directional_kick_finite_witness": finite_competitor(d*mu,c,meas),
        "fraction_of_detected_images_retained":meas["accepted_highest_count"]/meas["shots_per_wait"]
    }


def printed(obj):
    if isinstance(obj,dict):
        return {k:printed(x) for k,x in obj.items()}
    if isinstance(obj,list):
        return [printed(x) for x in obj]
    return round(obj,9) if isinstance(obj,float) else obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    raw=(json.dumps(printed(run()),indent=2,ensure_ascii=False)+"\n").encode("utf8")
    target=HERE/"results.json"
    if verify:
        if json.loads(target.read_text(encoding="utf8"))!=json.loads(raw):
            raise SystemExit("recoil, magnification or finite-time mass bound changed")
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])

