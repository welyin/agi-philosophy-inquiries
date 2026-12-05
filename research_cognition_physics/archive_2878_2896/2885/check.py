"""Three bounded Gaussian scores, held-out two-station record, work and pressure."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRAIN = np.array([[1., 0.], [0., 1.], [1 / math.sqrt(2)] * 2])


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def oscillator_entropy(n):
    if n <= 0:
        return 0.
    return (1 + n) * math.log1p(n) - n * math.log(n)


def binary_entropy(q):
    return -q * math.log(q) - (1 - q) * math.log1p(-q)


def entropy_intervals(scores, radius):
    vlo, vhi = -2 * np.log(scores + radius), -2 * np.log(scores - radius)
    clo = vlo[2] - (vhi[0] + vhi[1]) / 2
    chi = vhi[2] - (vlo[0] + vlo[1]) / 2
    # Include even intervals which cross zero.
    dmin = vlo[0] * vlo[1] - max(abs(clo), abs(chi)) ** 2
    dmax = vhi[0] * vhi[1] - max(clo, -chi, 0.) ** 2
    nus = [math.sqrt(max(.25, d)) for d in (dmin, dmax)]
    return {"S2": [math.log(2 * z) for z in nus],
            "SvN": [oscillator_entropy(z-.5) for z in nus],
            "covariance_entries_qq_pp_qp": [[vlo[0], vhi[0]], [vlo[1], vhi[1]], [clo, chi]]}


def calculate():
    spec = read(HERE/"inputs.json")
    old = read(HERE/spec["previous"])
    drive = read(HERE/spec["drive_bounds"])
    Lx, L, Lz = spec["proper_lengths"]
    vol = Lx * L * Lz
    w = old["width"]
    d = old["y_shift"]
    t = old["anchor_times"][-1]
    M = spec["cut"]
    n = np.arange(-M, M+1, dtype=float)
    k = n * (2*math.pi/L)
    omega = np.hypot(1., k)
    norm = 151/315 * L/w
    weights = np.sinc(n*w/L)**8 / norm
    constant = 2 * (L/(math.pi*w))**8 / norm
    weight_tail = constant/(7*M**7)
    first_moment_tail = weight_tail + constant*(2*math.pi/L)/(6*M**6)
    K = 210/(151*w*w)
    assert abs(weights.sum()-1) < 3e-14
    assert abs(weights @ (k*k)-K) < 1e-12
    V0 = np.diag([weights @ (.5/omega), weights @ (.5*omega)])
    cs, sn = np.cos(omega*t), np.sin(omega*t)
    shift = np.cos(k*d)
    r = np.array([weights @ (shift*cs), weights @ (shift*sn/omega)])
    qcov = weights @ (shift*cs/(2*omega))
    assert abs(r[1]-drive["times"]["8.0"]["commutator_over_i"]) < 1e-12
    delta = math.exp(-spec["noise_radius"]**2/2)
    x = spec["noise_radius"]**2/2
    label_factor = 1 - x*delta/(1-delta)
    read_error = spec["meter_bias"]+spec["statistical_radius"]+4*delta+2e-12
    num_trials = math.ceil(2*math.log(2*spec["bounded_scores_in_family"]
                                       /spec["family_failure_probability"])
                           /spec["statistical_radius"]**2)
    menu = {}
    for name, noise_list in spec["noise_covariances"].items():
        N = np.array(noise_list)
        assert np.linalg.eigvalsh(N)[0] > 0
        vmax = np.linalg.eigvalsh(N)[-1]
        V = V0 + N
        scores = np.exp(-np.einsum("ij,jk,ik->i",TRAIN,V,TRAIN)/2)
        radius = 2*read_error
        intervals = entropy_intervals(scores, radius)
        nu = math.sqrt(np.linalg.det(V))
        purity = 1/(2*nu)
        tail_n = (np.trace(V0+(x+1)*N)-1)/2
        trunc_n = (np.trace(V0+label_factor*N)-1)/2
        s_error = binary_entropy(delta)+delta*max(oscillator_entropy(tail_n),oscillator_entropy(trunc_n))
        s2_error = -math.log1p(-4*delta/purity)
        vb = V0[0,0] + r @ N @ r
        idle = math.exp(-vb/2)
        on = idle*math.cos(r[1]/2)
        cc = qcov + N[0] @ r
        joint = math.exp(-(V[0,0]+vb)/2)*math.cosh(cc)
        plusplus = (1+scores[0]+on+joint)/4
        # A predata worst-case inference interval for the late X mean from the three fit scores.
        triples = intervals["covariance_entries_qq_pp_qp"]
        var_radius = sum(abs(c)*max(abs(a-mid),abs(b-mid)) for (a,b),mid,c in zip(
            triples,[V[0,0], V[1,1], V[0,1]], [r[0]**2,r[1]**2,2*r[0]*r[1]]))
        max_prep = spec["noise_radius"]**2*vmax*(1+K)
        prep_peak = drive["pulse_height_bound"]*old["pulse_width"]/spec["prep_duration"]
        prep_minimum = spec["noise_radius"]**2*vmax*prep_peak**2
        read_work = (TRAIN[:,0]**2 + (1+K)*TRAIN[:,1]**2)/8
        bank_bound = max_prep + max(prep_minimum,drive["negative_drive_square_completion_bound"]) + max(read_work) + 1/8
        assert bank_bound < old["instantaneous_compensation_per_active_region_over_m"]
        added_gradient = [weights @ (k*k*(b*cs-a*sn/omega)**2)/(4*vol) for a,b in TRAIN]
        energy = (1+K)*N[0,0]+N[1,1]
        stress0 = 2*K*N[0,0]/vol
        menu[name] = {"unit_strength_means": scores.tolist(),
            "S2_vN_purity": [-math.log(purity), oscillator_entropy(nu-.5), purity],
            "conservative_Gaussian_fit_intervals": intervals,
            "finite_preparation_S2_vN_bias_upper": [s2_error,s_error],
            "holdout_Q_then_Q": {"late_idle": idle, "late_after_early": on,
                "XX_signed_joint": joint, "both_plus_probability": plusplus,
                "error_on_predicted_late_from_inversion": math.expm1(var_radius/2)},
            "two_fields_prepared_energy": energy,"two_fields_initial_dpyx":stress0,
            "finite_cut_energy_dpyx": [energy*label_factor,stress0*label_factor],
            "read_work_by_setting": read_work.tolist(),"read_added_dpyx_t8": added_gradient,
            "pair_energy_uniform_label_bound":max_prep,"peak_prep_baseline":prep_minimum,
            "field_plus_drive_work_bound": bank_bound}
    gap = menu["A"]["holdout_Q_then_Q"]["late_after_early"]-menu["B"]["holdout_Q_then_Q"]["late_after_early"]
    net = gap-2*read_error-sum(v["holdout_Q_then_Q"]["error_on_predicted_late_from_inversion"] for v in menu.values())
    assert net > 0
    return {"width":w,"spatial_derivative_norm_squared":K,"V0":np.diag(V0).tolist(),
        "vacuum_mode_purity":1/(2*math.sqrt(np.linalg.det(V0))),"r_C_S":r.tolist(),
        "weight_tail":weight_tail,"weighted_omega_tail":first_moment_tail,
        "per_copy_excluded_label_probability": delta,"finite_cut_covariance_ratio":label_factor,
        "total_error_one_bounded_mean":read_error, "sufficient_trials_per_independent_setting":num_trials,
        "late_on_A_minus_B_nominal":gap,"late_on_A_minus_B_after_two_errors_and_fit":net,
        "menus":menu}


def compare(new, old):
    if isinstance(new,dict):
        return new.keys()==old.keys() and all(compare(v,old[k]) for k,v in new.items())
    if isinstance(new,list):
        return len(new)==len(old) and all(compare(a,b) for a,b in zip(new,old))
    return math.isclose(new,old,rel_tol=4e-11,abs_tol=3e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"results.json"
    if args.check:
        assert compare(result,read(path))
        print("2885 PASS")
    else:
        path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print("2885 saved")
