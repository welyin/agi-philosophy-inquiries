"""Signed two-isospin amplitudes and time-window contrasts; Python standard library."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT2 = math.sqrt(2)
CHARGED, NEUTRAL = 1 / ROOT2, -ROOT2


def load(path):
    return json.loads((HERE / path).read_bytes())


def clean(x):
    if isinstance(x, complex):
        return [clean(x.real), clean(x.imag)]
    if isinstance(x, float):
        return float(format(x, ".10g"))
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def amplitude_terms(rbc, ud, us, tau):
    normalization = rbc["GF_GeV_m2"] * ud * us / ROOT2
    return [normalization * matrix * (z + tau * y) for matrix, y, z in
            zip(rbc["Q1_to_Q10_MSbar_4p006_GeV_cubed"], rbc["wilson_y"], rbc["wilson_z"])]


def ckm(us, ub, cb, gamma):
    c13 = math.sqrt(1 - ub**2)
    s12, s23 = us / c13, cb / c13
    c12, c23 = math.sqrt(1 - s12**2), math.sqrt(1 - s23**2)
    delta = gamma + math.asin(c12*s23*ub*math.sin(gamma)/(s12*c23))
    phase = cmath.exp(1j*delta)
    ud, cd = c12*c13, -s12*c23-c12*s23*ub*phase
    td, ts = s12*s23-c12*c23*ub*phase, -c12*s23-s12*c23*ub*phase
    assert abs(cmath.phase(-ud*ub*phase/(cd*cb)) - gamma) < 1e-12
    return ud, -ts.conjugate()*td/(us*ud), math.degrees(delta)


def final_ratios(ratio, mixing, phase):
    strong = cmath.exp(1j*phase)
    result = []
    for t in (CHARGED, NEUTRAL):
        outgoing = 1 + t*strong*ratio
        conjugate_decay = 1 + t*strong*ratio.conjugate()
        left, right = (1+mixing)*outgoing, (1-mixing)*conjugate_decay
        result.append((left-right)/(left+right))
    a, b = ratio.real, ratio.imag
    difference = (1-mixing**2)*1j*b*(CHARGED-NEUTRAL)*strong
    for t in (CHARGED, NEUTRAL):
        difference /= 1+t*strong*(a+1j*mixing*b)
    assert abs(result[0]-result[1]-difference) < 4e-16
    return result


def integral(rate, lower, upper):
    return (cmath.exp(-rate*lower) - cmath.exp(-rate*upper))/rate


def contrast(etas, clock, window):
    d, lam = clock
    short = integral(1, *window).real
    long = integral(lam, *window).real
    cross = integral((1+lam)/2+1j*d, *window)
    yields, t = [], []
    for eta in etas:
        even = short + abs(eta)**2*long
        odd = 2*(eta*cross).real
        yields.append([even+odd, even-odd])
        t.append(odd/even)
    (kc, bc), (kn, bn) = yields
    odds = math.log(kc*bn/(bc*kn))
    assert abs(odds - 2*(math.atanh(t[0])-math.atanh(t[1]))) < 2e-15
    return {"log_odds": odds, "stripped_K0_Kbar_yields_charged_neutral": yields,
            "best_case_total_window_counts_unit_Poisson_precision":16/odds**2}


def interval(row, scale):
    return row[0]-scale*sum(row[1:]), row[0]+scale*sum(row[1:])


def min_cos_abs(lower, upper):
    """Closed interval in radians which does not contain a cosine zero."""
    assert math.floor((lower+math.pi/2)/math.pi) == math.floor((upper+math.pi/2)/math.pi)
    return min(abs(math.cos(lower)), abs(math.cos(upper)))


def certificate(rbc, design):
    n = design["marginal_widths"]
    re0, re2, im0, im2 = [interval(rbc[k],n) for k in
                            ("ReA0_GeV","ReA2_GeV","ImA0_improved_GeV","ImA2_updated_GeV")]
    corners = list(itertools.product(re0,re2,im0,im2))
    den_min = re0[0]**2 + min(abs(x) for x in im0)**2
    den_max = re0[1]**2 + max(abs(x) for x in im0)**2
    bnums = [r0*i2-r2*i0 for r0,r2,i0,i2 in corners]
    bmin, bmax = min(bnums)/den_max, max(bnums)/den_min
    assert bmin > 0
    amax = max(abs(r0*r2+i0*i2) for r0,r2,i0,i2 in corners)/den_min
    h = design["abs_eta_I0_cap"]
    radius = amax+h*bmax
    factors = [abs(t)*radius for t in (CHARGED, NEUTRAL)]
    phase_pad = math.degrees(math.asin(h*h) + sum(math.asin(s) for s in factors))
    delta0, delta2 = interval(rbc["delta0_deg"],n), interval(rbc["delta2_deg"],n)
    phase_range = [90+delta2[0]-delta0[1]-phase_pad, 90+delta2[1]-delta0[0]+phase_pad]
    diff_lower = (1-h*h)*bmin*(CHARGED-NEUTRAL)/math.prod(1+s for s in factors)
    eta_cap = max((h*(1+abs(t)*amax)+abs(t)*bmax)/(1-abs(t)*radius) for t in (CHARGED,NEUTRAL))
    dmin,dmax = design["d_range"]
    lammax = design["lambda_range"][1]
    bounds = []
    for lo,hi in design["windows_in_tau_S"]:
        arg = [math.radians(phase_range[0])-dmax*hi, math.radians(phase_range[1])-dmin*lo]
        short = integral(1,lo,hi).real
        kernel_lower = math.cos(dmax*(hi-lo)/2)*integral((1+lammax)/2,lo,hi).real
        tail = (hi-lo)/short*eta_cap**2
        margin = min_cos_abs(*arg)-tail
        assert margin > 0
        bounds.append({"window":[lo,hi], "sign":1 if math.cos(sum(arg)/2)>0 else -1,
                       "cosine_margin_including_KL":margin,
                       "log_odds_abs_lower":4*kernel_lower*diff_lower*margin/(short*(1+tail)**2)})
    return {"Im_A2_over_A0": [bmin,bmax], "abs_Re_A2_over_A0_cap":amax,
            "arg_eta_difference_deg":phase_range,"abs_eta_difference_lower":diff_lower,
            "individual_eta_cap":eta_cap,"windows":bounds}


def calculate():
    cfg = load("inputs.json")
    r, plan, prop = cfg["rbc_2020"], cfg["design"], cfg["propagation"]
    tau = complex(*r["tau_ckm"])
    terms = amplitude_terms(r,r["Vud"],r["Vus"],tau)
    total = sum(terms)
    assert abs(total.real/2.99e-7-1)<.004 and abs(total.imag/(-7.15e-11)-1)<.004
    u = complex(r["ReA0_GeV"][0], r["ImA0_improved_GeV"][0])
    v = complex(r["ReA2_GeV"][0], r["ImA2_updated_GeV"][0])
    mixing = cmath.rect(*r["epsilon_abs_phase_rad"])
    phase = math.radians(r["delta2_deg"][0]-r["delta0_deg"][0])
    k = 1j*cmath.exp(1j*phase)*r["omega"]/(ROOT2*mixing)
    qcd, ewp = -k*u.imag/u.real, k*v.imag/v.real
    expected = (qcd+ewp).real*1e4
    assert abs(expected-21.7)<.1
    d = prop["delta_m_over_hbar_per_second"]*prop["tau_S_ps"]*1e-12
    lam = prop["tau_S_ps"]/(1000*prop["tau_L_ns"])
    scenario = {}
    for name, ratio, mix, delta in [
        ("RBC",v/u,mixing,phase), ("mirror",(v/u).conjugate(),-mixing,phase),
        ("physical_mass_dispersive",v/u,mixing,-math.radians(r["independent_phase_method_delta0_minus_delta2_deg"][0]))]:
        etas = final_ratios(ratio,mix,delta)
        scenario[name] = {"etas":etas,"width_double_ratio":abs(etas[1]/etas[0])**2,
                          "windows":[contrast(etas,(d,lam),w) for w in plan["windows_in_tau_S"]]}
    for nominal,mirror in zip(scenario["RBC"]["windows"],scenario["mirror"]["windows"]):
        assert abs(nominal["log_odds"]+mirror["log_odds"]) < 1e-12
    assert abs(scenario["RBC"]["width_double_ratio"]-scenario["mirror"]["width_double_ratio"])<1e-12
    tree = load(cfg["archived_tree_moduli"])["direct_semileptonic_moduli"]
    us,ub,cb = (tree[k][0] for k in ("Vus","Vub","Vcb"))
    gamma = math.radians(load(cfg["archived_tree_angle"])["cartesian_central_angle_mod_180_and_reflection"][0])
    ud,tau_tree,delta_tree = ckm(us,ub,cb,gamma)
    tree_a0 = sum(amplitude_terms(r,ud,us,tau_tree))
    scale = ud*us*tau_tree.imag/(r["Vud"]*r["Vus"]*tau.imag)
    tree_v = complex(v.real, v.imag*scale)
    tree_u = complex(u.real, tree_a0.imag)
    tree_etas = final_ratios(tree_v/tree_u,mixing,phase)
    cert = certificate(r,plan)
    assert [b["sign"] for b in cert["windows"]]==[1,-1]
    for c,w in zip(cert["windows"],scenario["RBC"]["windows"]):
        assert c["sign"]*w["log_odds"] >= c["log_odds_abs_lower"]
    for sample in scenario.values():
        early, late = sample["windows"]
        sample["early_minus_late_log_odds"] = early["log_odds"]-late["log_odds"]
    cert["early_minus_late_lower"] = sum(w["log_odds_abs_lower"] for w in cert["windows"])
    measurement = r["published_re_eprime_over_e_1e4"]
    return clean({"unoptimized_A0_GeV":total, "Q4_Q6_Im_A0_GeV":[terms[3].imag,terms[5].imag],
                  "leading_eprime_over_e_1e4":{"QCD":qcd.real*1e4,"EWP":ewp.real*1e4,"sum":expected},
                  "published_absolute_two_widths_1e4":{"quadrature_lower":measurement[0]-2*math.hypot(*measurement[1:]),
                     "component_box_lower":measurement[0]-2*sum(measurement[1:])},
                  "experiment_1e4":{k:cfg[k] for k in ("KTeV_combined_1e4","NA48_combined_1e4")},
                  "clock_d_lambda":[d,lam], "scenarios":scenario,"isospin_box_certificate":cert,
                  "charged_tree_branch":{"gamma_deg":math.degrees(gamma),"PDG_delta_deg":delta_tree,"tau":tau_tree,
                     "Im_A0_unoptimized_GeV":tree_a0.imag,"Im_A2_GeV":tree_v.imag,
                     "windows":[contrast(tree_etas,(d,lam),w)["log_odds"] for w in plan["windows_in_tau_S"]]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    data = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result == load("results.json")
    else:
        (HERE/"results.json").write_text(data,encoding="utf8")
    print("2028",hashlib.sha256(data.encode()).hexdigest()[:12])
