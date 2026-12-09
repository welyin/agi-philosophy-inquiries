"""Threshold-normalized two-photon production, annihilation, and crossed Compton data."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def simpson(function, lo, hi, bins=2048):
    step = (hi-lo)/bins
    interior = math.fsum((4 if i%2 else 2)*function(lo+i*step) for i in range(1,bins))
    return step/3*(function(lo)+interior+function(hi))


def bw_shape(b, u):
    b2 = b*b
    return (1+2*b2*(1-b2)*(1-u*u)-b2*b2*u**4)/(1-b2*u*u)**2


def bw_total(s, m, alpha_area):
    b = math.sqrt(1-4*m*m/s)
    return 4*math.pi*alpha_area/s*((3-b**4)*math.atanh(b)-b*(2-b*b))


def trace_check(b, u):
    """Sum physical photon polarizations and final spins before angular integration."""
    I = np.eye(2)
    O = np.zeros((2,2))
    pauli = [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    gamma = [np.block([[I,O],[O,-I]])] + [np.block([[O,x],[-x,O]]) for x in pauli]
    def slash(v):
        return gamma[0]*v[0] - sum(gamma[i]*v[i] for i in (1,2,3))
    m = math.sqrt(1-b*b)  # choose COM photon energy as the unit
    first, second = np.array([1,0,0,1.]),np.array([1,0,0,-1.])
    p = np.array([1,b*math.sqrt(1-u*u),0,b*u])
    anti = first+second-p
    polarization = [np.array([0,1,0,0]),np.array([0,0,1,0])]
    mass = m*np.eye(4)
    def spin_sum(e1,e2):
        term = (slash(e1)@(slash(p-first)+mass)@slash(e2)/(-2*(1-b*u))
                + slash(e2)@(slash(p-second)+mass)@slash(e1)/(-2*(1+b*u)))
        adjoint = gamma[0]@term.conj().T@gamma[0]
        return np.trace((slash(p)+mass)@term@(slash(anti)-mass)@adjoint).real
    value = sum(spin_sum(a,c) for a in polarization for c in polarization)/4
    ward = max(abs(spin_sum(first,c)) for c in polarization)
    ward = max(ward,*(abs(spin_sum(a,second)) for a in polarization))
    assert abs(value-4*bw_shape(b,u)) < 1e-10 and ward<1e-11
    return value


def kn_area(x, r2):
    l = math.log1p(2*x)
    return 2*math.pi*r2*((1+x)/x**2*(2*(1+x)/(1+2*x)-l/x)
                          + l/(2*x) - (1+3*x)/(1+2*x)**2)


def kn_integral(x, r2):
    # z = log(1+x(1-cos theta)) avoids loss of the narrow forward peak.
    def density(z):
        r = math.exp(-z)
        cos_theta = 1-math.expm1(z)/x
        return math.pi*r2/x*r*(r+1/r-1+cos_theta*cos_theta)
    return simpson(density, 0, math.log1p(2*x))


def summary(obs):
    return {"value":obs[0],"sigma":math.hypot(*obs[1:])}


def tidy(x):
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x,float) else x


def run():
    inp = read(ROOT/"inputs.json")
    old = read(ROOT/inp["threshold_inputs"])
    match = read(ROOT/inp["threshold_matching"])["ratios_by_truncation"]["specified_third"]
    alpha = 1/old["alpha_inverse_Rb"][0]
    m = inp["electron_MeV"]
    born_ps = m*alpha**5/(2*inp["hbar_MeV_ns"])
    ps, dps = old["holdout_rates_per_ns"]["Michigan_field_mixing"]
    k = (ps/born_ps-match["four_photon_matching"])/match["two_photon_matching"]
    dk = dps/(born_ps*match["two_photon_matching"])
    alpha_area = alpha**2*inp["hbar_c_MeV_fm"]**2*10
    out = {"pPs_tree_per_ns":born_ps,"hard_intensity_multiplier":[k,dk]}
    p = inp["padme"]
    E = p["positron_lab_total_MeV"]
    s = 2*m*(m+E)
    b = math.sqrt(1-4*m*m/s)
    b_cm = math.sqrt((E-m)/(E+m))
    assert abs(b-b_cm)<1e-14  # equal-mass beam incident on identical rest mass
    bw = bw_total(s,m,alpha_area)
    out["spin_trace_checks_M2_over_e4"] = [trace_check(.05,.37),trace_check(b,.37),trace_check(b,.87)]
    ann = bw/(2*b*b)
    def u_at(theta):
        c = math.cos(theta)
        return (c-b_cm)/(1-b_cm*c)
    theta_min,theta_max = p["theta_leading_min_max_rad"]
    lo = max(0.,u_at(theta_max))
    hi = min(1.,u_at(theta_min),(1-2*p["each_photon_min_MeV"]/(E+m))/b_cm)
    # u=tanh(v)/b. Both the all-angle and narrow-angle integrations are independent of closed BW.
    def f(v):
        u = math.tanh(v)/b
        return bw_shape(b,u)/b/math.cosh(v)**2
    upper = math.atanh(b)
    full = simpson(f,0,upper)
    partial = simpson(f,math.atanh(b*lo),math.atanh(b*hi))
    assert abs(4*math.pi*alpha_area/s*b*full/bw-1)<2e-11
    acceptance = partial/full
    nlo = p["BabaYaga_NLO_inclusive_mb"][0]
    observed = summary(p["measured_inclusive_mb"])
    nlo_acc = p["NLO_geometric_acceptance"][0]
    padme_k = observed["value"]/nlo
    out["padme"] = {"sqrt_s_MeV":math.sqrt(s),"beta":b,"accepted_abs_u":[lo,hi],
                    "integrated_spinor_Born_acceptance":acceptance,
                    "isotropic_Born_acceptance":hi-lo,
                    "LO_acceptance_inferred_from_published_MC":nlo_acc/(1-p["NLO_acceptance_fraction_below_LO"]),
                    "pure_QED_Born_2to2_annihilation_mb":ann,
                    "pPs_normalized_Born_fiducial_mb":k*ann*acceptance,
                    "same_total_isotropic_Born_fiducial_mb":k*ann*(hi-lo),
                    "inclusive_observation_times_MC_acceptance_mb":observed["value"]*nlo_acc,
                    "pPs_normalized_inclusive_NLO_mb":k*nlo,"experimental_inclusive":observed,
                    "pPs_normalized_Born_inverse_mb":k*bw,
                    "PADME_calibrated_Born_inverse_mb":[padme_k*bw,observed["sigma"]/nlo*bw],
                    "pPs_normalized_Born_inverse_symmetric_angular_cut_mb":k*bw*acceptance,
                    "naive_inclusive_reversal_mb":observed["value"]*2*b*b}
    pr = inp["primex"]
    crossed = []
    for energy,*obs in pr["data"]:
        x = 1000*energy/m
        born = kn_area(x,alpha_area/m**2)
        assert abs(born/kn_integral(x,alpha_area/m**2)-1)<1e-10
        approx = k*born*(1+pr["representative_relative_radiative_increase"])
        crossed.append({"energy_GeV":energy,"pPs_normalized_Born_mb":k*born,
                        "illustrative_4pct_corrected_mb":approx,
                        "observations":list(map(summary,obs)),
                        "obs_over_pPs_Born":[x[0]/(k*born) for x in obs]})
    out["primex_crossed"]=crossed
    out["PrimEx_low_to_high_ratio"]={
        "prediction_Born":crossed[0]["pPs_normalized_Born_mb"]/crossed[-1]["pPs_normalized_Born_mb"],
        "measured_per_target":[a[0]/b1[0] for a,b1 in zip(pr["data"][0][1:], pr["data"][-1][1:])]}
    cms = inp["cms"]
    val = summary(cms["observed_fiducial_microbarn"])
    out["cms"]={"measurement":val,"count_implied_efficiency":cms["yield"]/(1000*cms["lumi_nb_inv"]*val["value"])}
    for gen,(lo_xs,fsr) in cms["templates_LO_then_FSR_microbarn"].items():
        pred=k*fsr
        out["cms"][gen]={"pPs_normalized_fiducial_microbarn":pred,"FSR_acceptance_factor":fsr/lo_xs,
                         "measured_minus_prediction_microbarn":val["value"]-pred,
                         "residual_in_experimental_widths":(val["value"]-pred)/val["sigma"]}
    return tidy(out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    path=ROOT/"results.json"
    values=run()
    if options.check:
        if values!=read(path):
            raise SystemExit("3267 saved results differ")
        print("3267 verified")
    else:
        path.write_text(json.dumps(values,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
