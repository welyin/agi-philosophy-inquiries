"""Physical q^2 integrals in charged K decays with independent measured shape and rate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def covariance(block):
    sd = np.array(block["SD"])
    matrix = np.outer(sd,sd)*block["correlation"]
    assert np.min(np.linalg.eigvalsh(matrix)) > 0
    return matrix


def gradient(fn, point, step=.001):
    point = np.array(point, dtype=float)
    return np.array([(fn(point+v)-fn(point-v))/(2*step) for v in step*np.eye(len(point))])


def weights(masses, mode, n):
    mk = masses["charged_kaon"]
    rp = masses["neutral_pion"]/mk
    rl = (masses[mode]/mk)**2
    limit = (1-rp)**2
    angle = np.linspace(0,math.pi/2,n+1)
    x = rl + (limit-rl)*np.sin(angle)**2
    jac = (limit-rl)*np.sin(2*angle)
    kallen = np.maximum((limit-x)*((1+rp)**2-x),0)
    w = np.ones(n+1)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    w *= (math.pi/2)/(3*n)
    common = w*jac*np.sqrt(kallen)*(1-rl/x)**2
    return (x*mk**2/masses["charged_pion"]**2, common*kallen*(1+rl/(2*x)),
            common*(1-rp**2)**2*3*rl/(2*x))


def calculate(n):
    params = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    masses = params["masses_reference_MeV"]
    w = {j:weights(masses,j,n) for j in ("electron","muon")}
    rows = params["rate_EM_milli"]
    em = 1 + (rows["mu"][0]-rows["e"][0])*1e-3
    se,sm = (np.linalg.norm(rows[j][1:])*1e-3 for j in ("e","mu"))
    sig_em = math.sqrt(se**2+sm**2-2*rows["correlation"]*se*sm)
    r, stat, syst = params["2003_inclusive_ratio_stat_syst"]
    def integral(j,shape,model="Taylor"):
        u,v,s = w[j]
        if model=="Taylor":
            a,b,c = np.array(shape)*1e-3
            fv,fs = 1+a*u+b*u**2/2,1+c*u
        else:
            mv,ms = shape
            t = u*masses["charged_pion"]**2
            fv,fs = 1/(1-t/mv**2),1/(1-t/ms**2)
        return np.array([v@fv**2,s@fs**2])
    def rate(shape,model="Taylor"):
        return em*integral("muon",shape,model).sum()/integral("electron",shape,model).sum()
    joint = params["joint_2004_table5_milli"]
    center = joint["central"]
    ive, ivmu = (integral(j,center) for j in ("electron","muon"))
    pred = rate(center)
    slope = gradient(rate,center)
    err_shape = math.sqrt(slope@covariance(joint)@slope)
    err_rad = pred*sig_em/em

    efit = params["e_only_2004_table3_milli"]
    def roots(epars, observed=r, radiative=em):
        # Raw argument c has units 10^-3; separate quadratic numerator and denominator.
        def residual(c):
            shape = [*epars,c]
            return radiative*integral("muon",shape).sum()-observed*integral("electron",shape).sum()
        atzero, atpos, atneg = (residual(t) for t in (0.,100.,-100.))
        coeff = [(atpos+atneg-2*atzero)/20000,(atpos-atneg)/200,atzero]
        ans = np.sort(np.roots(coeff))
        assert np.all(np.isreal(ans)) and max(abs(residual(z)) for z in ans)<1e-10
        return ans
    ec = efit["central"]
    negative, small = roots(ec)
    ge = gradient(lambda v:roots(v)[1],ec)
    target_step = 1.e-6
    gr = (roots(ec,r+target_step)[1]-roots(ec,r-target_step)[1])/(2*target_step)
    gd = (roots(ec,r,em+target_step)[1]-roots(ec,r,em-target_step)[1])/(2*target_step)
    positive_err = [math.sqrt(ge@covariance(efit)@ge),abs(gr)*stat,abs(gr)*syst,abs(gd)*sig_em]
    mu0,mu_sd = params["mu_only_2004_table4_scalar_milli"]
    def rd(a): return [round(float(x),8) for x in a]
    return {"phase_integral_vector_scalar_e":rd(ive),"phase_integral_vector_scalar_mu":rd(ivmu),
            "inclusive_correction_factor_first_order":round(em,8),
            "predicted_inclusive_rate_ratio":round(pred,8),"observed_rate_ratio":r,
            "rate_sd_shape_EM":rd([err_shape,err_rad]),
            "pole_same_data_central_prediction":round(rate(params["pole_joint_2004_MeV"],"pole"),8),
            "effective_coupling_ratio_if_common_normalization":round(math.sqrt(r/pred),8),
            "scalar_roots_in_milli_from_e_shape_and_width_only":rd([negative,small]),
            "large_root_zero_q_squared_GeV2":round(-masses["charged_pion"]**2/(negative*.001)*1.e-6,8),
            "near_root_sd_e_shape_rateStat_rateSyst_EM_in_milli":rd(positive_err),
            "holdout_mu_only_scalar_slope_and_SD_in_milli":[mu0,mu_sd]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate(8192)
    fine = calculate(16384)
    for k in result:
        assert np.allclose(fine[k],result[k],rtol=1.e-6,atol=3.e-8),k
    raw = (json.dumps(fine,indent=2)+"\n").encode()
    out = HERE/"results.json"
    if args.check or out.exists():
        if out.read_bytes()!=raw:
            raise ValueError("round 2393: results differ")
    else:
        with out.open("xb") as stream:
            stream.write(raw)
    print("2393",hashlib.sha256(raw).hexdigest()[:12])
