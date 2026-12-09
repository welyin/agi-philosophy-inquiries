"""Transfer a measured Cs scalar background to a separately scanned polarization."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def spin_values(j):
    return np.arange(-j, j+1.0)


def spin_block(I, J, M, A, B, gJ, gI, muB_B):
    basis = [(mi,m) for mi in spin_values(I) for m in spin_values(J) if mi+m==M]
    diag = np.array([mi*m for mi,m in basis])
    ij = np.diag(diag)
    for index,(mi,m) in enumerate(basis):
        other = (mi+1,m-1)
        if other in basis:
            coupling = .5*math.sqrt((I-mi)*(I+mi+1)*(J+m)*(J-m+1))
            j = basis.index(other)
            ij[index,j] = ij[j,index] = coupling
    H = A*ij
    if B:
        H += B*(3*ij@ij+1.5*ij-I*(I+1)*J*(J+1)*np.eye(len(basis)))/(2*I*(2*I-1)*J*(2*J-1))
    H += muB_B*np.diag([gI*mi+gJ*m for mi,m in basis])
    values, vectors = np.linalg.eigh(H)
    return basis,values,vectors


def cg(Jp,m,q):
    if abs(m+q)>Jp:
        return 0.0
    if Jp==1.5:
        if q==0:
            return math.sqrt(2/3)
        return 1.0 if m*q>0 else math.sqrt(1/3)
    if q==0:
        return 2*m*math.sqrt(1/3)
    return -q*math.sqrt(2/3)


def lines(p, field, ratio, M=3):
    I = p["I"]
    scale = p["muB_over_h_MHz_per_G"]*field
    base, Eg, ground = spin_block(I,.5,M,p["ground_A_MHz"],0.,p["ground_gJ"],p["gI"],scale)
    state = ground[:,0]
    frequency, weights, helicity = [],[],[]
    for label,J,gain in [("D1",.5,1.0),("D2",1.5,ratio)]:
        d = p[label]
        nu0 = p["c_m_s"]*1000/d["wavelength_nm"]
        for q in [-1,0,1]:
            exc,E,V = spin_block(I,J,M+q,d["A_MHz"],d["B_MHz"],d["gJ"],p["gI"],scale)
            dip = np.zeros(len(exc))
            for i,(mi,m) in enumerate(base):
                dest = (mi,m+q)
                if dest in exc:
                    dip[exc.index(dest)] += cg(J,m,q)*state[i]/math.sqrt(2*J+1)
            for energy, strength in zip(E,gain*(V.T@dip)**2):
                frequency.append(nu0+energy-Eg[0])
                weights.append(strength)
                helicity.append(q)
    return np.array(frequency),np.array(weights),np.array(helicity)


def alpha(p, model, lam, pi, stokes=0):
    # pi and stokes describe I_0 and I_plus-I_minus in the quantization basis.
    assert abs(stokes) <= 1-pi+1e-14
    nu = p["c_m_s"]*1000/lam
    freq, strength, q = model
    rot = np.where(q==0, pi, .5*(1-pi+q*stokes))
    counter = np.where(q==0, pi, .5*(1-pi-q*stokes))
    return np.sum(strength*(rot/(freq-nu)+counter/(freq+nu)))


def predict(p, field, ratio, known, m=3):
    model = lines(p,field,ratio,m)
    baseline = alpha(p,model,known,0.)
    def residual(wl):
        return alpha(p,model,wl,1.)-baseline
    lo,hi = known-.1, known+.1
    assert residual(lo)*residual(hi)<0
    for _ in range(60):
        mid = (lo+hi)/2
        if residual(lo)*residual(mid)<=0:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def report():
    p = load(HERE/"inputs.json")
    R, eR = load(HERE/p["D_strength_ratio_source"])[p["D_strength_ratio_key"]]
    B,eB = p["field_G"]
    known,ek = p["calibration_perpendicular_nm"]
    observed,eo = p["parallel_holdout_nm"]
    central = predict(p,B,R,known)
    zero = predict(p,0.,R,known)
    candidates = [predict(p, b, r, ref) for b in [B-eB,B+eB] for r in [R-eR,R+eR]
                  for ref in [known-ek,known+ek]]
    extra = p["sensitivity_model_width_pm"]/1000
    corners = [min(candidates)-extra,max(candidates)+extra]
    residue = (observed-central)*1000
    model = lines(p,B,R)
    # One possible failure: circular admixture changes the calibration setting while
    # the parallel setting remains pi. This is inferred afterwards, never a fitted predictor.
    target = alpha(p,model,observed,1.)
    perpendicular = alpha(p,model,known,0.)
    vector_slope = alpha(p,model,known,0.,1.) - perpendicular
    necessary_stokes = (target-perpendicular)/vector_slope
    assert math.isclose(alpha(p,model,known,0.,necessary_stokes),target,abs_tol=1e-19)
    assert abs(observed-known)*1000 > 2
    return {"zero_field_predicted_parallel_nm":zero,"operating_field_predicted_parallel_nm":central,
            "predicted_differential_pm_zero_field":(zero-known)*1000,
            "predicted_differential_pm_23p4_G":(central-known)*1000,
            "reported_differential_pm":(observed-known)*1000,
            "unexplained_differential_pm":residue,
            "ratio_conditional_standard_deviation_if_uncorrelated":residue/(1000*math.hypot(eo,ek)),
            "readout_statistical_standard_deviation_range_pm_unknown_correlation":[1000*abs(eo-ek),1000*(eo+ek)],
            "corners_plus_model_allowance_parallel_nm":corners,
            "observed_one_quoted_error_parallel_nm":[observed-eo,observed+eo],
            "source_tensor_only_differential_pm":(p["source_tensor_shifts_fm_check_only"]["parallel"]-
                                                  p["source_tensor_shifts_fm_check_only"]["perpendicular"])/1000,
            "required_Iplus_minus_Iminus_perpendicular_if_parallel_pure_pi":necessary_stokes}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"results.json"
    output=report()
    if args.check:
        expected=load(path)
        assert output.keys()==expected.keys()
        for key in expected:
            np.testing.assert_allclose(output[key],expected[key],rtol=2e-10,atol=2e-12)
        print("3714 hyperfine and controlled-polarization checks passed")
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")

