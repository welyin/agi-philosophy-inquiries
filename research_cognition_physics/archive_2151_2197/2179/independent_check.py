"""Independent endpoint-to-interior check of the openly deposited Sr+ clock shifts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = "https://zenodo.org/records/15793152/files/EMM_shifts.txt?download=1"
MD5 = "0f548e8b0621ef6d16dc3ca2abc94809"
# Published numeric records: drive MHz, valid seconds, corrected optical Hz, stat. Hz.
RUNS = [
    [(14.22,73147,-.262457,.010360),(14.61,64744,.485414,.010318),
     (14.32,79568,-.068913,.008734),(14.51,72842,.302552,.009847),(14.41,97857,.106061,.010359)],
    [(14.61,78264,.226157,.009964),(14.22,80330,-.131159,.009838),
     (14.48,85362,.112306,.010498),(14.35,93486,.003339,.010080)],
    [(14.22,85540,-.222595,.010313),(14.61,83118,.400641,.010990),
     (14.35,83677,-.002532,.010553)],
    [(14.61,89601,.363061,.010867),(14.22,83706,-.160708,.011030),
     (14.35,127255,.025274,.007739)],
    [(14.61,81922,.259954,.012201),(14.22,76131,-.153147,.010888),
     (14.35,78708,-.028870,.011656)],
    [(14.61,67908,.719194,.012537),(14.22,67241,-.186304,.011449),
     (14.40,70694,.244049,.011820)],
    [(14.61,80345,.569151,.011520),(14.22,131860,-.062613,.009756),
     (14.40,91363,.235448,.009492)],
]


def verify_member(raw):
    if hashlib.md5(raw).hexdigest() != MD5:
        raise ValueError("Different source version or line endings")
    rows = [[float(x) for x in line.split()] for line in raw.decode("utf-8-sig").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    assert rows == [[i+1, *r] for i,run in enumerate(RUNS) for r in run]


def weight(f):
    return (14.22**-2 - f**-2)/(14.22**-2-14.61**-2)


def cross_configuration():
    # Independent secular-mode inputs from zero_crossing_DSSP_data, columns 2--9.
    q = [.372428, .596681, .712247]
    eq = [.000164, .000347, .000188]
    aa = [[-.001408,.0004004,.001008],[.004797,.0068846,-.011681],
          [.004681,.0069897,-.011670]]
    runs = [sorted(RUNS[i][:2]) for i in (0,5,6)]
    train = [*runs[0], *runs[1], runs[2][1]]
    data = np.array(q+[row[2] for row in train])
    sigma = np.array(eq+[row[3] for row in train])
    def zero(l,h):
        w = -l/(h-l)
        return ((1-w)/14.22**2 + w/14.61**2)**-0.5
    def extrap(x, keep_a=False, radial=0.5):
        def form(i, axial):
            rr = []
            for j,frac in enumerate([(1-axial)*radial,(1-axial)*(1-radial),axial]):
                qi = x[i] if j==2 else -x[i]/2
                ai = aa[i][j] if keep_a else 0
                rr.append([frac*(4*qi/(ai-16-qi**2/(ai-36)))**2,
                           frac*(9*qi**2/((ai-36)*(ai-16)-qi**2))**2])
            r2,r3 = np.sum(rr,axis=0)
            return (1+r2/4+r3/9)/(1+r2+r3)
        z1,z6 = zero(x[3],x[4]), zero(x[5],x[6])
        left,right=0.,1.
        wanted=(z6/z1)**2
        assert form(1,left)/form(0,left)>wanted>form(1,right)/form(0,right)
        for _ in range(60):
            u=(left+right)/2
            if form(1,u)/form(0,u)>wanted:
                left=u
            else:
                right=u
        z7=z1*math.sqrt(form(2,u)/form(0,u))
        def low(z):
            return x[7]*(1-(z/14.22)**2)/(1-(z/14.61)**2)
        return np.array([u,z7,low(z7),low(z1)])
    central=extrap(data)
    changes=[extrap(data+d)-extrap(data-d) for d in np.diag(sigma)*0.001]
    uncertainties=np.sqrt(np.sum(np.square(changes),axis=0))/0.002
    correction=max(abs(extrap(data, True, v)[2]-central[2]) for v in (0,.5,1))
    obs=runs[2][0]
    assert abs(obs[2]-central[2]) < 0.01 and abs(obs[2]-central[3])>0.24
    return {"training_runs": [1,6], "held_run":7,
            "fitted_squared_axial_projection":central[0],
            "predicted_held_zero_MHz":central[1],
            "predicted_measured_low_Hz":[central[2],obs[2]],
            "prediction_stat_sd_Hz_and_combined_with_measured": [
                uncertainties[2], math.hypot(uncertainties[2],obs[3])],
            "fixed_low_q_zero_rival_Hz":central[3],
            "change_Hz_adding_dc_Mathieu_params_at_three_radial_angles":correction}


def calc():
    rows = []
    total_chi = 0.
    residual_z = []
    training_time = hold_time = 0
    for i,run in enumerate(RUNS,1):
        lo,hi = sorted(run[:2])
        assert lo[0] == 14.22 and hi[0] == 14.61
        inner = run[2:]
        w = np.array([weight(f) for f,_,_,_ in inner])
        training_time += lo[1]+hi[1]
        hold_time += sum(v[1] for v in inner)
        estimate = (1-w)*lo[2]+w*hi[2]
        obs = np.array([v[2] for v in inner])
        unc = np.array([v[3] for v in inner])
        # Same two training points enter each intermediate prediction of this run.
        cov = (np.diag(unc**2) + np.outer(1-w,1-w)*lo[3]**2 + np.outer(w,w)*hi[3]**2)
        res = obs-estimate
        z = res/np.sqrt(np.diag(cov))
        residual_z.extend(z)
        total_chi += float(res @ np.linalg.solve(cov,res))
        for j,(f,_,_,_) in enumerate(inner):
            rows.append([i,f,estimate[j],obs[j],res[j],np.sqrt(cov[j,j]),z[j]])
    assert len(rows)==10 and len(RUNS)==7
    # Blind amplitude transfer: train the shape on the two positive-displacement
    # endpoints of run 1 and use only the high-frequency endpoint of run 3 for gain.
    l1,h1 = RUNS[0][:2]
    l3,h3 = RUNS[2][:2]
    ratio = h3[2]/h1[2]
    pred3 = ratio*l1[2]
    sd3 = math.sqrt(l3[3]**2+(ratio*l1[3])**2+
                    (l1[2]/h1[2]*h3[3])**2 + (pred3/h1[2]*h1[3])**2)
    # Conditional kinetic interpretation of the endpoint difference (not a velocimeter).
    c, nu = 299792458., 444779044095485.277
    dv2 = 2*c*c*(h1[2]-l1[2])/nu
    edv2 = 2*c*c*math.hypot(h1[3],l1[3])/nu
    factor = 1-(l1[0]/h1[0])**2
    kinetic_lo = -(h1[2]-l1[2])/factor
    stark_hz = l1[2]-kinetic_lo
    assert math.isclose(stark_hz+kinetic_lo*(l1[0]/h1[0])**2,h1[2],abs_tol=1e-11)
    return {"raw_data_md5_official":MD5,"data_url":DATA,"cross_run":cross_configuration(),
        "endpoint_training_and_blind_valid_seconds":[training_time,hold_time],
        "run_fMHz_predicted_Hz_measured_Hz_resid_Hz_indep_stat_sigma_Hz_z":rows,
        "ten_holdouts_chi2_conditional_independent_stats":total_chi,
        "largest_abs_single_holdout_stat_z":max(abs(z) for z in residual_z),
        "opposite_displacement_low_endpoint_pred_obs_resid_stat_sigma_Hz":
            [pred3,l3[2],l3[2]-pred3,sd3],
        "run1_model_inferred_drop_mean_squared_speed_m2_s2_stat_sd":[dv2,edv2],
        "run1_model_inferred_low_high_vrms_m_s":[math.sqrt(dv2/factor),math.sqrt(dv2/factor)*l1[0]/h1[0]],
        "run1_endpoint_kinetic_inferred_low_Hz_and_constant_component_Hz":[kinetic_lo,stark_hz]}


def tidy(obj):
    if isinstance(obj,dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [tidy(v) for v in obj]
    return round(float(obj),9) if isinstance(obj,(float,np.floating)) else obj


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-member",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.source_member:
        verify_member(args.source_member.read_bytes())
    data=json.dumps(tidy(calc()),indent=2,ensure_ascii=False)
    path=HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==json.loads(data)
    else:
        path.write_text(data+"\n",encoding="utf-8")
    print("2179 independent PASS", hashlib.sha256(data.encode()).hexdigest()[:12])
