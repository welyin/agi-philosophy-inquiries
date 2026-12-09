"""BeEST primary-line interaction contrast and single-pixel EC window check."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def table_test(info):
    mu=np.array(info["means_eV"])
    s=np.array(info["rms_eV"])
    precision=0.5*10.0**(-np.array(info["decimal_places"]))
    forecast=mu[1]+mu[2]-mu[0]
    d=mu[3]-forecast
    smax=sum(s)
    minmean=d-sum(precision)
    maxspread=sum(s+precision)
    # At most k of the 15 residuals are <= 0, by the one-sided second moment inequality.
    count_floor=lambda center,spread:15-int(np.floor(15*spread**2/(spread**2+center**2)))
    return {"LES_forecast_eV":forecast,"reported_LES_eV":mu[3],"LES_minus_forecast_eV":d,
        "GS_KL_gap_eV":mu[0]-mu[1],"ES_KL_gap_eV":mu[2]-mu[3],
        "rms_about_mean_bounds_eV":[max(0.,2*max(s)-sum(s)),smax],
        "rms_about_zero_bounds_eV":[np.hypot(d,max(0.,2*max(s)-sum(s))),np.hypot(d,smax)],
        "positive_pixel_count_floor_as_printed":count_floor(d,smax),
        "rounded_lower_mean_eV":minmean,"rounded_upper_spread_eV":maxspread,
        "positive_pixel_count_floor_allow_rounding":count_floor(minmean,maxspread),
        "free_kinematic_mixed_term_bound_eV":info["excitation_energy_eV_from_round2166"]*info["illustrative_shell_gap_max_eV"]/(1e6*info["atomic_rest_MeV"]),
        "shell_branch_interaction_with_unchanged_training_eV":d}


def nnfit(x,y,center,sigma,degree,edges):
    # Nonnegative coefficients of a Bernstein polynomial ensure nonnegative continuum
    # throughout the window. Enumerating active faces is exact for this small NNLS.
    z=(x-edges[0])/(edges[1]-edges[0])
    continuum=[1-z,z] if degree==1 else [(1-z)**2,2*z*(1-z),z*z]
    X=np.stack([np.exp(-.5*((x-center)/sigma)**2),*continuum],axis=1)
    weight=1/np.sqrt(np.maximum(y,1))
    X=X*weight[:,None]
    target=y*weight
    full=np.linalg.lstsq(X,target,rcond=None)[0]
    if np.min(full)>=0:
        return float(sum((X@full-target)**2))
    best=float(target@target)
    for size in range(1,X.shape[1]):
        for cols in itertools.combinations(range(X.shape[1]),size):
            reduced=X[:,cols]
            beta=np.linalg.lstsq(reduced,target,rcond=None)[0]
            if min(beta)>=0:
                best=min(best,float(sum((reduced@beta-target)**2)))
    return best


def calculate(cfg):
    table=table_test(cfg["kim"])
    rows=np.array(cfg["smolsky"]["rows"])
    sigma=np.hypot(cfg["kim"]["doppler_sigma_eV"],cfg["kim"]["L_sigma_eV"])
    profiles=[]
    for edges in cfg["smolsky"]["windows_eV"]:
        data=rows[(rows[:,0]>=edges[0])&(rows[:,0]<edges[1])]
        x,y=data[:,:2].T
        for degree in [1,2]:
            centers=np.linspace(24,38,701)
            evaluate=lambda v:nnfit(x,y,v,sigma,degree,edges)
            scores=np.array([evaluate(v) for v in centers])
            j=int(np.argmin(scores))
            pred=evaluate(table["LES_forecast_eV"])
            stated=evaluate(table["reported_LES_eV"])
            profiles.append({"range_eV":edges,"background_degree":degree,"bins":len(data),
                             "EC_count":int(sum(y)),"laser_count_separate":int(sum(data[:,2])),
                             "best_center_eV":centers[j],"best_score":scores[j],
                             "score_at_prediction_minus_best":pred-scores[j],
                             "score_at_published_minus_best":stated-scores[j],
                             "score_prediction_minus_published":pred-stated})
    return {"table_I":table,"single_pixel_L_ES_sigma_eV":sigma,"single_pixel_profiles":profiles}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-7,rtol=1e-9))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-csv",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_csv:
        assert hashlib.md5(args.source_csv.read_bytes()).hexdigest()==cfg["smolsky"]["archive_md5"]
        raw=np.loadtxt(args.source_csv,delimiter=",",skiprows=1)
        lo,hi=cfg["smolsky"]["range_eV"]
        assert np.array_equal(raw[(raw[:,0]>=lo)&(raw[:,0]<hi)],np.array(cfg["smolsky"]["rows"]))
    result=calculate(cfg)
    output=HERE/"results.json"
    if args.check:
        assert close(result,json.loads(output.read_text(encoding="utf8")))
        print("3808 BeEST same-chip closure and released EC spectra reproduced")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
