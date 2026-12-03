"""A finite ring bounds its own positive total source at fixed free-shear budget."""
import argparse
import hashlib
import json
from pathlib import Path

from check import estimates, simulate

HERE=Path(__file__).resolve().parent


def summary():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    n,r,d=cfg["stations"],cfg["station_radius"],cfg["core_offset"]
    q=(d/r)**n
    alpha=r**2*cfg["station_shear_error"]+cfg["free_shear_bound"]*r**n/(1-r**n)
    beta=q/(1-q)+n*q/(1-q)**2
    assert beta<1
    rows=[]
    for energy,phase in ((cfg["calibration_energy"],.2),(cfg["holdout_energy"],1.91)):
        z,data,w,_=simulate(cfg,energy,phase)
        moments,_=estimates(z,data,cfg)
        center=-moments[0].real
        interval=(max(0.,(center-alpha)/(1+beta)),(center+alpha)/(1-beta))
        assert interval[0]<=sum(w)<=interval[1]<cfg["geometry_weight_budget"]
        rows.append([round(a,12) for a in interval])
    return {"round":2460,"source_total_intervals":rows,"source_alias_fraction_bound":round(beta,12)}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    replay=cli.parse_args().check
    result=summary()
    dest=HERE/"normalization_results.json"
    if replay or dest.exists():
        assert result==json.loads(dest.read_bytes())
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2460 total",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
