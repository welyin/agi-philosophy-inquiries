"""Port fluctuation tolerance and an all-launches, bounded geometric readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def compute():
    prev=json.loads((HERE.parent/"2454/results.json").read_bytes())
    cfg=json.loads((HERE.parent/"2454/inputs.json").read_bytes())
    setpoint=json.loads((HERE/"inputs.json").read_bytes())
    ne,nt,nu,nv=cfg["test_occupations"]
    pe,pt=prev["optical_to_each_receiver"],prev["other_visible_to_each_receiver"]
    v=prev["rows"][0]["equilibrium_number_change_variance"]
    dv=cfg["variance_calibration_absolute_error"]
    vscale=2*cfg["equilibrium_occupation"]*(1+cfg["equilibrium_occupation"])
    lo,hi=max(pe+pt,(v-dv)/vscale),min(1.,(v+dv)/vscale)
    assert 0<lo<hi
    nb=lambda c:(pe*ne+pt*nt+(c-pe-pt)*nv)/c
    band=sorted([nb(lo),nb(hi)])
    j=setpoint["initial_shell"]
    d=setpoint["body_units"]
    f=math.comb(d,j-1)/math.comb(d,j)
    critical=f*nu/(1+(1-f)*nu)
    assert critical < band[0] <= band[1] < nu
    k=v/vscale
    a=k*nb(k)*(1+nu)
    b=k*nu*(1+nb(k))
    s=1+a+b
    h=math.sqrt(s*s-4*a*b)
    delta=2*(a-f*b)/(h*(s+h))
    contrast=math.erf(setpoint["mechanical_shift_over_width"]/math.sqrt(2))
    q=0.5*(1+delta*contrast)
    alpha=0.005
    narea=math.ceil(math.log(1/alpha)/(2*(q-.5)**2))
    var=a+b+(a-b)**2
    nport=math.ceil((1-alpha)*var/(alpha*(a-b)**2))
    return dict(round=2455,negative_transfer_capacity=round(f,12),
                sign_reversal_bath_occupation_interval=[round(critical,12),nu],
                compatible_bath_occupation_with_noise_error_only=[round(x,12) for x in band],
                central_all_launches_above_area_midpoint=round(q,12),
                sufficient_iid_area_trials_one_sided_half_percent=narea,
                sufficient_iid_port_trials_one_sided_half_percent=nport)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay=parser.parse_args().check
    result=compute()
    p=HERE/"resolution_results.json"
    if replay or p.exists():
        assert json.loads(p.read_bytes())==result
    else:
        p.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2455 resolution",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
