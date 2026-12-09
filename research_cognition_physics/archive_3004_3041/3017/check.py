"""Infer two static clock/space factors from finite-momentum frequency differences."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def gap(lapse, optical, momentum, lower, upper):
    e0, e1 = np.hypot(lapse*np.array([lower,upper]),optical*momentum)
    return lapse**2*(upper**2-lower**2)/(e1+e0)


def recover(frequency, optical, momentum, lower, upper):
    m, M = lower, upper
    diff = M**2-m**2
    radicand = frequency**2*m*m*M*M + diff**2*(optical*momentum)**2
    y = (frequency**2*(m*m+M*M) + 2*frequency*np.sqrt(radicand))/diff**2
    return np.sqrt(y)


def corners(centers,errors):
    return itertools.product(*[(v-e,v+e) for v,e in zip(centers,errors)])


def compute(c):
    bands=json.loads((HERE/c["band_calibration"]).read_bytes())
    exchange=json.loads((HERE/c["exchange_clock"]).read_bytes())
    stress=json.loads((HERE/c["stress"]).read_bytes())
    assert exchange["assisted_gaps_A_M_B"][2]==c["dimer_resolved_gap"]
    p1=np.sin(np.pi*bands["calibration_axis_angle_in_pi"])
    p2=np.linalg.norm(np.sin(np.pi*np.array(bands["late_momentum_in_pi"])))
    low,middle,high=c["reference_masses"]
    b0=c["dimer_lower_inertial_mass"]
    b1=b0+c["dimer_resolved_gap"]
    r=c["optical_frequency_ratio"]
    mass_err=c["mass_halfwidth"]
    dp=c["reference_p_error"]
    dr=c["frequency_ratio_halfwidth"]
    rows={}
    for n in c["alternative_lapses"]:
        omega=gap(n,r,p1,low,middle)
        n_est=recover(omega,r,p1,low,middle)
        np.testing.assert_allclose(n_est,n)
        extrema=[recover(*entry) for entry in corners([omega,r,p1,low,middle],
                              [c["moving_line_halfwidth"],dr,dp,mass_err,mass_err])]
        lo,hi=min(extrema),max(extrema)
        holdout={}
        for name,m,M in (("same_material",middle,high),("second_material",b0,b1)):
            ranges=[gap(v,*point) for v in (lo,hi)
                    for point in corners([r,p2,m,M],[dr,dp,mass_err,mass_err])]
            holdout[name]={"ideal":gap(n,r,p2,m,M),"range":[min(ranges),max(ranges)]}
        station_scale=n/r
        assert lo<=n<=hi
        chi=1+c["candidate_mass_drift_fraction"]
        for m,M in ((low,middle),(b0,b1)):
            np.testing.assert_allclose(gap(chi*n,r,p2,m/chi,M/chi),gap(n,r,p2,m,M))
        competitor=gap(n,r,p2,b0,b1+c["additional_spectator_mass_shift_coefficient"]*(station_scale-1))
        rows[str(n)]={"train":omega,"recovered_lapse_range":[lo,hi],"spatial_scale_range":[lo/(r+dr),hi/(r-dr)],
                      "holdouts":holdout,"second_material_extra_response":competitor}
    a,b=(rows[str(n)] for n in c["alternative_lapses"])
    assert b["holdouts"]["second_material"]["range"][0] > a["holdouts"]["second_material"]["range"][1]+2*c["moving_line_halfwidth"]
    assert b["second_material_extra_response"]>b["holdouts"]["second_material"]["range"][1]+c["moving_line_halfwidth"]
    stress_signal={}
    for u in (.1,.4):
        D=sum(part[0]/(1+u/lmb[0]**2)**2 for part,lmb in
              [(stress["D_g"],stress["lambda_g_GeV"]),(stress["D_q"],stress["lambda_q_GeV"])])
        value=-u*D/(2*.93827209**2)
        stress_signal[str(u)]={"compressed_spatial_probe_per_equal_photon_response":value}
    return {"settings":rows,"train_reference_momentum":p1,"holdout_reference_momentum":p2,"proton_stress":stress_signal}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-11,rtol=1e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=cli.parse_args()
    out=compute(json.loads((HERE/"inputs.json").read_bytes()))
    f=HERE/"results.json"
    if args.write:
        with f.open("x",encoding="utf8") as target:
            target.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    else:
        compare(out,json.loads(f.read_bytes()))
        print("3017: optical degeneracy, lapse inversion, matter and independent stress readouts verified")
