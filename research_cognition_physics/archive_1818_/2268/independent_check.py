"""Compare two independently defined statistics of the published AFS recording."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path


# Force pN; fitted lifetimes (native and unfolded) and their fit s.e.m. in seconds;
# normalized long-component fraction and its fit s.e.m.
ROWS = [
    ("14.3","15.8",".4",".328",".012",".045",".005"),
    ("15.6","3.06",".02","1.494",".008",".67",".02"),
    ("16.9",".445",".010","8.62",".15",".981",".013"),
]


def r(x):
    return round(float(x),10)


def pdf_area(height):
    return height*F("6.83646")/(height*F("6.83646")+(1-height)*F("6.67477"))


def readouts(row,scale):
    force,n,dn,u,du,h,dh = map(F,row)
    p = (u/(n+u),(u-scale*du)/(u-scale*du+n+scale*dn),(u+scale*du)/(u+scale*du+n-scale*dn))
    return p,(h,h-scale*dh,h+scale*dh)


def interpolation(read, convert):
    results=[]
    for choices in itertools.product((1,2),repeat=5):
        il,im,ih,pl,ph = choices
        x=[convert(row[1][i]) for row,i in zip(read,(il,im,ih))]
        z=(x[1]-x[0])/(x[2]-x[0])
        assert 0<z<1
        results.append((1-z)*read[0][0][pl]+z*read[2][0][ph])
    return [r(min(results)),r(max(results))]


def main_results():
    observed=[readouts(row,1) for row in ROWS]
    n,u,h=map(float,(ROWS[1][1],ROWS[1][3],ROWS[1][5]))
    k,p=1/n+1/u,u/(n+u)
    def average_from_u(m):
        # All frames, including the first frame at t=0, sampled at 60 Hz.
        return p+(1-p)*math.expm1(-k*m/60)/(m*math.expm1(-k/60))
    last=1
    while average_from_u(last+1)>=h:
        last+=1
    assert average_from_u(last)>=h>average_from_u(last+1)
    # Remove complete intervals and count all remaining endpoint exposure.
    def missing(max_unfold_to_native):
        pin=max_unfold_to_native*u/(n+max_unfold_to_native*u)
        return (h-pin)/(1-pin)
    obs_two=[readouts(row,2) for row in ROWS]
    x=[row[1][0] for row in observed]
    c=[row[0][0] for row in observed]
    middle=c[0]+(c[2]-c[0])*(x[1]-x[0])/(x[2]-x[0])
    assert interpolation(obs_two,lambda z:z)[0]>obs_two[1][0][2]
    return {
      "reported_force_pN":[14.3,15.6,16.9],
      "dwell_implied_time_fraction_central_one_width_low_high":[list(map(r,z[0])) for z in observed],
      "Gaussian_reported_long_component_and_one_width":[[r(z[1][0]),r(z[1][0]-z[1][1])] for z in observed],
      "heldout_mid_threshold_fraction_trained_on_endpoints":r(middle),
      "one_width_affine_prediction":interpolation(observed,lambda z:z),
      "two_width_affine_prediction_and_measured_interval":[interpolation(obs_two,lambda z:z),list(map(r,obs_two[1][0][1:]))],
      "one_width_if_reported_as_normalized_heights_converted_to_areas":interpolation(observed,pdf_area),
      "mid_minimum_discarded_time_fraction_equal_pairs_or_count_imbalance_1_given_10_each":
           [r(missing(1)),r(missing(1.1))],
      "mid_CTMC_all_U_start_last_num_frames_whose_mean_reaches_point67_at_60Hz":last,
      "mid_CTMC_one_minute_possible_mean_range":[r(p-(average_from_u(3600)-p)*p/(1-p)),r(average_from_u(3600))],
      "mid_relaxation_rate_per_s":r(k),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    raw=(json.dumps(main_results(),indent=2,ensure_ascii=False)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if opts.check:
        if path.read_bytes()!=raw: raise SystemExit("independent results differ")
    else: path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
