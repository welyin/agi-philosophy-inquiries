"""Two receive paths, one local clock; finite-width windows and a late optical hold."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def beta(gamma):
    return math.sqrt((gamma-1)*(gamma+1))/gamma


def gamma(beta_value):
    return 1/math.sqrt((1-beta_value)*(1+beta_value))


def finite_beta_radius():
    # All time bounds are in the observed centroid time interval T0.
    interval_error=3e-6
    acceleration=4e-5  # upper bound on |d beta/dt| * T0 between recoils
    width=.02
    impulse=1e-6  # sum of rapidity kicks over the full window including pulse tails
    tmin,tmax=1-interval_error,1+interval_error
    pulse=(acceleration*width**2+2*impulse*width)/tmin
    edge=acceleration*tmax/2+impulse
    return interval_error+pulse+edge


def ratio_box(gammas_low,gammas_high,radius):
    def difference(speeds):
        b0,b1=map(beta,speeds)
        return gamma(b1-radius)-gamma(b0+radius),gamma(b1+radius)-gamma(b0-radius)
    dlo,dhi=difference(gammas_low),difference(gammas_high)
    assert dhi[0]>0
    return [dlo[0]/dhi[1],dlo[1]/dhi[0]]


def finite_profile():
    # Two finite emitted pulse distributions, equal in both paths. y/c is
    # a quadratic; choosing unequal widths makes the centroid correction visible.
    d=[.01,.02]
    b=.5
    acceleration=4e-5
    def y(t): return .2+b*t+.5*acceleration*t*t
    centres=[0.,1.]
    ends=[]
    for t,half_width in zip(centres,d):
        ts=[t-half_width,t+half_width]
        ends.append([sum(x+y(x) for x in ts)/2,sum(x+4-y(x) for x in ts)/2])
    direct=ends[1][0]-ends[0][0]
    reflected=ends[1][1]-ends[0][1]
    measured=(direct-reflected)/(direct+reflected)
    real=(y(1)-y(0))
    assert abs(measured-real-.5*acceleration*(d[1]**2-d[0]**2))<1e-12
    return measured,real


def nround(x):
    if isinstance(x,float): return round(x,12)
    if isinstance(x,list): return [nround(y) for y in x]
    if isinstance(x,dict): return {k:nround(v) for k,v in x.items()}
    return x


def calculate():
    prior=json.loads((HERE/"../../archive_1855_1892/1865/results.json").read_text(encoding="utf-8"))
    ratio=prior["static"]["K"]
    lows=[1.05,1.15,1.25]
    rad=finite_beta_radius()
    rows={}
    for name,offset in [("A",.010),("B",-.006)]:
        highs=[(lo+offset)/ratio for lo in lows]
        # One delayed optical branch in the flat coasting competitor; U is unchanged.
        drifts=[]
        for lo,apparent in zip(lows,highs):
            real=beta(lo+offset)
            target=beta(apparent)
            drift=2*(real-target)/(1+target)
            direct=1+real
            other=1-real+drift
            assert abs((direct-other)/(direct+other)-target)<1e-14
            drifts.append(drift)
        boxes=[]
        for i,j in [(0,1),(1,2),(0,2)]:
            bounds=ratio_box([lows[i],lows[j]],[highs[i],highs[j]],rad)
            assert 1<bounds[0]<ratio<bounds[1]
            boxes.append({"low_launch_indices":[i+1,j+1],"motion_ratio_interval":bounds})
        rows[name]={"gamma_H":highs,"flat_actual_gamma_H":[lo+offset for lo in lows],
                    "uncompensated_reflected_delay_drift_over_actual_emission_interval":drifts,
                    "finite_interval_estimators":boxes}
    measured,actual=finite_profile()
    return nround({"independent_registered_target_clock_ratio":ratio,"lower_gamma_launches":lows,
                   "beta_error_per_gate":rad,"finite_pulse_example_secant_measured_actual":[measured,actual],
                   "materials":rows})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n"
    fn=HERE/"independent_results.json"
    if args.check:
        if json.loads(fn.read_text(encoding="utf-8"))!=json.loads(raw):
            raise SystemExit("finite radar results differ")
    else:
        fn.write_text(raw,encoding="utf-8")
    print("2139 independent",hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
