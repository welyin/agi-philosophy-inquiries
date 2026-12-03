"""Unknown nonnegative null flux, finite windows and a material ruler in both frames."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def fields(u, amplitude, kappa):
    x = math.cos(u)
    phi = 1 + amplitude*x
    kinetic = amplitude**2 * math.sin(u)**2
    curvature = kappa * kinetic
    second_phi_square = -2*amplitude*x-2*amplitude**2*math.cos(2*u)
    return kinetic, curvature, second_phi_square-phi*phi*curvature


def interval(peak_sign, half_width, amplitude, kappa):
    def fourier(degree):
        z = degree * half_width
        return peak_sign**degree * math.sin(z)/z
    m1 = fourier(1)
    m2 = (1+fourier(2))/2
    m3 = (3*fourier(1)+fourier(3))/4
    m4 = (3+4*fourier(2)+fourier(4))/8
    kinetic = amplitude**2 * (1-m2)
    phi2kin = amplitude**2 * (1+2*amplitude*m1+amplitude**2*m2-m2-2*amplitude*m3-amplitude**2*m4)
    curvature = kappa*kinetic
    q = -2*amplitude*m1-2*amplitude**2*fourier(2)-kappa*phi2kin
    center = 0 if peak_sign==1 else math.pi
    count=2048
    measured = [fields(center+half_width*((2*i+1)/count-1),amplitude,kappa) for i in range(count)]
    for k, analytic in enumerate((kinetic,curvature,q)):
        assert abs(sum(row[k] for row in measured)/count-analytic)<6e-9
    return kinetic,curvature,q


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(i) for k,i in x.items()}
    if isinstance(x,list):
        return [tidy(i) for i in x]
    if isinstance(x,float):
        return float(f"{x:.10g}") if abs(x)>1e-14 else 0.0
    return x


def calculate():
    kappa = .1
    amp=.5
    cases=[]
    for h in (.2,.1,.05):
        peak, trough = (interval(i,h,amp,kappa) for i in (1,-1))
        a_max=1.1/kappa
        hi=(a_max*peak[1]-peak[0])/(-peak[2])
        lo=(trough[0]-a_max*trough[1])/trough[2]
        assert lo<0<hi and trough[2]>0>peak[2]
        cases.append({"half_width":h,"window_kinetic":peak[0],"window_curvature":peak[1],
                      "Q_at_peak_window":peak[2],"Q_at_trough_window":trough[2],
                      "lower_bound":lo,"upper_bound":hi})
    # Exact all-u degeneracy under a change in kappa with added nonnegative null flux.
    k2=.08
    nonnegative=[]
    for i in range(2001):
        u=-.25+i*(math.pi+.5)/2000
        kinetic, curvature, _=fields(u,amp,kappa)
        j=(1/k2-1/kappa)*curvature
        nonnegative.append(j)
        assert j>=0 and abs(k2*(kinetic+j)-curvature)<1e-12
    phi=1.4
    xi=.2
    F=1-kappa*xi*phi**2
    area_jordan=2.3
    rod_mass=1.9
    area_einstein=F*area_jordan
    rod_einstein=rod_mass/math.sqrt(F)
    assert abs(area_jordan*rod_mass**2-area_einstein*rod_einstein**2)<1e-14
    return tidy({"round":2494,"role":"independent","units":"dimensionless u and calibrated scalar/source units",
                 "true_kappa":kappa,"extrema_curvatures":[0,0],
                 "extrema_Q":[-2*amp*(1+amp),2*amp*(1-amp)],
                 "finite_windows_with_a_max_1p1_over_true_kappa":cases,
                 "same_curvature_with_kappa":k2,"required_positive_flux_over_scalar_kinetic":kappa/k2-1,
                 "conformal_frame_example":{"F":F,"area_J":area_jordan,"area_E":area_einstein,
                 "dimensionless_area_with_transformed_rod":area_einstein*rod_einstein**2,
                 "dimensionless_area_with_different_constant_rod":area_einstein*rod_mass**2}})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=(json.dumps(calculate(),sort_keys=True,indent=2)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=out:
            raise SystemExit("2494 independent mismatch")
    else:
        path.write_bytes(out)
    print("2494 independent",hashlib.sha256(out).hexdigest()[:12])


if __name__=="__main__":
    main()
