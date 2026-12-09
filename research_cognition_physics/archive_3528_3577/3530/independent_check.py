"""Finite-distance TT timing cross spectrum. No observational residuals or posterior samples are fitted."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIGHT_SECONDS_PER_PC = 3.085677581491367e16/299792458
FREQUENCIES_NHZ = (3.,10.,30.)


def kernel(y):
    if abs(y)<0.5:
        term = 1.
        total = 0j
        for n in range(30):
            total += 3.*term/((n+1)*(n+2)*(n+3))
            term *= (2j*y)/(n+1)
        return total
    z = 1j*y
    return 3/16*(-4/z-4/z**2+2*(cmath.exp(2*z)-1)/z**3)


def pair(y1,y2):
    return .5-kernel(-y1)-kernel(y2)+kernel(y2-y1)


def sky_quadrature(y1,y2):
    # Independently evaluate the product before angular integration.
    m = max(1, math.ceil(max(abs(y1),abs(y2))/2.5))
    x,w = np.polynomial.legendre.leggauss(12)
    u = (2*np.arange(m)[:,None]+1+x)/m
    product = np.expm1(-1j*y1*u)*np.expm1(1j*y2*u)
    return (3/(16*m))*np.sum((2-u)**2*product*w)


def transfer(f,span):
    # Ratio of summed sine/cosine squared norms after fitting phase, spin, spin derivative.
    x,w = np.polynomial.legendre.leggauss(80)
    basis = np.polynomial.legendre.legvander(x,2)
    sine_cos = np.exp(1j*math.pi*f*span*x)
    coeff = (basis.T@(w*sine_cos)) * (np.arange(3)+.5)
    return .5*np.dot(w,abs(sine_cos-basis@coeff)**2)


def calculation():
    timing = dict(xA_ls=1.415032,xB_ls=1.5161,e=.0877775,sin_i=.99974,
                  parallax_distance_pc=735.,distance_width_pc=60.,separation_box_ls=3.3,
                  epoch_start_mjd=52760,epoch_end_mjd=53736,A_toas=131416,B_toas=507)
    nominal = (timing["xA_ls"]+timing["xB_ls"])*(1+timing["e"])/timing["sin_i"]
    d0 = timing["parallax_distance_pc"]*LIGHT_SECONDS_PER_PC
    dmin = (timing["parallax_distance_pc"]-timing["distance_width_pc"])*LIGHT_SECONDS_PER_PC
    sep = timing["separation_box_ls"]
    assert nominal<sep
    rows = []
    for fnhz in FREQUENCIES_NHZ:
        f = fnhz*1e-9
        omega = 2*math.pi*f
        y1 = omega*d0
        # A physically different pair with identical angular separation, one pc apart radially.
        y2 = y1+omega*LIGHT_SECONDS_PER_PC
        cross = pair(y1,y2)
        for a,b in [(y1,y2),(y1,y1)]:
            assert abs(pair(a,b)-sky_quadrature(a,b))<5e-12
            assert abs(pair(a,b)-pair(b,a).conjugate())<5e-13
        # At any allowed D1, D2 with endpoint separation <= sep:
        # |p1-p2| angle <= 2 asin(sep/(2 Dnear)); Dfar/Dnear <= 1+sep/Dnear.
        # The maximum of Dnear*2 asin(sep/(2 Dnear)) is at the lower allowed Dnear.
        y_near_min = omega*dmin
        y_theta_bound = omega*(dmin+sep)*2*math.asin(sep/(2*dmin))
        delta_response = 3*y_theta_bound+omega*sep/2
        auto_bound = 1.5/y_near_min**2+.75/y_near_min**3
        bound = 6*delta_response + auto_bound
        span = (timing["epoch_end_mjd"]-timing["epoch_start_mjd"])*86400.
        rows.append(dict(f_nHz=fnhz,radial_baseline_pc=1.,radial_cross_re=cross.real,
                         radial_cross_im=cross.imag,colocated_auto=pair(y1,y1).real,
                         full_complex_binary_error_from_one_bound=bound,
                         uniform_window_postfit_power_fraction=transfer(f,span)))
    return dict(measured_geometry_inputs=timing,nominal_apastron_separation_ls=nominal,
                illustrative_isotropic_unpolarized_TT=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculation()
    out=HERE/"independent_results.json"
    if args.check:
        old=json.loads(out.read_text(encoding="utf-8"))
        assert result["measured_geometry_inputs"]==old["measured_geometry_inputs"]
        assert math.isclose(old["nominal_apastron_separation_ls"],result["nominal_apastron_separation_ls"],rel_tol=1e-14)
        for a,b in zip(result["illustrative_isotropic_unpolarized_TT"],old["illustrative_isotropic_unpolarized_TT"],strict=True):
            assert a.keys()==b.keys()
            np.testing.assert_allclose(list(a.values()),list(b.values()),rtol=1e-11,atol=2e-13)
        print("3530 independent finite-distance spectra, exchange sign and timing-window checks passed")
    else:
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
