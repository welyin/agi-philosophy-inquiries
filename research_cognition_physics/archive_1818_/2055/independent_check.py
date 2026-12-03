"""A circular coplanar response of the real J0337 triple to a differential passive force."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DAY = 86400
C = 299792458
GM_SUN = 1.3271244e20  # IAU 2015 nominal solar mass parameter, m^3/s^2


def calculate():
    # J0337 rounded orbital elements consistent with Voisin et al. 2025, Table E.1.
    inner_period, outer_period = 1.6294*DAY, 327.255*DAY
    mp, mi, mo = 1.438, .1976, .4102
    inc = math.radians(39.25)
    n, o = 2*math.pi/inner_period, 2*math.pi/outer_period
    w = n-o
    radius=(GM_SUN*(mp+mi+mo)/o**2)**(1/3)
    g_ext=GM_SUN*mo/radius**2
    accel=g_ext*1e-6
    response=np.array([[-w**2-3*n**2,-2*n*w],[-2*n*w,-w**2]])
    radial,tangent=np.linalg.solve(response,[accel,-accel])
    np.testing.assert_allclose(response @ [radial,tangent],[accel,-accel],rtol=3e-12,atol=0)
    projected_scale=mi/(mi+mp)*math.sin(inc)/C
    high=(radial+tangent)/2*projected_scale
    low=(radial-tangent)/2*projected_scale
    # Verify the signed sideband identity in the observer's fixed in-plane direction.
    t=np.linspace(0,3*outer_period,1024)
    direct=projected_scale*(radial*np.cos(w*t)*np.cos(n*t)-tangent*np.sin(w*t)*np.sin(n*t))
    np.testing.assert_allclose(direct,high*np.cos((2*n-o)*t)+low*np.cos(o*t),atol=3e-18,rtol=0)
    # Reduced anomalous coupling in a reciprocal pair potential.
    def relative(p, i, source):
        return source*(p-i)/(1+source*i)
    assert relative(.4,0.,0.)==0
    assert abs(relative(.4,0.,.01)-.004)<1e-14
    return {"circular_inputs":{"inner_days":1.6294,"outer_days":327.255,"solar_masses":[mp,mi,mo],
                               "inclination_degrees":39.25,"delta":1e-6},
            "orbital_outer_radius_m":round(radius), "outer_acceleration_m_s2":round(g_ext,10),
            "polarization_rotating_radial_m":round(float(radial),4),
            "polarization_rotating_tangential_m":round(float(tangent),4),
            "high_sideband_period_hours":round(2*math.pi/(2*n-o)/3600,7),
            "signed_high_and_low_delay_ns": [round(float(q*1e9),5) for q in (high,low)],
            "published_2018_postfit_injection_ns_approx":30,
            "published_2025_conditional_abs_delta_95pct_ppm":{"planet":1.5,"achromatic_red_noise":2.3},
            "corresponding_circular_differential_acceleration_upper_m_s2":
                [float(f"{g_ext*d*1e-6:.7g}") for d in (1.5,2.3)],
            "reciprocal_scalar_witness_same_pair_other_source": [0,.004]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(calculate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        if out.read_bytes().replace(b"\r\n",b"\n")!=payload:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(payload)
    print("2055 independent source substitution verified",hashlib.sha256(payload).hexdigest()[:12])
