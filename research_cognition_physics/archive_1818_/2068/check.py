"""Microlensing arc transfer and an independent bound on a public flux-excess ratio."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def polar(angle, eta):
    return cmath.rect(1/eta, math.radians(angle))


def fit_points(data, sign):
    ep = data["epochs"][:2]
    return [polar(ep[0]["axis_deg"][0], ep[0]["eta_rho_over_u"][0]),
            sign * polar(ep[1]["axis_deg"][0], ep[1]["eta_rho_over_u"][0])]


def centre(epoch):
    points = epoch["jd_minus_2458000"]
    return (points[0]+points[-1])/2


def disc_radius(epoch, widths):
    ang, dang = epoch["axis_deg"]
    eta, deta = epoch["eta_rho_over_u"]
    ref = polar(ang, eta)
    return max(abs(polar(ang + widths*dang, eta + side*widths*deta) - ref) for side in (-1, 1))


def trajectory(data, sign, target, widths, gaia):
    ep = data["epochs"][:2]
    one, two = fit_points(data, sign)
    timing = data["budget"]["extra_date_days"]
    first, second = map(centre, ep)
    q = (target-first)/(second-first)
    mid = one+(two-one)*q
    windows = [[e["jd_minus_2458000"][0]-timing, e["jd_minus_2458000"][-1]+timing] for e in ep]
    corners = list(itertools.product(*windows, [target-timing, target+timing]))
    fractions = [(t-a)/(b-a) for a,b,t in corners]
    ra, rb = [disc_radius(e, widths) for e in ep]
    radius = max(abs(1-x)*ra+abs(x)*rb+abs(x-q)*abs(two-one) for x in fractions)
    product_bound = (max(abs(t-a) for a,b,t in corners) * max(abs(t-b) for a,b,t in corners))
    if gaia:
        radius += data["budget"]["observer_offset_in_stellar_radii"]
    pre_acceleration = radius
    radius += data["budget"]["relative_accel_per_day2"]*product_bound/2
    distance = abs(mid)
    assert radius < distance
    angle = math.degrees(cmath.phase(mid)) % 180
    da = math.degrees(math.asin(radius/distance))
    return {"central_axis_deg":angle, "central_eta":1/distance,
            "axis_box_deg":[angle-da,angle+da], "eta_box":[1/(distance+radius),1/(distance-radius)],
            "distance_box":[distance-radius,distance+radius], "radius":radius,
            "radius_without_accel":pre_acceleration, "central_distance":distance,
            "accel_time_factor_days2":product_bound/2}


def observed_flux(data):
    mags = [row["G"] for row in data["gaia"]]
    def ratio(m):
        far, near, base = [10**(-.4*(g-14)) for g in m]
        return (near-base)/(far-base)
    e = data["budget"]["G_magnitude_allowance_per_read"]
    corners = [ratio([m+a for m,a in zip(mags, offsets)]) for offsets in itertools.product((-e,e),repeat=3)]
    return ratio(mags), [min(corners),max(corners)]


def shape_independent_upper(data, sign, widths):
    far, near = [trajectory(data, sign, row["jd_minus_2458000"], widths, True)
                 for row in data["gaia"][:2]]
    s_max = far["distance_box"][1]
    s_min, near_max = near["distance_box"]
    assert far["distance_box"][0] > 1
    rho_max = data["budget"]["max_rho_in_Einstein_radii"]
    ab_min, ab_max = data["budget"]["baseline_magnification"]
    # rho A_near <= sqrt(2)/s_near + 3 rho^2 (s_near+1)/8; rho A_far >= 1/s_far.
    # Dropping the negative baseline term in the numerator makes this bound uniform for 0<rho<=rho_max.
    denom = 1/s_max - rho_max*ab_max
    assert ab_min > 0 and denom > 0
    upper = (math.sqrt(2)/s_min + 3*rho_max**2*(near_max+1)/8)/denom
    return {"near_distance_box":near["distance_box"],"far_distance_box":far["distance_box"],
            "upper_flux_excess_ratio":upper}


def uniform_disc(s, rho, n):
    # Integrate the exact point-lens magnification across a uniform stellar disk.
    # The sine substitution makes the angular tangent endpoint regular from outside.
    nodes, weights = leggauss(n)
    x = (nodes+1)*math.pi/4
    phmax = math.pi if s<=1 else math.asin(1/s)
    phi = phmax*np.sin(x)
    w = weights*(math.pi/4)*phmax*np.cos(x)
    half = np.sqrt(np.maximum(0, 1-(s*np.sin(phi))**2))
    left = np.maximum(0,s*np.cos(phi)-half)
    right = s*np.cos(phi)+half
    def primitive(y):
        return y*np.sqrt(4+(rho*y)**2)/(2*rho)
    return 2/math.pi*np.dot(w,primitive(right)-primitive(left))


def feasible_example(data, example):
    z1,z2 = [polar(a,e) for a,e in zip(example["axis_deg"],example["eta"])]
    t1,t2 = map(centre,data["epochs"][:2])
    def locate(t):
        return z1+(t-t1)/(t2-t1)*(z2-z1)
    def amplitude(t,n):
        return uniform_disc(abs(locate(t)),example["rho"],n)
    t_far,t_near,t_base = [row["jd_minus_2458000"] for row in data["gaia"]]
    def ratio_at_order(n):
        baseline = amplitude(t_base,n)
        assert 1 <= baseline <= data["budget"]["baseline_magnification"][1]
        return (amplitude(t_near,n)-baseline)/(amplitude(t_far,n)-baseline)
    rat = ratio_at_order(72)
    finer = ratio_at_order(144)
    assert abs(finer-rat)<1e-7
    third = locate(centre(data["epochs"][2]))
    return {"angle":math.degrees(cmath.phase(third))%180,"eta":1/abs(third),
            "excess_ratio":rat}


def run(data):
    third=data["epochs"][2]
    output={}
    flux, flux_box=observed_flux(data)
    for sign in (1,-1):
        z=trajectory(data,sign,centre(third),2,False)
        phot=shape_independent_upper(data,sign,2)
        angle,error = third["axis_deg"]
        offset=abs((z["central_axis_deg"]-angle+90)%180-90)
        # Minimal shift from the central extrapolation to the observed unoriented cone.
        shift=z["central_distance"]*math.sin(math.radians(max(0.,offset-2*error)))
        minimum_accel=max(0.,shift-z["radius_without_accel"])/z["accel_time_factor_days2"]
        output[str(sign)]={"third_epoch":z,"gaia_bound":phot,
                           "required_accel_for_third_axis_per_day2":minimum_accel}
    assert output["-1"]["third_epoch"]["axis_box_deg"][1] < third["axis_deg"][0]-2*third["axis_deg"][1]
    assert output["-1"]["gaia_bound"]["upper_flux_excess_ratio"] < flux_box[0]
    ref={"axis_deg":[e["axis_deg"][0] for e in data["epochs"][:2]],
         "eta":[e["eta_rho_over_u"][0] for e in data["epochs"][:2]],"rho":.032}
    central=feasible_example(data,ref)
    compatible=feasible_example(data,data["example_uniform"])
    assert flux_box[0] <= compatible["excess_ratio"] <= flux_box[1]
    for fitted, key in ((third["axis_deg"],"angle"),(third["eta_rho_over_u"],"eta")):
        assert abs(compatible[key]-fitted[0]) < 2*fitted[1]
    rad, minus, plus = data["source_angular_radius_muas_spectroscopic_model_A"]
    sector = math.pi*rad**2
    factor = math.radians(1/3_600_000_000)**2
    return {"branches":output,"gaia_flux_excess_ratio":flux,"gaia_magnitude_box":flux_box,
            "illustrative_common_uniform_G_profile_at_central_arc_inputs":central,
            "one_compatible_uniform_G_profile_in_two_width_rectangle":compatible,
            "positive_minus_negative_image_solid_angle_prediction":{
                "microarcsec_squared":sector,"steradians":sector*factor,
                "one_width_spectroscopic_radius_muas_squared":[math.pi*(rad-minus)**2,
                                                              math.pi*(rad+plus)**2]}}


def tidy(o):
    if isinstance(o,dict):
        return {k:tidy(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)):
        return [tidy(x) for x in o]
    return float(f"{o:.10g}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arg=parser.parse_args()
    result=tidy(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    target=HERE/"results.json"
    if arg.check:
        assert result==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("2068",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
