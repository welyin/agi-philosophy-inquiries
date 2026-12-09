"""Regular spacelike cylinders in Minkowski space with the two measured conical slopes."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def step(x):
    """A flat-ended C-infinity step with its first two derivatives."""
    if not 0 < x < 1:
        return (float(x >= 1),0.,0.)
    ratio = -1/x + 1/(1-x)
    y = math.exp(-abs(ratio))
    s = (1 if ratio >= 0 else y)/(1+y)
    complement = y/(1+y)**2
    lp = 1/x**2 + 1/(1-x)**2
    lpp = -2/x**3 + 2/(1-x)**3
    return s,complement*lp,complement*((1-2*s)*lp**2 + lpp)


def core(s, a, excess):
    x = s/a
    f, fp, fpp = step(x)
    radius = s*(1+excess*f)
    slope_excess = excess*(f+x*fp)
    second = excess*(2*fp+x*fpp)/a
    time_prime = math.sqrt(slope_excess*(2+slope_excess))
    radial_k = second/time_prime if time_prime else 0.
    angular_k = time_prime/radius if radius else 0.
    return radius,1+slope_excess,second,time_prime,radial_k,angular_k


def quadrature(f, low, high, panels):
    h = (high-low)/panels
    return h/6*math.fsum(f(low+i*h)+4*f(low+(i+.5)*h)+f(low+(i+1)*h) for i in range(panels))


def prepare(deficit, a, radii, distance):
    excess = -deficit/(2*math.pi)
    slope = 1+excess
    sh = math.sqrt(excess*(2+excess))
    rapidity = math.asinh(sh)
    def intrinsic(s):
        return -4*math.pi*core(s,a,excess)[2]
    def extrinsic(s):
        R,_,_,_,ks,kp = core(s,a,excess)
        return 4*math.pi*R*ks*kp
    integrals = []
    for panels in (128,192):
        curv = quadrature(intrinsic,0,a,panels)
        kin = quadrature(extrinsic,0,a,panels)
        assert abs(curv-2*deficit) < 1.e-9 and abs(curv+kin)<1.e-10
        integrals.append([curv,kin])
    # Two independent normal curvatures from derivatives of the embedded unit normal
    # at an interior point, checked against the scalar curvature from radius second differences.
    s = a*.5
    eps = a*1.e-4
    R,sp,_,tp,ks,kp = core(s,a,excess)
    left,right = core(s-eps,a,excess),core(s+eps,a,excess)
    ks_difference = (-tp*(right[1]-left[1])+sp*(right[3]-left[3]))/(2*eps)
    scalar_difference = -2*(right[0]+left[0]-2*R)/(eps**2*R)
    assert abs(ks_difference/ks-1)<1.e-6
    assert abs(scalar_difference/(2*ks*kp)+1)<1.e-6
    points=[]
    for r in radii:
        R,sp,_,tp,_,kp = core(r,a,excess)
        assert abs(tp**2-sp**2+1)<2.e-14
        # Minkowski outward and inward null slopes of areal radius in two emitter frames.
        future = [R+distance*(tp+sp), R+distance*(tp-sp)]
        static = [slope*(r+distance), slope*(r-distance)]
        def observable(final):
            return (final[0]-R)*(final[1]-R)/distance**2
        assert abs(observable(future)+1)<5.e-14
        assert abs(observable(static)+slope**2)<5.e-14
        points.append({"proper_radius":r,"areal_radius":R,"slice_circumference":2*math.pi*R,
                       "normal_circumferential_strain_rate":kp,
                       "vacuum_light_front_areal_radii":future,"ultrastatic_light_front_areal_radii":static,
                       "dimensionless_null_expansion_products":[observable(future),observable(static)]})
    return {"deficit":deficit,"circumference_slope_over_2pi":slope,"normal_rapidity":rapidity,
            "normal_speed_in_lab":math.tanh(rapidity),"moving_normal_clock_per_lab_time":1/slope,
            "frequencies_in_normal_frame_for_unit_lab_outgoing_incoming":[math.exp(-rapidity),math.exp(rapidity)],
            "slice_lab_time_offset_between_rings":sh*(radii[1]-radii[0]),
            "integrated_scalar_and_extrinsic_per_axial_length":integrals,
            "half_core_intrinsic_scalar":scalar_difference,
            "half_core_principal_curvatures":[ks_difference,kp,0.],"rings":points}


def run():
    rows=json.loads((HERE/"../3436/results.json").read_text(encoding="utf8"))["observations"]
    a=.0005
    radii=[.03,.04]
    distance=.001
    return {"core_proper_radius":a,"rings":radii,"null_affine_increment":distance,
            "source":"../3436/results.json; central, equatorial in separate local comparison tubes",
            "models":[{"n":row["n"],"profiles":[prepare(d,a,radii,distance) for d in row["central_equatorial_polar_deficits"][:2]]}
                      for row in rows if row["n"] in (1,2)]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=run()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("3439 vacuum initial constraints, proper circumferences, normal clocks and optical fronts checked")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
