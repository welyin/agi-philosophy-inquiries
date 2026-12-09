"""Four-site neutral Type-I samples: static scalar, tensor, RR forces and fixture loads."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def box(angle=0., height=0.):
    # A site may be a packet of identical wrapped branes; masses per site are equal.
    sample = []
    for species, azimuth in ((1, 0.), (-1, math.pi/2)):
        for rr in (1,-1):
            axis = azimuth+angle
            sample.append((species,rr,(rr*math.cos(axis),rr*math.sin(axis),height)))
    return sample


def weights(i,j):
    si,qi,_ = i
    sj,qj,_ = j
    return [1., 3.*si*sj, -4.*qi*qj*float(si==sj)]


def force_ratio(r,angle):
    totals = [0.]*3
    for i in box():
        for j in box(angle,r):
            dist = math.dist(i[2],j[2])
            for k,c in enumerate(weights(i,j)):
                totals[k] += c*(r/dist)**3/16
    return totals


def internal():
    sites = box()
    energy = 0.
    force = [0.,0.,0.]
    for i,one in enumerate(sites):
        for j,two in enumerate(sites[i+1:],start=i+1):
            dist = math.dist(one[2],two[2])
            strength = sum(weights(one,two))
            energy -= strength/dist
            if i==0:
                for k in range(3):
                    force[k] += strength*(two[2][k]-one[2][k])/dist**3
    assert abs(energy - (-8+4*math.sqrt(2))) < 1e-13
    assert abs(force[0] - (math.sqrt(2)-2)) < 1e-13
    return {"U_in_Gm2_over_d":energy,
            "inward_site_accel_in_Gm_over_d2":-force[0]}


def run():
    # 10d Einstein variables: inverse radius kinetic metric I-11^T/8.
    radii_covector = [.5]+[-.5]*5
    radius_norm = sum(v*v for v in radii_covector)-sum(radii_covector)**2/8
    dilaton_norm = 2*(-.5)**2
    assert 2*(radius_norm+dilaton_norm)==3
    samples=[]
    for r in (5.,10.,30.,100.):
        angular = []
        for degrees in (0,90,180):
            tensor,scalar,rr = force_ratio(r,math.radians(degrees))
            angular.append({"degrees":degrees,"tensor":tensor,"scalar":scalar,
                            "RR":rr,"total":tensor+scalar+rr})
        g2 = (1+2/r**2)**(-1.5)
        g4 = (1+4/r**2)**(-1.5)
        assert abs(angular[0]["total"]-(2*g4-g2))<3e-14
        assert abs(angular[2]["total"]-(2-g2))<3e-14
        assert abs(angular[0]["scalar"]-.75*(1+g4-2*g2))<2e-14
        assert abs(angular[1]["RR"])<4e-15
        delta = angular[2]["total"]-angular[0]["total"]
        assert abs(delta-2*(1-g4))<2e-14
        samples.append({"R_over_d":r,"relative_to_point_G16m2_over_R2":angular,
                        "reversal_difference":delta})
    def required_ratio(tolerance,factor):
        # 1-g4 < tolerance/factor; use log1p/expm1 for the small tolerance.
        return 2/math.sqrt(math.expm1((-2/3)*math.log1p(-tolerance/factor)))
    return {"scalar_Einstein_weights":{"radii_inverse_norm":radius_norm,
                "dilaton_inverse_norm":dilaton_norm,"scalar_force_over_gravity":3.},
            "interbox":samples, "internal":internal(),
            "R_over_d_min_for_each_RR_below_0p0012":required_ratio(.0012,1.),
            "R_over_d_min_for_reversal_difference_below_1e_minus4":required_ratio(.0001,2.),
            "assumptions":"noncompact weak-field static linear exchange, zero flux/Wilson/axions, equal mass packets, no clamp source"}


def equivalent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equivalent(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,abs_tol=2e-13,rel_tol=2e-10)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path = HERE/"independent_results.json"
    results = run()
    if parser.parse_args().check:
        assert equivalent(results,json.loads(path.read_bytes()))
        print("3327 four-packet force, reversal and internal load verified")
    else:
        path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
