"""Finite-baseline vacuum gravity readout of three measured support motions."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
B, U = .25, .05  # probe half-baseline and branch displacement, both in units of d
TRAIN, FAR, NEAR = 1.25, 2., .75


def field(source, x, y):
    dx = source-x
    norm = math.hypot(dx,y)**3
    return (dx/norm,-y/norm)


def differential(source,y):
    plus,minus = field(source,B,y),field(source,-B,y)
    return tuple(a-b for a,b in zip(plus,minus))


def chord(source,step,y):
    p,m = differential(source+step,y),differential(source-step,y)
    return tuple((a-b)/2 for a,b in zip(p,m))


def full(r,which,masses):
    shifts = (-U,0,U) if which == "gap" else (-U,2*U,-U)
    state = []
    for sign in (1,-1):
        vals = [differential(x+sign*s,r) for x,s in zip((-1,0,1),shifts)]
        state.append([sum(m*v[i] for m,v in zip(masses,vals)) for i in (0,1)])
    return [(a-b)/2 for a,b in zip(*state)]


def profile(r):
    kx,ky = chord(1,U,r)
    kc = chord(0,2*U,r)[1]
    debit,deposit = differential(-1,r)[0],differential(0,r)[0]
    return [kx,ky,kc,deposit,debit]


def reconstruct(masses):
    ax,ay = full(TRAIN,"gap",masses)
    bx,by = full(TRAIN,"central",masses)
    kx,ky,kc,_,_ = profile(TRAIN)
    total,delta,center = ax/kx,ay/ky,(by+ky*ax/kx)/kc
    assert abs(bx+kx/ky*ay) < 3e-14
    recovered = [(total-delta)/2,center,(total+delta)/2]
    assert all(abs(a-b)<3e-14 for a,b in zip(recovered,masses))
    for r in (NEAR, FAR):
        x,y,z,_,_ = profile(r)
        expected = (x*total,y*delta,-x*delta,-y*total+z*center)
        actual = full(r,"gap",masses) + full(r,"central",masses)
        assert all(abs(a-b)<3e-14 for a,b in zip(expected,actual))


def blind_height():
    lo,hi=.75,.80
    assert profile(lo)[0]<0<profile(hi)[0]
    for _ in range(50):
        mid=(lo+hi)/2
        if profile(mid)[0] < 0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def row(r):
    x,y,z,dep,debit=profile(r)
    # Last column: correlated breathing of an untracked symmetric support pair.
    return (x, dep-debit, 2*chord(.8,.025,r)[0])


def main():
    for masses in ([1,1,1], [.7,2.3,1.6], [1.25,.8,.9]):
        reconstruct(masses)
    blind=blind_height()
    gap,central=full(blind,"gap",[1,1,1]),full(blind,"central",[1,1,1])
    assert max(map(abs,gap))<1e-13 and abs(central[1])>.4
    one,two,three=map(row,(TRAIN,FAR,NEAR))
    ratio=two[0]/one[0]
    work=two[1]-ratio*one[1]
    rnear=three[0]/one[0]
    wanted=three[1]-rnear*one[1]
    hidden=two[2]-ratio*one[2]
    other=three[2]-rnear*one[2]
    amp=work/hidden
    corrected_mass=(one[1]-amp*one[2])/one[0]
    assert all(abs(c*amp+a*corrected_mass-b)<1e-13 for a,b,c in (one,two))
    fake=three[0]*corrected_mass+three[2]*amp
    assert abs(fake-three[1])>.5
    _,_,_,c1,l1=profile(TRAIN)
    _,_,_,c2,l2=profile(FAR)
    assert abs(work-((c2-ratio*c1)-(l2-ratio*l1)))<1e-13
    # A distinct, physically signed example: positive probabilities for an
    # unmonitored frame breathing out or in give either signed conditional mean.
    effective_h=.0001
    assert abs(amp*effective_h)<1 and 2+corrected_mass*effective_h>0
    outward_rate=(1+amp*effective_h)/2
    report={
        "units":"all positions in d, differential accelerations in G times unit active mass / d^2",
        "b":B,"u":U,"probe_heights_train_far_near":[TRAIN,FAR,NEAR],
        "raw_profiles_kx_ky_center_deposit_debit":{
            str(r):profile(r) for r in (TRAIN,FAR,NEAR)},
        "equal_active_masses_raw":{"gap_at_training":full(TRAIN,"gap",[1,1,1]),
                                  "center_at_training":full(TRAIN,"central",[1,1,1])},
        "spatial_null":{"height":blind,"gap":gap,"center":central,
                        "mass_second_moment_half_contrast_gap":4*U,
                        "mass_second_moment_half_contrast_central":0},
        "two_height_cancel":{"far_scale":ratio,"far_deposit_coeff":c2-ratio*c1,
             "far_debit_coeff":-(l2-ratio*l1),"matched_energy_coeff":work,
             "range_1cm_m_per_s2_per_J_if_mass_energy":work*6.67430e-11/(.01*299792458)**2,
             "near_scale":rnear,"matched_near_over_far":wanted/work},
        "hidden_moving_support":{"signed_pair_strength_per_h":amp,
             "background_endpoint_mass_sum_offset_per_h":corrected_mass,
             "near_raw_increment_per_h_real":three[1],"near_raw_increment_per_h_fake":fake,
             "near_masked_over_far_fake":other/hidden,
             "demo_h_per_mount_mass":effective_h,"outward_rate_positive_tag":outward_rate,
             "outward_rate_negative_tag":1-outward_rate},
    }
    return report


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.11g}") if abs(x)>1e-15 else 0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=main()
    values=clean(raw)
    # Retain the dimensionful per-joule scale in scientific notation.
    values["two_height_cancel"]["range_1cm_m_per_s2_per_J_if_mass_energy"]=float(
        f"{raw['two_height_cancel']['range_1cm_m_per_s2_per_J_if_mass_energy']:.11g}")
    data=(json.dumps(values,indent=2,sort_keys=True)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("2279 independent result mismatch")
    else:
        target.write_bytes(data)
    print("2279 independent "+sha256(data).hexdigest()[:12])
