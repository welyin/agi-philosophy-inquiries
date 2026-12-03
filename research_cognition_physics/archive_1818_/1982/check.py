"""Finite feedback time on the actual two heat-site states of the recursive seed."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bloch(block):
    return np.array([2*block[0,1].real,-2*block[0,1].imag,block[0,0].real-block[1,1].real])


def optimum(a,b,theta):
    u,v = np.linalg.norm(a),np.linalg.norm(b)
    phi = math.acos(np.clip(a@b/(u*v),-1.,1.))
    misalignment = max(0.,phi-2*theta)
    return math.sqrt(u*u+v*v+2*u*v*math.cos(misalignment)),phi


def physical_rot(angle):
    # Real rotation on the degenerate single-excitation subspace, identity outside.
    c,s=math.cos(angle/2),math.sin(angle/2)
    return np.array([[c,-s],[s,c]])


def attainable(blocks,theta):
    vectors=[bloch(block) for block in blocks]
    # In this preparation all Bloch vectors lie in the xz plane.
    orientations=[math.atan2(vec[0],vec[2]) for vec in vectors]
    assert 0 < orientations[1]-orientations[0] < math.pi
    separation=min(2*theta,orientations[1]-orientations[0])
    lengths=[np.linalg.norm(vec) for vec in vectors]
    # Two analyzer directions s and s+separation; choose s from their vector sum.
    z=sum(length*np.exp(1j*(angle-offset))
          for length,angle,offset in zip(lengths,orientations,(0,separation)))
    first=math.atan2(z.imag,z.real)
    pre=first+separation/2
    counts=0.
    for block,final in zip(blocks,(first,first+separation)):
        assert abs(final-pre)<=theta+1e-12
        unitary=physical_rot(-(final-pre)) @ physical_rot(-pre)
        updated=unitary @ block @ unitary.T
        counts+=updated[0,0].real
    return counts,pre


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    source=json.loads((HERE/cfg["source_blocks"]).read_bytes())
    h=json.loads((HERE/cfg["filter"]).read_bytes())["common_bin_sharp_ratio_interval"][1]
    old=np.array(source["birth_blocks_in_units_one_over_112"])[:,1:3,1:3]
    blocks=[old[0]+(1-h)*old[1],h*old[1]]
    a,b=map(bloch,blocks)
    unrestricted,phi=optimum(a,b,math.pi)
    blind=np.linalg.norm(a+b)
    total=sum(np.trace(x) for x in blocks)
    assert abs(total-44)<1e-9
    base=sum(x[0,0] for x in blocks)
    rows=[]
    for t in cfg["receiving_clock_times"]:
        theta=cfg["omega"]*max(0,cfg["measurement_deadline"]-t)
        projection,_=optimum(a,b,theta)
        occupations=(total+projection)/2
        attained,pre=attainable(blocks,theta)
        assert math.isclose(occupations,attained,abs_tol=1e-10)
        prep_time=abs(pre)/cfg["omega"]
        assert prep_time<=min(t,cfg["measurement_deadline"])
        rows.append(dict(arrival=t,angle_budget=theta,common_pre_angle=pre,
                         common_prep_ticks_at_same_speed=prep_time,
                         extra_B_over_blind_per_ready=(projection-blind)/224,
                         extra_B_over_no_rotation_per_ready=(occupations-base)/112,
                         fraction_of_full_extra=(projection-blind)/(unrestricted-blind)))
    # Below saturation, an observed gain gives a lower limit on actual action
    # after reception, even if one common prior control was freely available.
    limits=[]
    for fraction in (.25,.5,.9,1.):
        target=blind+fraction*(unrestricted-blind)
        u,v=map(np.linalg.norm,(a,b))
        cosine=np.clip((target**2-u*u-v*v)/(2*u*v),-1.,1.)
        min_angle=(phi-(0. if fraction==1 else math.acos(cosine)))/2
        achieved,_=optimum(a,b,min_angle)
        assert math.isclose(achieved,target,abs_tol=1e-10)
        limits.append(dict(fraction=fraction,min_action_angle=min_angle,
                           minimum_control_time=min_angle/cfg["omega"]))
    return dict(filter_mu_z035=h,conditional_bloch_separation=phi,
                ideal_gain_over_blind=(unrestricted-blind)/224,
                time_to_attain_full_gain=phi/(2*cfg["omega"]),windows=rows,
                reverse_time_bounds=limits)


def project(value):
    if isinstance(value,list):
        return [project(x) for x in value]
    if isinstance(value,dict):
        return {k:project(v) for k,v in value.items()}
    return round(float(value),9) or 0.


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=project(compute())
    wire=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check:
        if json.loads(path.read_bytes())!=result:
            raise ValueError("1982 finite action results changed")
    else:
        path.write_bytes(wire)
    print("1982 primary",hashlib.sha256(wire).hexdigest()[:12])
