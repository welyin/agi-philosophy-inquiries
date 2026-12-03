"""Independent two-way range reconstruction on actual four/six-leg sectors."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SPEC=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
PAIRS=list(itertools.combinations(range(4),2))


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)


def squared_distance(points,i,j):
    ray=points[i]-points[j]
    return float(ray@ray)


def area_from_ranges(ranges,i,j,k):
    a=ranges[tuple(sorted([i,j]))]
    b=ranges[tuple(sorted([i,k]))]
    c=ranges[tuple(sorted([j,k]))]
    determinant=a*b-((a+b-c)/2)**2
    assert determinant>0
    return math.sqrt(determinant)/2


def survey(points):
    return {(i,j):squared_distance(points,i,j) for i,j in itertools.combinations(range(len(points)),2)}


def clock_survey(points):
    """Send and round-trip events share the emitter clock; no clock synchrony needed."""
    tick=SPEC["clock_tick"]
    c=SPEC["round_trip_speed"]
    delay=SPEC["reflector_delay"]
    reported={}
    for (i,j),target in survey(points).items():
        emit=10*(1+i)+j
        returned=round((emit+2*math.sqrt(target)/c+delay)/tick)*tick
        distance=c*(returned-emit-delay)/2
        reported[i,j]=distance**2
    return reported


def four_view(points):
    ranges=survey(points)
    faces=[tuple(v for v in range(4) if v!=i) for i in range(4)]
    areas=np.array([area_from_ranges(ranges,*f) for f in faces])
    # Recover all entries of the three-vector Gram from six independent ranges.
    gram=np.zeros((3,3))
    for i in range(1,4):
        for j in range(1,4):
            dij=0 if i==j else ranges[tuple(sorted((i,j)))]
            gram[i-1,j-1]=(ranges[(0,i)]+ranges[(0,j)]-dij)/2
    volume=math.sqrt(float(np.linalg.det(gram)))/6
    return faces,areas,volume


def new_surface(points,old_face,omitted,new_apex):
    original=[tuple(v for v in range(4) if v!=i) for i in range(4) if i!=omitted]
    added=[(j,k,4) for j,k in itertools.combinations(old_face,2)]
    faces=original+added
    # Closed two-manifold check. This also forbids counting the doubly covered seam.
    counts={}
    for f in faces:
        for edge in itertools.combinations(sorted(f),2):
            counts[edge]=counts.get(edge,0)+1
    assert len(counts)==9 and all(m==2 for m in counts.values())
    augmented=np.vstack([points,new_apex])
    ranges=survey(augmented)
    return sum(area_from_ranges(ranges,*f) for f in faces),ranges


def reconstruction(points):
    faces,face_areas,volume=four_view(points)
    initial=sum(face_areas)
    six=[];dist=[]
    for i,face in enumerate(faces):
        a,b,c=points[list(face)]
        normal=np.cross(b-a,c-a)
        h=(points[i]-a)@normal/(normal@normal)
        new_apex=points[i]-2*h*normal
        # Positive/negative oriented sides must be verified independently.
        assert ((new_apex-a)@normal)*((points[i]-a)@normal)<0
        measured,ranges=new_surface(points,face,i,new_apex)
        observed=clock_survey(np.vstack([points,new_apex]))
        assert max(abs(observed[k]-v) for k,v in ranges.items())<SPEC["squared_range_error"]
        kept=[f for j,f in enumerate(faces) if j!=i]
        outside=kept+[(j,k,4) for j,k in itertools.combinations(face,2)]
        timed=sum(area_from_ranges(observed,*f) for f in outside)
        assert abs(timed-measured)<0.0001
        distance=math.sqrt(ranges[(i,4)])
        close(measured,2*(initial-face_areas[i]))
        close(distance,6*volume/face_areas[i])
        close(distance*(2*initial-measured),12*volume)
        six.append(measured);dist.append(distance)
    six=np.array(six)
    close(np.mean(six),1.5*initial)
    close(np.var(six),sum((face_areas-initial/4)**2))
    close(face_areas/initial,(1/np.array(dist))/sum(1/np.array(dist)))
    return initial,face_areas,six,np.array(dist),volume


def physical_code(initial,six):
    old=runpy.run_path(str(HERE/SPEC["boundary_code"]))
    basis4,basis6=old["singlet_basis"](4),old["singlet_basis"](6)
    assert [basis4.shape,basis6.shape]==[(16,2),(64,5)]
    w=basis6.conj().T@np.kron(basis4,np.array([[0],[1],[-1],[0]])/np.sqrt(2))
    close(w.conj().T@w,np.eye(2))
    p4=np.diag([1]*2+[0]*5)
    p6=np.eye(7)-p4
    casimir=(initial/4)*(4*p4+6*p6)
    response=[initial*p4+s*p6 for s in six]
    close(sum(response)/4,casimir)
    close(sum(v@v for v in response)/4-casimir@casimir,np.var(six)*p6)
    # Protect all states inside each sector, including the actual birth isometry.
    oldket=np.diag(casimir)[:2]
    for s,read in zip(six,response):
        close(w.conj().T@read[2:,2:]@w,np.eye(2)*s)
    close(oldket,[initial,initial])
    born=runpy.run_path(str(HERE/SPEC["fair_source"]))
    oldpath=(HERE/SPEC["fair_source"]).parent/born["SPEC"]["parent_code"]
    import sys
    sys.path.insert(0,str(oldpath.resolve().parent))
    try: born["birth"](runpy.run_path(str(oldpath)))
    finally: sys.path.pop(0)
    assert set(SPEC["label_to_omitted_vertex"].values())==set(range(4))


def store(value):
    if isinstance(value,dict):return {k:store(v) for k,v in value.items()}
    if isinstance(value,(list,np.ndarray)):return [store(v) for v in value]
    if isinstance(value,(float,np.floating)):return round(float(value),10)
    return value


def run():
    points=np.array(SPEC["survey_vertices"],dtype=float)
    initial,areas,six,distance,volume=reconstruction(points)
    physical_code(initial,six)
    # A full shear changes individual face areas. It leaves the sum law intact
    # when the physical replica is newly reflected in the very same survey metric.
    shear=np.array([[1,.3,0],[0,1,-.4],[.2,0,1]])
    slant,_,alternate,_,_=reconstruction(points@shear.T)
    faces,_,_=four_view(points)
    impostor=np.array([0,math.sqrt(7),-3])
    alternative,edges=new_surface(points,faces[3],3,impostor)
    close([edges[(0,4)],edges[(1,4)]],[16,20])
    delta=SPEC["squared_range_error"]
    upper=SPEC["maximum_nominal_squared_edge"]
    lower=SPEC["minimum_nominal_triangle_area"]
    determinant_error=5*upper*delta+13*delta**2/4
    face_error=determinant_error/(2*(math.sqrt(4*lower**2-determinant_error)+2*lower))
    assert np.min(abs(six-1.5*initial))>1.59 and 12*face_error<.0063
    heat_coefficients=.7*(six-initial)
    close(np.mean(heat_coefficients),7*initial/20)
    return store(dict(old_shape_face_areas=areas,old_total_area=initial,old_volume=volume,
        four_leg_unit=initial/4,per_label_measured_six_area=six,per_label_ratio=six/initial,
        old_to_new_apex_chord=distance,mean_six_area=np.mean(six),
        six_readout_extra_variance=np.var(six),minimum_event_gap_from_three_halves=np.min(abs(six-1.5*initial)),
        label_fraction_closure=np.mean(alternate)/slant,all_chord_products=distance*(2*initial-six),
        outward_alternative_same_two_squared_ranges=[edges[(0,4)],edges[(1,4)]],
        alternative_third_squared_range=edges[(2,4)],outward_alternative_six_area=alternative,
        error_per_triangle_for_frozen_shape=face_error,
        error_six_minus_three_halves_four=12*face_error,
        echo_tick=SPEC["clock_tick"],heat_slopes_per_Q_over_gap=heat_coefficients,
        fair_mean_heat_slope_per_Q_over_gap=np.mean(heat_coefficients)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    out=HERE/"results.json"
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ from reconstruction.")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("1828",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
