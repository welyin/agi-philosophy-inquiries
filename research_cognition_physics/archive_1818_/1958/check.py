"""A common diffuse reflection instrument on the measured four- and six-face shells."""
import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def shells(points):
    ids = [list(i for i in range(4) if i!=j) for j in range(4)]
    yield "four", points[ids], ["O"+str(i) for i in range(4)], 1
    for seam,face in enumerate(ids):
        a,b,c = points[face]
        normal = np.cross(b-a,c-a)
        signed = ((points-a)@normal) / (normal@normal)
        reflected = points-2*signed[:,None]*normal
        kept = [i for i in range(4) if i!=seam]
        tris = np.concatenate([points[[ids[i] for i in kept]],reflected[[ids[i] for i in kept]]])
        labels = [s+str(i) for s in ("O","M") for i in kept]
        yield "six_seam_"+str(seam),tris,labels,2


def max_distance(tri1,tri2):
    return np.max(np.linalg.norm(tri1[:,None,:]-tri2[None,:,:],axis=2))


def solid_angle_fractions(tris,position):
    fractions=[]
    for tri in tris:
        a,b,c=tri-position
        x,y,z=np.linalg.norm(tri-position,axis=1)
        angle=2*math.atan2(abs(a @ np.cross(b,c)),x*y*z+(a@b)*z+(b@c)*x+(c@a)*y)
        fractions.append(angle/(4*math.pi))
    np.testing.assert_allclose(sum(fractions),1,atol=1e-13)
    return np.array(fractions)


def certified_mixing(tris, patch_ratio):
    """Rational lower bounds. Frozen reflected vertices have denominator at most 61."""
    t=np.array([[[F(float(v)).limit_denominator(1000) for v in point] for point in tri] for tri in tris],dtype=object)
    c=t.sum(axis=1)/3
    p=c[:,None,:]+patch_ratio*(t-c[:,None,:])
    n=len(t)
    def cross(a,b):
        return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dtype=object)
    normals=[cross(tri[1]-tri[0],tri[2]-tri[0]) for tri in t]
    for i,u in enumerate(normals):
        if (c.mean(axis=0)-c[i])@u<0:
            normals[i]=-u
        assert min((t.reshape(-1,3)-c[i])@normals[i])>=0
    def d2(a,b):
        return max((x-y)@(x-y) for x in a for y in b)
    cold=np.full((n,3,n),F(0),dtype=object)
    warm=np.full((n,n),F(0),dtype=object)
    for i,ni in enumerate(normals):
        s2=ni@ni
        # Upper bound on |ni|, with 1/1000 length^2 rounding.
        normal_upper=F(math.isqrt((s2.numerator*10**6)//s2.denominator)+1,1000)
        for j,nj in enumerate(normals):
            dy=min((p[j]-c[i])@ni)
            if dy==0:
                continue
            factor=patch_ratio**2*dy/(2*F(22,7)*normal_upper)
            cold[i,:,j]=factor*((t[i]-c[j])@nj)/d2(t[i],p[j])**2
            warm[i,j]=factor*min((p[i]-c[j])@nj)/d2(p[i],p[j])**2
    return sum((cold@warm@warm).min(axis=(0,1)))


def analyze(tris,labels,copies,base_volume,center,spec,entropy):
    centers=tris.mean(axis=1)
    raw=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    areas=np.linalg.norm(raw,axis=1)/2
    normals=raw/(2*areas[:,None])
    normals*=np.sign(np.einsum("ij,ij->i",center-centers,normals))[:,None]
    # d(i, points) is positive on the inward side of supporting plane i.
    def distances(i, vertices):
        return (vertices-centers[i])@normals[i]
    for i in range(len(areas)):
        assert distances(i,tris.reshape(-1,3)).min() > -1e-12
    patch_size=spec["patch_linear_scale"]
    patches=centers[:,None,:]+patch_size*(tris-centers[:,None,:])
    patch_areas=areas*patch_size**2
    safe_distance=math.inf
    n=len(areas)
    cold=np.zeros((n,3,n))
    warm=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if np.max(abs(distances(i,tris[j])))<1e-10:
                continue
            dy=float(distances(i,patches[j]).min())
            dx=float(distances(j,patches[i]).min())
            assert dx>0 and dy>0
            safe_distance=min(safe_distance,dx)
            factor=patch_areas[j]*dy/math.pi
            cold[i,:,j]=factor*np.maximum(0,distances(j,tris[i]))/max_distance(tris[i],patches[j])**4
            warm[i,j]=factor*dx/max_distance(patches[i],patches[j])**4
    # k=3: first step into a patch, then two unrestricted steps lower bounded through patches.
    minor=(cold@warm@warm).min(axis=(0,1))
    eps=float(sum(minor))
    exact=certified_mixing(tris,F(2,3))
    safe_eps=10**math.floor(math.log10(float(exact)))
    assert F(str(safe_eps))<=exact and 0 < float(exact) < eps < 1 and np.min(minor)>0
    steps=3*math.ceil(math.log(spec["burnin_target_tv"])/math.log1p(-safe_eps))
    v,T=spec["speed"],spec["time_window"]
    assert safe_distance>v*T+1e-10
    volume=copies*base_volume
    freq=areas/sum(areas)
    coplanar=np.array([[np.max(abs(distances(i,t)))<1e-10 for t in tris] for i in range(n)])
    iid_forbidden=float(freq@coplanar@freq)
    assert iid_forbidden>=1/n-1e-13
    per_tracer=v*T*patch_areas/(4*volume)
    per_shell=copies*per_tracer
    np.testing.assert_allclose(per_shell/areas,np.repeat(v*T*patch_size**2/(4*base_volume),n))
    source_first=solid_angle_fractions(tris,center)
    return {"face_order":labels,"areas":areas,"impact_fractions":freq,
        "iid_area_draw_same_support_plane_next_hit":iid_forbidden,
        "real_full_stream_same_support_plane_next_hit":0,
        "mean_distance_between_hits":4*volume/sum(areas),
        "registered_probability_each_per_tracer":per_tracer,
        "miss_probability_per_tracer":1-sum(per_tracer),
        "expected_records_each_per_equally_filled_shell":per_shell,
        "expected_records_total_per_equally_filled_shell":sum(per_shell),
        "conditional_pair_entropy_per_shell_averaged_over_routes_nats":sum(per_shell)*entropy,
        "shortest_central_patch_to_noncoplanar_plane_lower_distance":safe_distance,
        "three_step_patch_minorization":eps,"certified_rounded_minorization":safe_eps,
        "steps_for_cold_target":steps,
        "flight_time_upper_for_cold_target":steps*max(max_distance(a,b) for a in tris for b in tris)/v,
        "first_hit_of_isotropic_point_at_listed_center":source_first,
        "isotropic_source_point":center}


def compute(spec):
    geometry=read(spec["survey"])
    base=runpy.run_path(str(HERE/spec["survey_program"]))
    points=np.array(geometry["survey_vertices"],float)
    old_s,old_faces,expected_six,_,v0=base["reconstruction"](points)
    birth=read(spec["birth"])
    assert birth["laboratory_phase_over_pi"]=="1/3"
    r=math.sin(math.pi/6)**2
    entropy=-r*math.log(r)-(1-r)*math.log1p(-r)
    table={}
    center=points.mean(axis=0)
    for name,tris,labels,copies in shells(points):
        row=analyze(tris,labels,copies,v0,center,spec,entropy)
        if copies==1:
            np.testing.assert_allclose(row["areas"],old_faces)
        else:
            np.testing.assert_allclose(sum(row["areas"]),expected_six[int(name[-1])])
        table[name]=row
    assert old_s>0
    total_labels=sum(len(row["areas"]) for row in table.values())
    n=math.ceil(math.log(2*total_labels/spec["familywise_alpha"])/(2*spec["face_probability_error"]**2))
    return {"source_volume_per_constituent":v0,"entropy_per_delivered_pair_nats":entropy,
            "registered_count_per_area_per_filled_shell":spec["speed"]*spec["time_window"]*spec["patch_linear_scale"]**2/(4*v0),
            "n_independent_uniform_full_shell_launches_per_geometry_for_all_face_bounds":n,
            "simultaneous_face_count":total_labels,"geometries":table}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(f"{x:.12g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=clean(compute(read("inputs.json")))
    data=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_bytes())==result, "Stored results differ"
    else:
        path.write_bytes(data)
    print("1958 verified",hashlib.sha256(data).hexdigest()[:12])
