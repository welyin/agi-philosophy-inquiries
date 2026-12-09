"""Six isometric boundary faces, all ten hinge deficits and exterior station rays."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def lengths(a, kappa, g, n):
    l0 = a*math.sqrt(8/3)
    if n == 0:
        return l0
    lo, hi = l0, a*math.sqrt(3)
    def load(length):
        return n*g/length**2-kappa*(length-l0)
    assert load(lo)>0 and load(hi)<0
    for _ in range(64):
        mid = (lo+hi)/2
        if load(mid)>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def simplex(a, length):
    b = math.sqrt(3*a*a-length*length)/2
    return np.array([[b,a/2,0],[b,-a/2,0],[0,0,-length/2],[0,0,length/2]])


def edge_angle(v, i, j):
    unit = v[j]-v[i]
    unit /= np.linalg.norm(unit)
    arms = []
    for k in range(4):
        if k not in (i,j):
            arm = v[k]-v[i]
            arms.append(arm - unit*(arm@unit))
    return math.atan2(np.linalg.norm(np.cross(*arms)), np.dot(*arms))


def angles(a, length):
    v = simplex(a,length)
    phi, psi, chi = (edge_angle(v,*ij) for ij in ((2,3),(0,1),(0,2)))
    R = math.sqrt(a*a-length*length/4)
    analytic = (2*math.asin(a/(2*R)), 2*math.asin(length/(a*math.sqrt(3))),
                math.acos(length/(2*math.sqrt(3)*R)))
    assert np.max(np.abs(np.array((phi,psi,chi))-analytic))<4e-14
    return np.array([phi,psi,chi])


def exterior_clearance(a):
    vertices = [[a/math.sqrt(3)*math.cos(2*j*math.pi/3),
                 a/math.sqrt(3)*math.sin(2*j*math.pi/3),0] for j in range(3)]
    vertices += [[0,0,a*math.sqrt(2/3)],[0,0,-a*math.sqrt(2/3)]]
    v = np.array(vertices)
    outer_faces = [(j,(j+1)%3,k) for j in range(3) for k in (3,4)]
    answer = []
    for edge in ((0,1),(0,3)):
        midpoint = (v[edge[0]]+v[edge[1]])/2
        for face in outer_faces:
            if set(edge).issubset(face):
                continue
            x,y,z = v[list(face)]
            normal = np.cross(y-x,z-x)
            answer.append(abs(normal@(midpoint-x))/np.linalg.norm(normal))
    return min(answer)


def integrated_curvature(a, l0, length):
    if length == l0:
        return 0.
    # Independently integrate the central angle only by Simpson quadrature.
    count = 128
    h = (length-l0)/count
    def delta(l):
        R = math.sqrt(a*a-l*l/4)
        return 2*math.pi-6*math.asin(a/(2*R))
    return math.fsum((1 if i in (0,count) else (4 if i%2 else 2))*delta(l0+i*h)
                     for i in range(count+1))*h/3


def geometry(a, length, ground):
    l0 = a*math.sqrt(8/3)
    ang = angles(a,length)
    d = np.array([3,1,2])*(ground-ang)
    weighted = d*np.array([length,3*a,6*a])
    total = float(np.sum(weighted))
    primitive = integrated_curvature(a,l0,length)
    assert abs(total-primitive)<2e-10*a
    b = math.sqrt(3*a*a-length*length)/2
    R = math.hypot(b,a/2)
    safety = min(a*b/(2*R), length*b/(math.sqrt(3)*a), exterior_clearance(a))
    return {"interior_dihedral_phi_psi_chi":ang.tolist(),
            "central_equatorial_polar_deficits":d.tolist(),
            "weighted_by_length_and_multiplicity":weighted.tolist(),
            "total_H":total, "integral_central_deficit_dL":primitive,
            "minimum_distance_to_nonincident_face_planes":safety}


def direct_rays(deficit, exterior_separation, rad, core):
    total = 2*math.pi-deficit
    assert 0<exterior_separation<total
    result = {}
    for label, angle in (("all_exterior",exterior_separation),
                         ("crosses_insert",total-exterior_separation)):
        margin = math.pi-angle
        info = {"signed_angular_margin":margin}
        if margin>0:
            nearest = rad*math.cos(angle/2)
            assert nearest>core
            info.update({"length":2*rad*math.sin(angle/2), "impact_radius":nearest,
                         "launch_angle_to_inward_radial":margin/2})
        result[label]=info
    return result


def measure(c):
    a, k, g = (c[s] for s in ("outer_edge_length","unloaded_longitudinal_stiffness",
                               "cavity_energy_times_length"))
    rad=c["transverse_receiver_radius"]
    core=c["unresolved_hinge_core_radius"]
    angular_err=c["separation_uncertainty_radians"]
    offset=c["station_separation_offset_from_pi"]
    err=c["relative_stiffness_and_cavity_calibration_error"]
    l0 = lengths(a,k,g,0)
    ground = angles(a,l0)
    rows = []
    for n in c["prepared_occupations"]:
        length=lengths(a,k,g,n)
        geo=geometry(a,length,ground)
        rows.append({"n":n,"L":length,"axial_line_ratio":l0/length,
                     "source_energy":n*g/l0,"spring_energy":k*(length-l0)**2/2,
                     "occupied_cavity_energy":n*g/length, **geo})
        row=rows[-1]
        row["extracted_work_or_heat"]=row["source_energy"]-row["spring_energy"]-row["occupied_cavity_energy"]
        row["outside_receiver_rays"]={}
        for name,j,sign,factor in (("equatorial",1,1,1),("polar",2,-1,2)):
            sep = math.pi+sign*offset
            assert sep+angular_err < 2*math.pi-factor*ground[j]
            row["outside_receiver_rays"][name]=direct_rays(
                geo["central_equatorial_polar_deficits"][j],sep,rad,core)
        polar_rays=row["outside_receiver_rays"]["polar"]
        if "length" in polar_rays["crosses_insert"]:
            split=sum(p["launch_angle_to_inward_radial"] for p in polar_rays.values())
            assert abs(2*split-geo["central_equatorial_polar_deficits"][2]) < 3e-14
            row["exterior_polar_image_separation"]=split
        eq_deficit=geo["central_equatorial_polar_deficits"][1]
        scan=-eq_deficit+2*math.asin(core/rad)
        assert math.pi+scan < 2*math.pi-ground[1]
        row["equatorial_scan_excess_over_pi_for_a_ray_clearing_core"]=scan
        corners = [geometry(a,lengths(a,k*(1+dk),g*(1+dg),n),ground)
                   for dk,dg in itertools.product((-err,err),repeat=2)]
        assert min(x["minimum_distance_to_nonincident_face_planes"] for x in corners)>rad
        guard=[]
        ranges={}
        for name,j,sign in (("equatorial",1,1),("polar",2,-1)):
            margins=[]
            for geom in corners:
                for ds in (-angular_err,angular_err):
                    value=direct_rays(geom["central_equatorial_polar_deficits"][j],
                                      math.pi+sign*offset+ds,rad,core)
                    margins.append(value["crosses_insert"]["signed_angular_margin"])
                    guard.extend(v["impact_radius"]-core for v in value.values() if "impact_radius" in v)
            ranges[name]=[min(margins),max(margins)]
            assert (min(margins)>0) == ((name=="equatorial") == (n==0))
            assert min(margins)*max(margins)>0
        row["crossing_ray_angular_margin_ranges"]=ranges
        row["minimum_direct_ray_clearance_above_core"]=min(guard)
    assert rows[1]["total_H"]<0 and rows[2]["total_H"]<rows[1]["total_H"]
    return {"angle_and_length_orders":["central (1 edge)","equatorial (3)","polar (6)"],
            "unloaded_length":l0,"dH_dL_at_unloaded":0.,
            "d2H_dL2_at_unloaded":-9*math.sqrt(2)/a,
            "largest_n_before_degeneracy":k*(math.sqrt(3)*a-l0)*3*a*a/g,"observations":rows}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for u,v in zip(x,y): compare(u,v)
    elif isinstance(x,str): assert x==y
    else: assert math.isclose(x,y,rel_tol=2e-9,abs_tol=1e-12)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    result=measure(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if opt.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3436 exterior faces, signed hinges, integrated curvature and two exterior ray ports verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
