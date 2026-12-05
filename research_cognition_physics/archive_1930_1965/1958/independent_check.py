"""Reconstruct the old measured polyhedra and trace independent cosine-law flights."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def faces(vertices):
    return np.asarray([np.delete(vertices, i, axis=0) for i in range(4)])


def surface(triangles, inside):
    cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    areas = np.linalg.norm(cross,axis=1)/2
    normals = cross/(2*areas[:,None])
    sign = np.sign(np.sum(normals*(triangles[:,0]-inside),axis=1))
    normals *= sign[:,None]
    # The four frozen mirror partners are convex, including coplanar labelled triangles.
    points = triangles.reshape(-1,3)
    assert np.max(np.einsum('fpi,fi->fp', points[None,:,:]-triangles[:,:1,:],normals)) < 1e-10
    volume = np.sum(areas*np.sum(normals*(triangles[:,0]-inside),axis=1))/3
    diameter = max(np.linalg.norm(a-b) for a,b in itertools.combinations(points,2))
    return areas,normals,float(volume),float(diameter)


def sample_chords(tris, normals, areas, rng, count):
    face = rng.choice(len(tris),size=count,p=areas/sum(areas))
    r1,r2,r3,r4 = rng.random((4,count))
    u = np.sqrt(r1)[:,None]
    point = (1-u)*tris[face,0]+u*((1-r2[:,None])*tris[face,1]+r2[:,None]*tris[face,2])
    tangent = tris[face,1]-tris[face,0]
    tangent /= np.linalg.norm(tangent,axis=1)[:,None]
    inward = -normals[face]
    angle = 2*np.pi*r4
    direction = (np.sqrt(1-r3)[:,None]*inward+
                 np.sqrt(r3)[:,None]*(np.cos(angle)[:,None]*tangent+
                                       np.sin(angle)[:,None]*np.cross(inward,tangent)))
    den = direction @ normals.T
    num = np.sum(tris[:,0]*normals,axis=1)[None,:] - point @ normals.T
    lengths = np.full_like(den,np.inf)
    np.divide(num,den,out=lengths,where=den>1e-12)
    length = np.min(lengths,axis=1)
    assert np.all(np.isfinite(length)) and min(length)>0
    return length,point,point+length[:,None]*direction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    old = json.loads((HERE/"../../archive_1818_1854/1828/inputs.json").read_bytes())
    frozen = json.loads((HERE/"../../archive_1818_1854/1828/results.json").read_bytes())
    vertices = np.array(old["survey_vertices"],dtype=float)
    old_faces = faces(vertices)
    speed = 1.0  # Length/clock unit; equal across boxes, separate from radar calibration.
    v0 = abs(float(np.linalg.det(vertices[1:]-vertices[0])))/6
    shapes = [(old_faces,vertices.mean(axis=0),None)]
    seams = []
    for i,tr in enumerate(old_faces):
        normal = np.cross(tr[1]-tr[0],tr[2]-tr[0])
        normal /= np.linalg.norm(normal)
        partner = vertices-2*((vertices-tr[0]) @ normal)[:,None]*normal
        triangles = np.concatenate((np.delete(old_faces,i,axis=0),
                                    np.delete(faces(partner),i,axis=0)))
        inside = (vertices.mean(axis=0)+partner.mean(axis=0))/2
        shapes.append((triangles,inside,(tr[0],normal)))
        seams.append(np.linalg.norm(np.cross(tr[1]-tr[0],tr[2]-tr[0]))/2)
    count, alpha = 32768, 0.001
    tolerance = math.sqrt(math.log(18/alpha)/(2*count))
    rng = np.random.default_rng(1958)
    rows = []
    h = -.25*math.log(.25)-.75*math.log(.75)
    for i,(triangles,inside,seam) in enumerate(shapes):
        areas, normals, volume, diameter = surface(triangles,inside)
        area = sum(areas)
        expected_area = (frozen["old_total_area"] if i==0 else
                         frozen["per_label_measured_six_area"][i-1])
        assert abs(area-expected_area)<1e-8 and abs(volume-v0*(1 if i==0 else 2))<1e-10
        chord = 4*volume/area
        rate = speed/chord
        lengths, start,end = sample_chords(triangles,normals,areas,rng,count)
        assert abs(lengths.mean()-chord) <= diameter*tolerance
        row = {"seam_label":i-1 if i else None,"area":area,"volume":volume,
               "diameter":diameter,"mean_free_chord":chord,"one_tracer_ext_rate":rate,
               "uniform_free_density_one_ext_rate":volume*rate,
               "entropy_nats_for_unit_density_and_retention_two":2*h*volume*rate,
               "time_including_service_ext_rate_per_tracer_at_tau_quarter":1/(chord/speed+0.25),
               "ray_check_mean_chord":lengths.mean()}
        if seam is not None:
            p,n = seam
            crossed = ((start-p)@n)*((end-p)@n)<0
            expected_seam_rate = speed*seams[i-1]/(2*volume)
            assert abs(expected_seam_rate+rate-rows[0]["one_tracer_ext_rate"])<1e-11
            assert abs(crossed.mean()-expected_seam_rate/rate)<=tolerance
            row.update({"two_sided_transits_per_tracer_time":expected_seam_rate,
                        "expected_crossings_per_free_chord":expected_seam_rate/rate,
                        "ray_check_crossings_per_chord":crossed.mean(),
                        "seam_fraction_of_ext_plus_transits":expected_seam_rate/(rate+expected_seam_rate)})
        rows.append(row)
    fixed_factor = sum(row["one_tracer_ext_rate"] for row in rows[1:])/(4*rows[0]["one_tracer_ext_rate"])
    density_factor = sum(row["uniform_free_density_one_ext_rate"] for row in rows[1:])/(4*rows[0]["uniform_free_density_one_ext_rate"])
    assert abs(fixed_factor-.75)<1e-12 and abs(density_factor-1.5)<1e-12
    max_tokens = math.floor(10/0.25)+1
    wire = {"speed":speed,"rays_per_shape":count,"simultaneous_ray_tolerance_in_units_of_range":round(tolerance,8),
            "uniform_label_factor_fixed_tracers":round(fixed_factor,8),
            "uniform_label_factor_fixed_free_density":round(density_factor,8),
            "T10_with_service_at_least_quarter_max_first_and_repeat_requests_per_tracer":max_tokens,
            "round1957_work_rungs_per_tracer_for_that_cap_excluding_anchor":4*max_tokens,
            "all_one_shot_carriers_spent_by_time_at_most":round(max(row["diameter"] for row in rows)/speed,8),
            "rows":[{k:round(float(v),7) if v is not None and k!="seam_label" else v
                     for k,v in row.items()} for row in rows]}
    payload = json.dumps(wire,indent=2)+"\n"
    path = HERE/"independent_results.json"
    if check:
        if path.read_text(encoding="utf-8")!=payload:
            raise SystemExit("stored independent results changed")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as out:
            out.write(payload)
    print("1958 independent OK",hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
