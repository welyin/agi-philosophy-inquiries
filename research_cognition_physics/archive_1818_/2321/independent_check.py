"""Exterior source degeneracy and an enclosed-mass assay using 14 local probes."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads((HERE / path).read_bytes())


def compact(x):
    return np.round(np.asarray(x), 8).tolist()


def low_bank():
    clock = load("../2320/inputs.json")
    slopes = load("../2319/results.json")["whole_packet_symmetric_parity_weights"]
    k = clock["illustrative_clock_hopping_in_Delta"]
    assert k == 20000 and clock["leaf_steps_per_arm"] == 8
    c = np.array([[1.,1,1],[-1,1,1],[0,-2,1],[0,0,-3]])/np.sqrt([2,6,12])
    blocks = np.zeros((147,147))
    # Reconstruct the clock from the archived pair coordinates. Use exact weights
    # in floating point rather than the nine-digit display values in round 2319.
    unit = np.eye(3)
    m = np.ones((3,3))/3-np.diag([0,1,3])
    lift = c @ m @ c.T
    total = 0.
    for arm,(i,j) in enumerate(itertools.combinations(range(4),2)):
        w = -2*lift[i,j]
        assert abs(w-(slopes["P"][arm]-slopes["B"][arm])) < 2e-9
        total += w
        swap = np.outer(c[i]-c[j],c[i]-c[j])-unit
        pages = [0,*range(1+arm*8,9+arm*8)]
        for left,right in zip(pages,pages[1:]):
            a,b = slice(3*left,3*left+3),slice(3*right,3*right+3)
            blocks[a,a] += k*unit
            blocks[b,b] += k*unit
            blocks[a,b] -= k*unit
            blocks[b,a] -= k*unit
        end = slice(3*pages[-1],3*pages[-1]+3)
        blocks[:3,end] += 49*w*swap/4
        blocks[end,:3] += 49*w*swap/4
    return np.linalg.eigvalsh(blocks+np.eye(147)*total/2)[:3]


def stencil():
    axes = np.r_[np.eye(3),-np.eye(3)]
    cube = np.array(list(itertools.product((-1.,1.),repeat=3)))/np.sqrt(3)
    directions = np.vstack([axes,cube])
    weights = np.r_[np.full(6,1/15),np.full(8,3/40)]
    assert abs(sum(weights)-1)<1e-12
    np.testing.assert_allclose(weights @ directions**4,[1/5]*3,atol=1e-14)
    assert abs(weights @ (directions[:,0]**2*directions[:,1]**2) - 1/15)<1e-14
    return directions,weights


def audit():
    levels = low_bank()
    delta = levels[-1]-levels[0]
    mass = (levels-levels[0]) / delta
    stations = 4*np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]])
    signs = np.array([1.,1.,-1.,-1.])
    a,r,b = 1/9,1/3,1.
    points = np.array([[8.,0,0],[0,11.,0],[4,6.,7.]])
    # Independent angular integration for a thin shell and radial integration
    # for a uniform ball, without replacing either by a point in the check.
    z, weight = np.polynomial.legendre.leggauss(32)
    y = (z+1)/2
    def shell(distance, radius):
        return np.sum(weight/np.sqrt(distance**2+radius**2-2*distance*radius*z))/2
    external = []
    for p in points:
        ds = np.linalg.norm(p-stations,axis=1)
        outside = np.reciprocal(ds)
        ball = [3*np.dot(weight/2,y*y*[shell(d,a*t) for t in y]) for d in ds]
        hull = [shell(d,b) for d in ds]
        np.testing.assert_allclose(ball,outside,atol=1e-13,rtol=0)
        np.testing.assert_allclose(hull,outside,atol=1e-13,rtol=0)
        external.append(-outside@signs)
    vec, w = stencil()
    u,v = a/r,r/b
    tail_in = u**6*(7-5*u*u)/(1-u*u)**2
    tail_out = 2*v**7*(3-2*v*v)/(1-v*v)**2
    allowance = tail_in+4*tail_out
    # Radial flux through a sphere in the source-free gap around +x.
    # All positions and readings use m=delta/c^2 and G as the mass/field units.
    x = stations[0]+r*vec
    def point_flux(position):
        dif = x-position
        return r*r*(w @ (np.einsum("ij,ij->i",vec,dif)/np.linalg.norm(dif,axis=1)**3))
    remote = sum(s*point_flux(p) for p,s in zip(stations[1:],signs[1:]))
    etas = [0.,.35,1.]
    measured = [eta*point_flux(stations[0])+remote for eta in etas]
    np.testing.assert_allclose(measured,etas,rtol=0,atol=allowance)
    # A non-spherical test with equal core/outer mass totals but arbitrary point
    # placement at the protected radii. The latter can bias the finite stencil.
    asym = []
    for eta in etas:
        components = [(eta,stations[0]+[a,0,0]),(1-eta,stations[0]+b*vec[6])]
        components.extend((s,p+[0,0,b]) for p,s in zip(stations[1:],signs[1:]))
        est = sum(s*point_flux(p) for s,p in components)
        assert abs(est-eta)<=allowance
        asym.append(est)
    return {
        "round":2321,"inventory":10,"clock_hopping":20000,"three_static_low_energies":compact(levels),
        "upper_minus_lower_gap":compact(delta),"source_eigenvalues_in_gap_units":compact(mass),
        "four_centers":compact(stations),"core_radius__gauss_radius__support_inner_radius":[a,r,b],
        "three_outside_points":compact(points),"exterior_core_and_shell_identical_potential_contrasts":compact(external),
        "max_bound_core__outer_per_unit_total_variation":compact([tail_in,tail_out]),
        "combined_structural_bound_in_gap_mass_units":compact(allowance),
        "assumed_differenced_acceleration_error_in_flux_units":.01,
        "combined_bound_including_meter":compact(allowance+.01),
        "core_fractions":etas,"14_readings_spherically_local_flux_estimates":compact(measured),
        "14_readings_asymmetric_flux_estimates":compact(asym), "experimental":False,
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=(json.dumps(audit(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if out!=path.read_bytes():
            raise SystemExit("2321 independent result mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(out)
    print("2321 independent",hashlib.sha256(out).hexdigest()[:12])
