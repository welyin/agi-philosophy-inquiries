"""Interior indistinguishability with and without physical displacement levers."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(val):
    result = round(float(val), 9)
    return result if result else 0.


def close(val, other):
    np.testing.assert_allclose(val, other, atol=2e-11, rtol=2e-11)


def cube(periodic):
    sites = list(itertools.product(range(-3,4),repeat=3))
    index = {q:i for i,q in enumerate(sites)}
    lap = 6*np.eye(len(sites))
    for i,q in enumerate(sites):
        for axis in range(3):
            for step in (-1,1):
                other = list(q)
                other[axis] += step
                if periodic:
                    other[axis] = (other[axis]+3)%7-3
                if tuple(other) in index:
                    lap[i,index[tuple(other)]] -= 1
    return sites, index, lap


def four_sources(sites,index):
    force = np.zeros(len(sites))
    for point, sign in [((1,0,0),1),((-1,0,0),1),((0,1,0),-1),((0,-1,0),-1)]:
        force[index[point]] = sign
    close(force.sum(),0.)
    return force


def positive_spring_collar(sites, lap):
    conductor = np.array([max(map(abs,q))<=2 for q in sites])
    outside = ~conductor
    wall = .5
    wall_links = lap.sum(axis=1)
    scale = np.ones(len(sites))
    rhs = wall_links[outside]*wall-lap[np.ix_(outside,conductor)]@scale[conductor]
    scale[outside] = np.linalg.solve(lap[np.ix_(outside,outside)],rhs)
    ground = scale*(lap@scale-wall*wall_links)
    close(ground[outside],0.)
    close(ground[[max(map(abs,q))<=1 for q in sites]],0.)
    assert min(ground) > -2e-12 and max(ground) > .1
    springs = -scale[:,None]*lap*scale[None,:]
    np.fill_diagonal(springs,0.)
    reconstructed = np.diag(springs.sum(axis=1)+wall_links*scale*wall+ground)-springs
    close(reconstructed,scale[:,None]*lap*scale[None,:])


def congruence_trial():
    sites, index, lap = cube(False)
    positive_spring_collar(sites,lap)
    forces = four_sources(sites,index)
    interior = [i for i,q in enumerate(sites) if max(map(abs,q)) <= 2]
    scale = np.array([2. if x==3 else 1.5 if y==3 else 1. for x,y,z in sites])
    close(scale[interior],1.)
    stiffness = scale[:,None]*lap*scale[None,:]
    mass = np.diag(scale**2)
    n = len(sites)
    # The transfer matrix is tested on every independent inner station, not just one load.
    sources = np.eye(n)[:,interior]
    for z in (0.,.47+.33j,1.62+.18j):
        base = np.linalg.solve(lap-z*np.eye(n),sources)
        modified = np.linalg.solve(stiffness-z*mass,sources)
        close(base[interior],modified[interior])
        close(base,scale[:,None]*modified)
    u = np.linalg.solve(lap,forces)
    v = np.linalg.solve(stiffness,forces)
    far = index[(3,0,0)]
    close(v[far],u[far]/2)
    assert abs(u[far]) > 1e-3
    # Verify finite-time impulse and finite-temperature quantum covariances independently.
    def impulse_and_thermal(k, inverse_mass_sqrt):
        dyn = inverse_mass_sqrt[:,None]*k*inverse_mass_sqrt
        values, modes = np.linalg.eigh(dyn)
        freq = np.sqrt(values)
        modes = inverse_mass_sqrt[:,None]*modes
        impulse = (modes*(np.sin(3.7*freq)/freq))@modes.T
        cov = (modes*(.5/(freq*np.tanh(.85*freq/2))))@modes.T
        return impulse, cov
    baseline = impulse_and_thermal(lap,np.ones(n))
    alternative = impulse_and_thermal(stiffness,1/scale)
    for first,second in zip(baseline,alternative):
        close(first[np.ix_(interior,interior)],second[np.ix_(interior,interior)])
        close(second,first/(scale[:,None]*scale))
    probe = index[(2,0,0)]
    return {"interior_stations":len(interior),"cube_stations":n,
            "two_inner_probe_difference":rounded(u[probe]-u[index[(0,2,0)]]),
            "remote_node_static_quadrupole_base":rounded(u[far]),
            "remote_node_static_quadrupole_lever":rounded(v[far]),
            "remote_local_impulse_base":rounded(baseline[0][far,probe]),
            "remote_local_impulse_lever":rounded(alternative[0][far,probe]),
            "remote_local_symmetrized_thermal_covariance_base":rounded(baseline[1][far,probe]),
            "remote_local_symmetrized_thermal_covariance_lever":rounded(alternative[1][far,probe])}


def mirror_trial():
    sites,index,lap = cube(True)
    n = len(sites)
    force = four_sources(sites,index)
    plane = [i for i,(_,_,z) in enumerate(sites) if z==0]
    reflect = [index[(x,y,-z)] for x,y,z in sites]
    b = np.zeros(n)
    b[index[(1,0,2)]] = 1.
    b[index[(1,0,3)]] = -1.
    rb = b[reflect]
    kappa = 3.
    plus, minus = [lap+kappa*np.outer(edge,edge) for edge in (b,rb)]
    close(plus.sum(axis=1),0.)
    close(plus[np.ix_(reflect,reflect)],minus)
    sources = np.eye(n)[:,plane]
    z = .8+.2j
    f0, f1 = [np.linalg.solve(k-z*np.eye(n),sources) for k in (plus,minus)]
    close(f0[plane],f1[plane])
    # On zero-sum loads the projector fixing the mean does not contribute.
    mean_projector = np.ones((n,n))/n
    u, v, w = [np.linalg.solve(k+mean_projector,force) for k in (lap,plus,minus)]
    gb = np.linalg.solve(lap+mean_projector,b)
    close(v,u-kappa*gb*(b@u)/(1+kappa*(b@gb)))
    close(v[plane],w[plane])
    read = b-rb
    close(read@v,-read@w)
    assert abs(read@v)>1.e-4
    return {"plane_port_count":len(plane),"changed_bond_increment":kappa,
            "unmodified_local_bond_strain":rounded(b@u),
            "planar_probe_difference_both_models":rounded(v[index[(2,0,0)]]-v[index[(0,2,0)]]),
            "out_of_plane_bond_difference_positive_z_reinforcement":rounded(read@v),
            "out_of_plane_bond_difference_negative_z_reinforcement":rounded(read@w)}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = {"round":2325,"positive_local_levers":congruence_trial(),
              "translation_invariant_bond_energies":mirror_trial(),"experiment":False}
    data = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if data != path.read_bytes():
            raise SystemExit("2325 independent replay mismatch")
    else:
        with path.open("xb") as output:
            output.write(data)
    print("2325 independent",hashlib.sha256(data).hexdigest()[:12])
