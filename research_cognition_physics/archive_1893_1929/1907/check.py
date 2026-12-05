"""Check original six-boson preparations and their signed stress and response."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8-sig"))


def source_density(partner, sign, particles):
    """3 bosons split between modes 0 and partner; a second beam goes to one spectator."""
    dim = 4
    spectators = [j for j in range(dim) if j not in (0,partner)]
    density = np.zeros((dim,dim))
    for spectator in spectators:
        amplitudes = {}
        for n in range(particles+1):
            occ = [0]*dim
            occ[0], occ[partner], occ[spectator] = particles-n, n, particles
            amplitudes[tuple(occ)] = sign**n * math.sqrt(math.comb(particles,n)/2**particles)
        assert np.isclose(sum(abs(a)**2 for a in amplitudes.values()),1)
        for occ,amp in amplitudes.items():
            for j in range(dim):
                if occ[j] == 0:
                    continue
                removed = list(occ)
                removed[j] -= 1
                for i in range(dim):
                    target = removed.copy()
                    target[i] += 1
                    matrix = math.sqrt(occ[j]*(removed[i]+1))
                    density[i,j] += amp*amplitudes.get(tuple(target),0)*matrix/len(spectators)
    return density


def stress_tensor(p, p2, mass, xi):
    eta = np.diag([-1.,1.,1.,1.])
    energy = math.sqrt(mass**2+np.dot(p,p))
    a, b = np.r_[-energy,p], np.r_[-energy,p2]
    k = a-b
    q = k@eta@k
    minimal = (np.outer(a,b)+np.outer(b,a)-eta*(a@eta@b+mass**2))/2
    stress = minimal+xi*(np.outer(k,k)-q*eta)
    assert np.linalg.norm(k@eta@stress)<1e-10
    return stress


def run():
    cfg = read("inputs.json")
    material = read(cfg["material"])
    mass = read(cfg["native_mass"])["positive_masses_scalar_dirac"][0]
    p = np.array(cfg["source_modes"],dtype=float)
    assert p[0,1] == material["shear_end"] and p[0,0] == 1
    energy_sq = mass**2+np.dot(p[0],p[0])
    assert np.allclose(np.sum(p*p,axis=1)+mass**2,energy_sq)
    xi = cfg["source_curvature_coupling_example"]
    test = cfg["test_curvature_coupling_example"]
    a, h = cfg["contact_constant_in_8piG_units"], cfg["contact_derivative_in_8piG_units"]
    n = cfg["particles_per_source_beam"]
    eta = np.diag([-1.,1.,1.,1.])
    spectra, sources, normalized, probe_energies = [], [], [], []
    for j in (1,2,3):
        plus = source_density(j,1,n)
        minus = source_density(j,-1,n)
        contrast = (plus-minus)/2
        assert np.allclose((plus+minus)/2,np.eye(4)*n/2)
        expected = np.zeros_like(contrast)
        expected[0,j] = expected[j,0] = n/2
        assert np.allclose(contrast,expected) and np.isclose(np.trace(plus),2*n)
        k = p[0]-p[j]
        q = k@k
        stress = stress_tensor(p[0],p[j],mass,xi)
        b, c = stress[0,0], -np.sum(eta*stress)
        assert np.isclose(c-3*b,mass**2-3*energy_sq+q/4)
        spectra.append(q)
        sources.append((b,c))
        normalized.append(a+test*c-h*q)
        incident = -k/2 + np.array([0,0,cfg["probe_axial_momentum"]])
        assert np.dot(incident,incident) == np.dot(incident+k,incident+k)
        probe_energies.append(mass**2+np.dot(incident,incident))
    q = np.array(spectra)
    b,c = np.array(sources).T
    d = np.array(normalized)
    beta = .5-3*xi
    assert np.allclose(c,mass**2-beta*q)
    shift = cfg["competing_test_curvature_shift"]
    competing = (a-shift*mass**2)+(test+shift)*c-(h-shift*beta)*q
    assert np.allclose(d,competing)
    assert np.linalg.matrix_rank(np.c_[np.ones(3),c,-q]) == 2
    reconstructed_xi = .25+(b[1]-energy_sq)/q[1]
    assert np.isclose(reconstructed_xi,xi)
    assert np.allclose(c,mass**2+(3*reconstructed_xi-.5)*q)
    assert np.isclose(d[2],(16*d[1]-d[0])/15)
    assert np.allclose(1-(.5-3/6)*q,1)
    err = cfg["independent_local_energy_coefficient_error_at_q64"]/q[1]
    tidy = lambda series: [round(float(x),9) for x in series]
    return {"squared_spacelike_transfers":tidy(q),"source_single_energy_squared":energy_sq,
            "source_volume_integrated_number_occupancies_all_states": [n/2]*4,
            "half_difference_F_cosine_amplitude_times_E_volume": n,
            "probe_on_shell_energy_squared_by_channel":tidy(probe_energies),
            "local_energy_harmonic_per_F_at_xi_one_eighth":tidy(b),
            "curvature_harmonic_per_8piG_F_at_xi_one_eighth":tidy(c),
            "curvature_minus_three_energy":tidy(c-3*b),
            "probe_mass_response_per_8piG_F":tidy(d),
            "same_response_competitor_parameters_test_xi_a_h":tidy([test+shift,a-shift*mass**2,h-shift*beta]),
            "same_response_rank_including_derivative_contact":int(np.linalg.matrix_rank(np.c_[np.ones(3),c,-q])),
            "source_xi_max_error_from_q64_energy":round(float(err),9),
            "predicted_curvature_max_errors_at_q4_q68":tidy(3*q[[0,2]]*err)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    result = run()
    wire = json.dumps(result,indent=2)+"\n"
    if cli.parse_args().check:
        assert result == read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1907 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
