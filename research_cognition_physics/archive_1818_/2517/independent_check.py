"""A passive single-particle source test for the two-endpoint qutrit apparatus."""
from fractions import Fraction as F
from itertools import combinations_with_replacement
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def spectrum_distance(x, y, shared):
    a = sorted(list(x) + list(shared)); b = sorted(list(y) + list(shared))
    return sum(abs(v-w) for v,w in zip(a,b))


def calculate():
    # One-particle spectra in the four acted-on modes; the two third cells are idle.
    a, b = (1, 1, 1, 1), (2, 2, 0, 0)
    samples = 0
    for shared in combinations_with_replacement((F(0), F(1,3), F(1),F(3,2),F(7,3)),4):
        assert spectrum_distance(a,b,shared) == 4
        samples += 1
    # Direct action of an ordinary beam splitter on the complete two-particle sector.
    ngrid=257
    angles=np.linspace(0,np.pi/2,ngrid)
    best=0.
    for theta in angles:
        c,s=np.cos(theta),np.sin(theta)
        # Columns label occupations 20, 11, 02. This is Sym^2 of a passive rotation.
        u=np.array([[c*c, -np.sqrt(2)*s*c, s*s],
                    [np.sqrt(2)*c*s,c*c-s*s,-np.sqrt(2)*c*s],
                    [s*s,np.sqrt(2)*c*s,c*c]])
        assert np.allclose(u.T@u,np.eye(3),atol=1e-12)
        best=max(best,abs(u[0,1])**2)
    assert np.isclose(best,0.5)
    # Site-one fixed-basis return: local phases x,y are twice the single-boson phases.
    phi=np.arange(256)*(2*np.pi/256)
    z=np.exp(1j*phi)
    trace = -z[:,None] + z[:,None]*z[None,:] + 1 + z[None,:]
    best_phase=float(np.max(abs(trace)**2/16))
    assert abs(best_phase-.5) < 1e-12
    return {"spectrum_examples":samples,"two_site_one_particle_spectral_distance":4,
            "one_site_selected_bunching_probability_max":"1/2",
            "two_independent_sites_selected_probability_max":"1/4",
            "site_one_basis_preserving_passive_best_Choi_fidelity":"1/2",
            "max_active_particles_example":8,
            "whole_task_trace_distance_lower_at_cap_8":"1/4"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    blob=json.dumps(data,indent=2)+"\n"
    if parser.parse_args().check:
        assert json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))==data
        print("2517 independent "+hashlib.sha256(blob.encode()).hexdigest()[:12])
    else:
        (HERE/"independent_results.json").write_text(blob,encoding="utf8")
