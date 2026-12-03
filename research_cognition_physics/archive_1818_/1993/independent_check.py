"""Exact thermodynamics, local spectrum and distributed gate fidelity of two Gibbs sources."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
Z = np.diag([1.,-1.])
Y = 1j * X @ Z
ID = np.eye(16)


def physical(a, b, c, d):
    return np.kron(np.kron(a,b), np.kron(c,d))


def marginal(rho, side):
    tensor = rho.reshape(4,4,4,4)
    return tensor.trace(axis1=1-side, axis2=3-side)


def negativity(rho):
    partial = rho.reshape(4,4,4,4).transpose(0,3,2,1).reshape(16,16)
    return (np.abs(np.linalg.eigvalsh(partial)).sum() - 1)/2


def calculate():
    # The four physical sites are A1,A2,B1,B2. Prepare both source
    # Hamiltonians at the shared station, before transport and unknown data.
    zz1 = physical(Z,I,Z,I)
    zz2 = physical(I,Z,I,Z)
    xx1 = physical(X,I,X,I)
    pc = (ID+zz1) @ (ID+zz2) / 4
    pq = (ID+zz1) @ (ID+xx1) / 4
    pulse = physical(Z,I,I,I)
    rows = {}
    for inverse_x in (1,3,9,81):
        x = 1/inverse_x
        f = 1/(1+3*x)
        negs, correlations, entropies, works, flagged_negs = [],[],[],[],[]
        for proj in (pc,pq):
            rho = (proj + x*(ID-proj))/(4*(1+3*x))
            np.testing.assert_allclose(rho, rho.T)
            np.testing.assert_allclose(marginal(rho,0), np.eye(4)/4)
            np.testing.assert_allclose(marginal(rho,1), np.eye(4)/4)
            spectrum = np.linalg.eigvalsh(rho)
            entropies.append(-sum(spectrum * np.log(spectrum)))
            negs.append(negativity(rho))
            # Propagator at time pi*hbar/gap, with the original contact active.
            evolve = 2*proj - ID
            correlations.append(np.trace(rho @ evolve @ pulse @ evolve @ pulse).real)
            np.testing.assert_allclose(np.trace(rho @ (ID-proj)),1-f)
            energies = []
            for pauli in (X,Y,Z):
                kicked = physical(pauli,I,I,I)
                energies.append(np.trace((ID-proj) @ (kicked @ rho @ kicked-rho)).real)
            works.append(energies)
            # Retain only the energy bin, with no discrimination inside a degenerate level.
            flagged_negs.append([negativity(proj/4),negativity((ID-proj)/12)])
        np.testing.assert_allclose(entropies[0],entropies[1],atol=1e-12)
        np.testing.assert_allclose(negs, [0,max(0,f-.5)],atol=1e-12)
        np.testing.assert_allclose(correlations,[1,(x-1)/(1+3*x)],atol=1e-12)
        contrast = f*(1-x)
        np.testing.assert_allclose(works, [[contrast,contrast,0],[contrast]*3],atol=1e-12)
        np.testing.assert_allclose(flagged_negs, [[0,0],[.5,0]],atol=1e-12)
        rows[str(inverse_x)] = {
            "sector_excited_population": round(1-f,10),
            "equal_entropy_nats": round(entropies[0],10),
            "best_half_diamond_C_Q": [.5, round(1-max(.5,f),10)],
            "local_real_Z_return_at_pi_C_Q": [1.,round(correlations[1],10)],
            "sum_work_three_orthogonal_pi_pulses_over_gap_C_Q":
                [round(sum(values),10) for values in works],
            "best_half_diamond_with_energy_record_C_Q": [.5,round((1-f)/2,10)],
        }
    # One wrong Bell label means one orthogonal Pauli byproduct after the CNOT.
    byproducts = [np.kron(a,b) for a in (I,Z) for b in (I,X)]
    gram = np.array([[np.trace(a.T @ b)/4 for a in byproducts] for b in byproducts])
    np.testing.assert_allclose(gram, np.eye(4))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE / "independent_results.json"
    if checking:
        if data != path.read_bytes():
            raise ValueError("thermal source comparison changed")
    else:
        path.write_bytes(data)
    print("1993 independent",hashlib.sha256(data).hexdigest()[:12])
