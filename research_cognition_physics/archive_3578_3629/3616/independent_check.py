"""Two independent clocks, an entangled route partner, and a finite record."""
import json
import math
import sys
from pathlib import Path

import numpy as np


I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
H = (X + Z) / math.sqrt(2)


def tensor(*args):
    ans = np.ones((1, 1))
    for a in args:
        ans = np.kron(ans, a)
    return ans


def environment(m, n, overlap):
    # axes: travelling route, original partner, local unobserved flag
    psi = np.zeros((2, 2, 2), complex)
    psi[0, 0, 0] = 1 / math.sqrt(2)
    psi[1, 1] = 1j * np.array([overlap, math.sqrt(1-overlap**2)]) / math.sqrt(2)
    psi[1] *= (-1)**m
    psi = np.einsum("ba,are->bre", H, psi)
    psi[1] *= (-1)**n
    return psi


def sample(overlap):
    env = np.array([environment(m, n, overlap) for m,n in np.ndindex(2, 2)])
    channel = env.reshape(4, -1) @ env.reshape(4, -1).conj().T
    classical = np.array([[np.mean([(-1)**((m-j)*a+(n-k)*b)
                                     for a,b in np.ndindex(2,2)])
                           for j,k in np.ndindex(2,2)] for m,n in np.ndindex(2,2)])
    np.testing.assert_allclose(channel, classical, atol=2e-14)
    # Independent |+> clocks. Keep both original partner and real clock probes.
    amplitudes = env.reshape(2,2,2,2,2).transpose(0,1,3,2,4).reshape(8,4) / 2
    rho = amplitudes @ amplitudes.conj().T
    no_cross = (rho + tensor(X,I,I) @ rho @ tensor(X,I,I)) / 2
    distance = np.sum(np.abs(np.linalg.eigvalsh(rho-no_cross))) / 2
    def mean(op):
        return float(np.trace(rho @ op).real)
    witness = mean(tensor(Z,X,Y))
    corr = mean(tensor(X,I,Z))
    np.testing.assert_allclose([witness,corr,distance],[overlap,1.,overlap/2],atol=1e-13)
    rows = []
    for b in range(2):
        clock_b = np.array([1., (-1.)**b]) / math.sqrt(2)
        block = np.einsum("j,ijkabc,b->ikac",clock_b,rho.reshape((2,)*6),clock_b)
        prob = np.trace(block.reshape(4,4)).real
        transpose = block.transpose(0,3,2,1).reshape(4,4) / prob
        negativity = float(-sum(min(v,0.) for v in np.linalg.eigvalsh(transpose)))
        rows.append({"b":b, "probability":float(prob), "negativity":negativity})
        assert abs(negativity-overlap/2)<1e-13
    tests = []
    for error in [0., .02]:
        w = 1-2*error
        theta = math.atan2(overlap*w, 1.)
        # The B signs in the second term are supplied by the actual read of clock 2.
        br = [math.cos(theta)*Z + sign*math.sin(theta)*Y for sign in [1,-1]]
        value = (w*w*mean(tensor(X,I,br[0]+br[1])) +
                 w**3*mean(tensor(Z,X,br[0]-br[1])))
        np.testing.assert_allclose(value,2*math.sqrt(w**4+overlap**2*w**6),atol=1e-13)
        tests.append({"readout_flip_per_site":error, "CHSH":value, "partner_angle":theta})
    return {"overlap":overlap, "unread_partner_full_channel_error":float(np.max(abs(channel-classical))),
            "records":rows, "three_site_Pauli_witness":witness,
            "distance_to_nearest_registered_positive_history":float(distance),
            "CHSH_all_events":tests,
            "shots_each_false_risk_le_0_01_binary_model": (math.ceil(8*math.log(100)/overlap**2)
                                                         if overlap else None)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-12))


if __name__=="__main__":
    output = {"samples":[sample(v) for v in [1., .6, .3, 0.]],
              "critical_overlap_two_percent_each":math.sqrt((1-.96**4)/.96**6)}
    path = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equal(output,json.loads(path.read_text(encoding="utf-8")))
        print("3616 independent OK: full channel, partner, conditional entanglement, noisy CHSH")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
