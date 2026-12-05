"""Check independent square roots and a finite menu delivered before a site is chosen."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]])


def turn(axis, angle):
    return np.cos(angle)*I + 1j*np.sin(angle)*axis


def midpoint(u, v):
    values, vectors = np.linalg.eig(u.conj().T @ v)
    root = vectors @ np.diag(np.exp(0.5j*np.angle(values))) @ np.linalg.inv(vectors)
    return u @ root


def supplied_packet(theta, phis):
    roots = np.sqrt(2*(1+np.cos(phis)*np.cos(theta)))
    packet = np.r_[1.0,roots]
    return packet/np.linalg.norm(packet)


def deliver(packet, idx, u, v):
    # Physical row: balanced path, addressed source calls, then a single normalized readout.
    labels = len(packet)
    arms = np.zeros((labels,2,2,2),complex)
    for label in range(labels):
        for rail in range(2):
            operation = (u if rail == 0 else v) if label == 0 else I
            arms[label,rail] = packet[label]*operation/np.sqrt(2)
    read = np.zeros((labels,2))
    read[0,:] = 1/np.sqrt(3)
    read[idx+1,0] = 1/np.sqrt(3)
    return np.einsum("ab,abij->ij",read,arms)


def square_class_checks(phis):
    heights = np.arccosh(1/np.cos(phis))
    distance = np.min(np.diff(np.r_[0.0,heights]))
    radius = distance/5
    circle = np.exp(1j*np.linspace(0,2*np.pi,CFG["circle_points"]))
    parity = []
    for height in heights:
        z = np.pi + 1j*height + radius*circle
        fv = 2*(1+np.cos(z[:,None])*np.cos(phis[None,:]))
        phases = np.unwrap(np.angle(fv),axis=0)
        turns = (phases[-1]-phases[0])/(2*np.pi)
        assert np.max(abs(turns-np.rint(turns)))<1e-10
        parity.append(np.rint(turns).astype(int).tolist())
    assert np.array_equal(parity,np.eye(len(phis),dtype=int))
    return parity


def verify():
    phis = np.array(CFG["reference_angles"])
    rng = np.random.default_rng(CFG["seed"])
    old = rng.normal(size=(2,CFG["old_partner_dimension"]))+1j*rng.normal(
        size=(2,CFG["old_partner_dimension"]))
    old /= np.linalg.norm(old)
    errors = []
    dispatches = []
    for theta in CFG["source_test_angles"]:
        source = turn(X,theta)
        # One preparation for all requests; each test uses an independently supplied copy.
        packet = supplied_packet(theta,phis)
        for j,phi in enumerate(phis):
            site = turn(Y,phi)
            kraus = deliver(packet,j,source,site)
            target = midpoint(I,midpoint(source,site))
            probability = float(np.trace(kraus.conj().T @ kraus).real/2)
            actual = kraus/np.sqrt(probability)
            c = np.cos(theta)+np.cos(phi)
            r = np.sqrt(2*(1+np.cos(phi)*np.cos(theta)))
            real_formula = (2*r*r+2*r*c)*packet[0]**2/6
            errors += [np.linalg.norm(actual-target),np.linalg.norm(actual@old-target@old),
                       abs(probability-real_formula)]
            dispatches.append(probability)
    assert min(dispatches)>0 and max(dispatches)<1 and max(errors)<1e-12
    return {"round":2710, "predeclared_menu_size":len(phis),
            "registration_before_user_choice":True,
            "conditional_gate_checks":len(dispatches),
            "success_probability_range":[round(min(dispatches),9),round(max(dispatches),9)],
            "root_winding_matrix":square_class_checks(phis),
            "independent_sign_patterns_for_test_menu":2**len(phis),
            "largest_discrepancy_12dp":round(float(max(errors)),12)}


if __name__=="__main__":
    data = (json.dumps(verify(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2710 verified",hashlib.sha256(data).hexdigest()[:12])
