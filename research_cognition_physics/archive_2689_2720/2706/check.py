"""Check physical midpoint channels independently of the analytic obstruction."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
I = np.eye(2,dtype=complex)
X = np.array([[0,1],[1,0]],dtype=complex)
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])


def turn(axis, t):
    return np.cos(t)*I+1j*np.sin(t)*axis


def mid(u,v):
    relative = u.conj().T @ v
    values, basis = np.linalg.eig(relative)
    root = basis @ np.diag(np.exp(0.5j*np.angle(values))) @ np.linalg.inv(basis)
    return u @ root


def choi(matrix):
    return matrix.T.ravel()/np.sqrt(2)


def verify():
    phi = CFG["known_y_angle"]
    c = np.sin(phi)
    cos_phi = np.cos(phi)
    old = np.array([1,1j,2,-1j])/np.sqrt(7)
    residuals, predictions = [], []
    for theta in CFG["unknown_x_test_angles"]:
        u,v = turn(X,theta),turn(Y,phi)
        first = mid(u,v)
        second = mid(I,first)
        a = np.cos(theta) + cos_phi
        b = np.sin(theta)
        r = np.sqrt(2*(1+cos_phi*np.cos(theta)))
        raw = (r+a)*I+1j*(b*X+c*Y)
        out = raw/np.sqrt(float(np.trace(raw.conj().T@raw).real/2))
        residuals.extend([np.linalg.norm((u+v)/r-first), np.linalg.norm(out-second),
                          np.linalg.norm(np.kron(out-second,I)@old)])
        # The commuting-axis check really does use only quarter-duration inputs.
        same_axis = mid(I,mid(u,turn(X,phi)))
        residuals.append(np.linalg.norm(same_axis-turn(X,theta/4)@turn(X,phi/4)))
        naive = turn(Y,phi/4) @ turn(X,theta/4)
        aa,bb = choi(second),choi(naive)
        # This is a difference achievable in the original single-delivery query menu.
        distance = np.sqrt(max(0.,1-abs(np.vdot(aa,bb))**2))/4
        if abs(theta) < 1e-14:
            assert distance < 1e-7
            distance = 0.
        predictions.append({"x_angle":theta,"calibrated_first_norm":round(float(r/2),9),
                            "single_delivery_gap_of_axiswise_quarters":round(float(distance),9)})
    zero = np.pi + 1j*np.arccosh(1/cos_phi)
    def rhs(z):
        return 2*(1+cos_phi*np.cos(z))
    residuals.append(abs(rhs(zero)))
    derivative = abs(-2*cos_phi*np.sin(zero))
    assert derivative>0.1
    circle = zero + CFG["complex_circle_radius"]*np.exp(
        1j*np.linspace(0,2*np.pi,CFG["complex_samples"]))
    vals = rhs(circle)
    angles = np.unwrap(np.angle(vals))
    winding = (angles[-1]-angles[0])/(2*np.pi)
    continuous_roots = np.sqrt(abs(vals))*np.exp(0.5j*angles)
    residuals += [abs(winding-1),abs(continuous_roots[-1]+continuous_roots[0])]
    assert max(residuals)<1e-11
    return {"round":2706,"near_anchor_held_out":predictions,
            "simple_zero_real":round(float(zero.real),10), "simple_zero_imag":round(float(zero.imag),10),
            "magnitude_of_derivative_at_zero":round(float(derivative),10),
            "analytic_winding_around_zero":round(float(winding)),
            "largest_comparison_discrepancy_11dp":round(float(max(residuals)),11)}


if __name__=="__main__":
    data = (json.dumps(verify(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2706 verified",hashlib.sha256(data).hexdigest()[:12])
