from pathlib import Path
import argparse
import json
import math

import numpy as np
from numpy.polynomial.legendre import leggauss


root = Path(__file__).resolve().parent
cfg = json.loads((root/"inputs.json").read_text(encoding="utf8"))


def calculate():
    s, b, a = np.sqrt(cfg["mixing_sin2"])
    cs, cb, ca = np.sqrt(1-np.array(cfg["mixing_sin2"]))
    phase = np.exp(1j*math.pi*cfg["dirac_phase_in_pi"])
    r12 = np.array([[cs,s,0],[-s,cs,0],[0,0,1]],complex)
    r13 = np.array([[ca,0,a/phase],[0,1,0],[-a*phase,0,ca]],complex)
    r23 = np.array([[1,0,0],[0,cb,b],[0,-b,cb]],complex)
    u = r23@r13@r12
    np.testing.assert_allclose(u.conj().T@u,np.eye(3),atol=5e-16)
    dp = np.array([0.,cfg["neutral_delta21_eV2"],cfg["neutral_delta31_eV2"]])
    p0 = cfg["central_momentum_eV"]
    m0 = cfg["neutral_lightest_eV"]
    def spacings(p):
        return dp/(np.hypot(p, np.sqrt(m0*m0+dp)) + np.hypot(p,m0))
    t0 = np.pi/spacings(p0)[2]
    nodes,w = leggauss(18)
    # Smooth finite packet g propto (1-|x|^2)^2 inside unit ball (C1 across edge).
    # Angular azimuth has integrated out by axial symmetry.
    rad = (nodes+1)/2
    quadr = np.outer(w/2*rad**2*(1-rad**2)**4,w/2)
    quadr /= quadr.sum()
    eta = cfg["relative_momentum_radius"]
    mod = np.sqrt(1+(eta*rad[:,None])**2+2*eta*rad[:,None]*nodes[None,:])
    freq = np.stack([spacings(p0*x) for x in mod.ravel()]).reshape(*mod.shape,3)
    table = []
    for j in (-1,0,1):
        t = t0*(1+j*cfg["relative_time_window"])
        amp = u@np.diag(np.sum(quadr[:,:,None]*np.exp(-1j*t*freq),axis=(0,1)))@u.conj().T
        table.append([float(abs(amp[0,1])**2),float(abs(amp[1,0])**2)])
    x,w = leggauss(30)
    r = (x+1)/2
    grad2 = np.dot(w,16*r**4*(1-r**2)**2)/np.dot(w,r*r*(1-r*r)**4)
    assert grad2 < 36
    center_gap = abs(table[1][0]-table[1][1])
    assert .02<center_gap<.03
    assert max(abs(abs(f-g)-center_gap) for f,g in table)<1e-6
    ratio = cfg["tau_MeV"]/cfg["electron_MeV"]
    optimum = .5*math.log(ratio/2)
    assert abs(2*math.exp(2*optimum)/ratio-1)<1e-12
    return dict(two_direction_probabilities=table,
                central_probability_difference=center_gap,
                rms_unit_packet_derivative=math.sqrt(grad2),
                optimal_log_matching_error=optimum)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    p=root/"independent_results.json"
    if args.check:
        saved=json.loads(p.read_text(encoding="utf8"))
        for k,val in result.items():
            np.testing.assert_allclose(saved[k],val,atol=1e-12,rtol=1e-12)
    else:
        p.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2822 independent: complex mixing, radial/angular packet quadrature, inversion of pole matching")
