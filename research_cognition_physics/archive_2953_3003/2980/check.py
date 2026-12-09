"""Oriented triangle transport, reciprocal spin interference and finite unknown-partner recovery."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])
I = np.eye(2,dtype=complex)


def rotation(axis, angle):
    return math.cos(angle/2)*I-1j*math.sin(angle/2)*np.tensordot(axis,SIGMA,axes=1)


def edge(a,b):
    # LC parallel transport along a great circle is the ambient SO(4) plane rotation.
    c = a@b
    s = math.sqrt(1-c*c)
    t = (b-c*a)/s
    return np.eye(4)+(c-1)*(np.outer(a,a)+np.outer(t,t))+s*(np.outer(t,a)-np.outer(a,t))


def triangle(i,j,angle):
    e = np.eye(4)
    north, u = e[3],e[i]
    v = u*math.cos(angle)+e[j]*math.sin(angle)
    word = edge(v,north)@edge(u,v)@edge(north,u)
    assert np.max(abs(word@north-north))<1e-12
    return word[:3,:3]


def induced_spin(r):
    # All primitive triangles are continuously oriented with angle between zero and pi.
    scalar = math.sqrt(1+np.trace(r))/2
    cross = np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])/(4*scalar)
    return scalar*I-1j*np.tensordot(cross,SIGMA,axes=1)


def port(unitary,phase=0.):
    rev = np.exp(1j*phase)*unitary.conj().T
    return (unitary+rev)/2,(unitary-rev)/2


def scalar_probability(k):
    eff = k.conj().T@k
    p = np.trace(eff).real/2
    assert np.linalg.norm(eff-p*I)<1e-12
    return float(p)


def close(x,y):
    return bool(np.max(abs(np.asarray(x)-np.asarray(y)))<1e-12)


def calc(para):
    radius = para["spatial_sphere_radius"]
    ax,ay,az=para["primitive_angles"]
    axes = np.eye(3)
    # The field calibration observes both transverse spin quadratures on disposable samples.
    training = para["training_duration"]
    raw = para["field_strength"]*training
    gain = math.atan2(math.sin(raw*para["active_zeeman_gain"]),math.cos(raw*para["active_zeeman_gain"]))/raw
    assert 0 < gain < 2
    flat = [rotation(v,gain*t) for v,t in zip(axes,(ax,ay,az))]
    geo = [induced_spin(triangle(1,2,ax)),induced_spin(triangle(2,0,ay)),flat[2]]
    assert all(close(a,b) for a,b in zip(geo,flat))
    theta = para["scalar_bypass_coupling"]*6/radius**2*para["bypass_dwell"]
    M = para["maximum_comparator_calls"]
    eps = para["half_diamond_per_instrument_use"]
    eta = math.sqrt(math.log(2/para["probability_confidence_failure_per_setting"])
                    /(2*para["probability_sampling_trials_per_setting"]))
    bell = np.array([1.,0,0,1])/math.sqrt(2)
    cases={}
    for label,(a,b) in {"x_then_y":(geo[0],geo[1]),"y_then_x":(geo[1],geo[0])}.items():
        h = geo[2]@b@a
        plus,minus = port(h)
        good = scalar_probability(plus)
        bad = scalar_probability(minus)
        assert close(plus,np.trace(h).real*I/2) and close(minus@minus,-bad*I)
        assert close(good+bad,1)
        # Exact success branches K+, and K- K+^j K- work on any spectator space.
        for j in range(M-1):
            returned = np.kron(minus@np.linalg.matrix_power(plus,j)@minus,I)@bell
            assert close(returned, -bad*(np.trace(h).real/2)**j*bell)
        unresolved = bad*good**(M-1)
        assert abs(2-good**(M-1)-(1+sum(bad*good**(n-1) for n in range(1,M))))<1e-12
        assert close(scalar_probability(port(h.conj().T)[0]),good)
        wrong = geo[2]@(b@a+(b@a).conj().T)/2
        p_wrong = scalar_probability(wrong)
        switched = scalar_probability(port(h,theta)[0])
        assert close(switched,1-good)
        # Equal curvature at all points and holonomy of a spin connection are distinct inputs.
        cases[label] = dict(p_plus=good,p_minus=bad,wrong_common_last_p_plus=p_wrong,
                            bounded_calls=M,flagged_unrestored_probability=unresolved,
                            mean_calls_truncated=2-good**(M-1),total_unflagged_channel_error_bound=M*eps+unresolved,
                            bypass_at_registered_radius_p_plus=switched)
    T_move = radius*(2*math.pi+ax+ay)/para["worldline_speed"]
    T_ports = 6*math.pi/(2*para["link_transfer_J"])
    controller_error = 2*(ax+ay+az)/math.sqrt(2*para["finite_control_reference_spin"])
    assert controller_error<eps
    return dict(measured_gain=gain,active_z_training=[math.cos(raw*gain),math.sin(raw*gain)],
                primitive_geometric_SO3=[triangle(1,2,ax).tolist(),triangle(2,0,ay).tolist()],
                rows=cases,one_call_probability_halfwidth=eta+eps,
                moving_duration_per_word=T_move,local_transfer_time_for_six_handoffs=T_ports,
                finite_control_reference_half_diamond_budget=controller_error,
                single_bypass_phase=theta,worst_over_unknown_words_unrestored=((M-1)/M)**(M-1)/M)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items(): compare(v,b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-14)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    answer=calc(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf8")
    else:
        compare(answer,json.loads(target.read_bytes()))
        print("2980 oriented geometric holonomies, active receipts and arbitrary-partner recovery verified.")

