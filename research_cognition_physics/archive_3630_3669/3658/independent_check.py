"""Fourier loads of two force-balanced optical frames, with signed elastic stress."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ELL = 6.0
HEIGHT = 1.0
CENTER = 2.0
PRESSURE_FORCE = 1.0
RUNNING_ENERGY_PER_LENGTH = 1.0


def segment(p, r, k):
    p = np.asarray(p, dtype=float)
    r = np.asarray(r, dtype=float)
    edge = r-p
    length = np.linalg.norm(edge)
    phase = np.exp(-0.5j * np.dot(k, r+p))
    return edge/length, length*phase*np.sinc(np.dot(k,edge)/(2*np.pi))


def current(k, axis):
    e = np.eye(3)[axis]
    z = np.array([0.,0.,1.])
    result = np.zeros(3, dtype=complex)
    angular = np.zeros(3)
    for center, sign in ((CENTER,1.),(-CENTER,-1.)):
        lo, hi = (center-HEIGHT)*z, (center+HEIGHT)*z
        v = [lo-ELL/2*e, lo+ELL/2*e, hi+ELL/2*e, hi-ELL/2*e]
        for start, end in zip(v,v[1:]+v[:1]):
            t, amp = segment(start,end,k)
            result += sign*RUNNING_ENERGY_PER_LENGTH*amp*t
            angular += sign*RUNNING_ENERGY_PER_LENGTH*np.cross(start,end)
    return result, angular


def cavity_stress(k, axis, bent=True):
    e = np.eye(3)[axis]
    z = np.array([0.,0.,1.])
    a, b = -ELL*e/2, ELL*e/2
    links = [(a,b,PRESSURE_FORCE)]
    if bent:
        c, d = HEIGHT*z,-HEIGHT*z
        length = np.linalg.norm(a-c)
        tension = PRESSURE_FORCE*length/ELL
        for end in (a,b):
            for middle in (c,d):
                links.append((end,middle,-tension))
        links.append((c,d,2*PRESSURE_FORCE*HEIGHT/ELL))
    else:
        links.append((a,b,-PRESSURE_FORCE))
    total = np.zeros((3,3),dtype=complex)
    forces = {}
    for start, end, load in links:
        t, amp = segment(start,end,k)
        total += load*amp*np.outer(t,t)
        for vertex, vector in ((tuple(start),load*t), (tuple(end),-load*t)):
            forces[vertex] = forces.get(vertex,np.zeros(3))+vector
    assert max(np.linalg.norm(f) for f in forces.values()) < 5e-15
    return total


def fractional_norm_error(value, axis):
    expected = np.asarray(axis).reshape(-1)
    vec = np.asarray(value).reshape(-1)
    projected = np.vdot(expected,vec)/np.vdot(expected,expected)*expected
    return float(np.linalg.norm(vec-projected)/np.linalg.norm(vec))


def calculate():
    z = np.eye(3)[2]
    d = np.diag([1.,-1.,0.])/np.sqrt(2)
    tab = {}
    for label,q in (("working_q_pi_over_4",np.pi/4),("null_q_pi_over_2",np.pi/2)):
        k = q*z
        j, angular = current(k,0)
        stress = (cavity_stress(k,0)-cavity_stress(k,1))/2
        flat = (cavity_stress(k,0,False)-cavity_stress(k,1,False))/2
        acoustic = float(np.vdot(d,stress).real)
        predicted = PRESSURE_FORCE*ELL*(1-np.sinc(q*HEIGHT/np.pi))/np.sqrt(2)
        assert np.allclose(angular,0)
        assert abs(acoustic-predicted)<1e-13
        j_expected = 4*RUNNING_ENERGY_PER_LENGTH*ELL*np.sin(q*HEIGHT)*np.sin(q*CENTER)
        assert np.linalg.norm(j-j_expected*np.eye(3)[0])<1e-13
        tab[label] = dict(flow=float(j[0].real), shear=acoustic,
                          straight_tie_shear=float(np.linalg.norm(flat)),
                          dust_half_contrast_per_mass=float((1-np.cos(q*HEIGHT))/2),
                          shear_over_stored_light=acoustic/(ELL*PRESSURE_FORCE))
    tilts = {}
    for deg in (1,3,5):
        ang = np.deg2rad(deg)
        k = (np.pi/4)*np.array([np.sin(ang)*.8,np.sin(ang)*.6,np.cos(ang)])
        j,angmom = current(k,0)
        s = (cavity_stress(k,0)-cavity_stress(k,1))/2
        assert abs(k@j)<1e-13 and np.linalg.norm(k@s)<1e-13
        tilts[str(deg)] = dict(flow_leak_norm=fractional_norm_error(j,np.eye(3)[0]),
                               stress_leak_norm=fractional_norm_error(s,d),
                               shear_projected=float(np.vdot(d,s).real))
    assert np.linalg.norm(cavity_stress(np.zeros(3),0))<1e-13
    assert np.linalg.norm(current(np.zeros(3),0)[0])<1e-13
    return dict(geometry=dict(length=ELL,frame_height=HEIGHT,loop_center_offset=CENTER,
                              pressure_force=PRESSURE_FORCE,running_energy_per_length=RUNNING_ENERGY_PER_LENGTH),
                opened_ports=tab, tilted_vector_3_4_inplane=tilts,
                equal_axial_field_phase_reference_step=np.pi,
                maximum_Ward_and_vertex_residual_below=1e-13)


def normalize(x):
    if isinstance(x,dict):
        return {k:normalize(v) for k,v in x.items()}
    if isinstance(x,float):
        return 0.0 if abs(x)<1e-13 else float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=normalize(calculate())
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("3658 independent mismatch")
        print("3658 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

