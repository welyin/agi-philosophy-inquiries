import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

EDGES = [(0,1),(1,2),(2,0)]


def strain_operator(diagonal, strengths, loop_real, branch):
    radii = np.sqrt(strengths)
    cosine = loop_real/np.prod(radii)
    if abs(cosine)>1:
        raise ValueError("inconsistent strain data")
    phase = cosine+1j*branch*np.sqrt(max(0.,1-cosine**2))
    v = np.diag(diagonal).astype(complex)
    for (a,b), value in zip(EDGES,[radii[0],radii[1],radii[2]*phase]):
        v[a,b] = value
        v[b,a] = value.conjugate()
    return v


def evolve(energy,v,load,time):
    en,u = np.linalg.eigh(np.diag(energy)+load*v)
    step = (u*np.exp(-1j*time*en)) @ u.conj().T
    return abs(step)**2


def cubic_envelope(levels,time):
    # Exponential is a quadratic polynomial of a three-level Hermitian matrix.
    _,b,c = np.linalg.solve(np.vander(levels,3,increasing=True),np.exp(-1j*time*levels))
    return -4*(b.conj()*c).imag


def infer(cfg,v):
    e = np.array(cfg["energy"])
    h0 = np.diag(e)
    delta = cfg["slope_probe"]
    levels = lambda load: np.linalg.eigvalsh(h0+load*v)
    d = (levels(delta)-levels(-delta))/(2*delta)
    loads = np.array(cfg["calibration_strains"])
    sample = np.array([levels(x) for x in loads])
    square = np.polynomial.polynomial.polyfit(loads,np.sum(sample**2,axis=1),2)
    det = np.polynomial.polynomial.polyfit(loads,np.prod(sample,axis=1),3)
    opposite = e[[2,0,1]]
    diag_poly = np.array([1.])
    for en,slope in zip(e,d):
        diag_poly = np.polynomial.polynomial.polymul(diag_poly,[en,slope])
    total = (square[2]-d@d)/2
    weighted = diag_poly[2]-det[2]
    x01 = abs(v[0,1])**2
    x = np.linalg.solve(np.array([[1,1,1],opposite,[1,0,0]]),[total,weighted,x01])
    real = (det[3]-np.prod(d)+d[[2,0,1]]@x)/2
    test_load,t = cfg["orientation_probe"]
    orientation = evolve(e,v,test_load,t)
    odd = orientation[1,0]-orientation[0,1]
    envelope = cubic_envelope(levels(test_load),t)*test_load**3
    assert abs(envelope)>1.e-4
    sign = np.sign(odd/envelope)
    return d,x,real,sign,odd


def compute(cfg):
    e = np.array(cfg["energy"]); x0 = np.array(cfg["couplings"])**2
    real0 = np.prod(cfg["couplings"])*np.cos(cfg["loop_angle"])
    v = strain_operator(cfg["diagonal"],x0,real0,1)
    d,x,real,sign,at_cal = infer(cfg,v)
    inferred = strain_operator(d,x,real,sign)
    np.testing.assert_allclose(inferred,v,atol=2e-10)
    # Without one force line the isospectral pencils allow continuous changes.
    opp = e[[2,0,1]]; opposite_d = d[[2,0,1]]
    homogeneous = np.cross(np.ones(3),opp)
    shifted = x+cfg["strength_shift"]*homogeneous/np.max(abs(homogeneous))
    shifted_real = real+opposite_d@(shifted-x)/2
    competitor = strain_operator(d,shifted,shifted_real,sign)
    for load in (-1.,-.29,.72,1.08):
        levels = np.linalg.eigvalsh(np.diag(e)+load*v)
        np.testing.assert_allclose(np.linalg.eigvalsh(np.diag(e)+load*competitor),levels,atol=1e-10)
    rows = []
    for load,t,beta in cfg["holdouts"]:
        p = np.exp(-beta*(e-e[0]));p /= p.sum()
        transition = evolve(e,v,load,t)
        reverse = evolve(e,inferred.conj(),load,t)
        np.testing.assert_allclose(reverse,transition.T,atol=2e-10)
        np.testing.assert_allclose(transition,evolve(e,inferred,load,t),atol=2e-10)
        loaded = np.diag(e)+load*v
        phase = np.imag(v[0,1]*v[1,2]*v[2,0])
        predicted = cubic_envelope(np.linalg.eigvalsh(loaded),t)*load**3*phase
        odd = transition[1,0]-transition[0,1]
        np.testing.assert_allclose(odd,predicted,atol=5e-14)
        work = e@(transition@p-p)
        mirror_work = e@(reverse@p-p)
        thermal = p@np.array([e[1]-e[2],e[2]-e[0],e[0]-e[1]])
        np.testing.assert_allclose(work-mirror_work,odd*thermal,atol=2e-11)
        assert work>=0 and mirror_work>=0
        rows.append(dict(load=load,time=t,beta=beta,directed_transition_difference=odd,
                         work=work,mirror_work=mirror_work,work_difference=work-mirror_work))
    return dict(diagonal_slopes=d.tolist(),inferred_strengths=x.tolist(),
                alternative_same_static_strengths=shifted.tolist(),loop_real=real,
                loop_imag=float(np.imag(v[0,1]*v[1,2]*v[2,0])),
                orientation_calibration_difference=at_cal,windows=rows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
