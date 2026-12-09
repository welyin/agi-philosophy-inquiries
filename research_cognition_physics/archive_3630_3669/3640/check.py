import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def material(cfg, phi):
    h = np.diag(cfg["static_onsite"]).astype(complex)
    for a,b,k,f in [(0,1,0,phi),(1,2,1,0.),(2,0,2,0.)]:
        h[a,b] = cfg["static_bonds"][k]*np.exp(1j*f)
        h[b,a] = h[a,b].conjugate()
    return h


def read_spectrum(h, delta):
    sites = [np.diag(row) for row in np.eye(3)]
    slopes = np.zeros((3,3))
    for a in (0,1):
        slopes[a,:2] = ((np.linalg.eigvalsh(h+delta*sites[a])
                        -np.linalg.eigvalsh(h-delta*sites[a]))/(2*delta))[:2]
        slopes[a,2] = 1-slopes[a,:2].sum()
    slopes[2] = 1-slopes[:2].sum(axis=0)
    return np.linalg.eigvalsh(h),slopes


def rebuild(energy, slopes, sign):
    first, second = np.sqrt(slopes[:2])
    lengths = first*second
    a,b,c = lengths
    cosine = (c*c-a*a-b*b)/(2*a*b)
    assert abs(cosine)<1
    z = b*(cosine+1j*np.sqrt(1-cosine**2))
    row = np.array([a,z,-a-z])/first
    matrix = np.array([first,row,np.cross(first,row).conj()])
    for u in (matrix,matrix.conj()):
        h = (u*energy) @ u.conj().T
        current = 2*(u[0,0].conjugate()*h[0,1]*u[1,0]).imag
        if np.sign(current)==sign:
            np.testing.assert_allclose(abs(u)**2,slopes,atol=2e-13)
            return h,current
    raise AssertionError("orientation needs a nondegenerate directed probe")


def thermal(h, beta):
    vals, basis = np.linalg.eigh(h)
    pop = np.exp(-beta*(vals-vals[0]))
    return (basis*(pop/pop.sum())) @ basis.conj().T


def propagate(h, rho, duration):
    levels, u = np.linalg.eigh(h)
    step = (u*np.exp(-1j*duration*levels)) @ u.conj().T
    return step @ rho @ step.conj().T


def experiment(h, cfg, beta, order):
    x = np.array([[0,1],[1,0]])
    picker = np.diag([0.,cfg["probe_gap"]])
    material_energy = np.kron(h,np.eye(2))
    probe_energy = np.kron(np.eye(3),picker)
    rho = np.kron(thermal(h,beta),thermal(picker,cfg["probe_inverse_temperature"]))
    reference = rho.copy()
    old = np.zeros_like(material_energy)
    work = 0.
    mean = lambda r,op: np.trace(r @ op).real
    for a,t in zip(order,cfg["contact_windows"]):
        contact = cfg["contact_strength"]*np.kron(np.diag(np.eye(3)[a]),x)
        work += mean(rho,contact-old)
        rho = propagate(material_energy+probe_energy+contact,rho,t)
        old = contact
    work -= mean(rho,old)
    probe = mean(rho-reference,probe_energy)
    change = mean(rho-reference,material_energy)
    np.testing.assert_allclose(work,probe+change,atol=1e-13)
    return np.array([probe,change,work])


def signed_window(h,beta,t):
    energy, u = np.linalg.eigh(h)
    population = np.exp(-beta*(energy-energy[0]))
    population /= population.sum()
    z = u[0,:]*u[1,:].conj()
    value = 0.
    for n in range(3):
        for m in range(n+1,3):
            gap = energy[m]-energy[n]
            value += 4*(population[n]-population[m])*(z[n].conj()*z[m]).imag*np.sin(t*gap)/gap
    return value


def compute(cfg):
    delta = cfg["step"]
    h = material(cfg,cfg["flux"])
    energy, slopes = read_spectrum(h,delta)
    spec = lambda phi: np.linalg.eigvalsh(material(cfg,phi))[0]
    sign = np.sign(spec(cfg["flux"]-delta)-spec(cfg["flux"]+delta))
    candidate, current = rebuild(energy,slopes,sign)
    mirror, _ = rebuild(energy,slopes,-sign)
    rows = []
    for beta in cfg["inverse_temperatures"]:
        holdouts = []
        for order in [(0,1),(1,0)]:
            prediction = experiment(candidate,cfg,beta,order)
            actual = experiment(h,cfg,beta,order)
            alternative = experiment(mirror,cfg,beta,order)
            np.testing.assert_allclose(prediction,actual,atol=2e-9,rtol=0)
            holdouts.append(dict(probe_gain=actual[0],material_gain=actual[1],switch_work=actual[2],
                                 mirror_probe_gain=alternative[0]))
        signed = signed_window(candidate,beta,cfg["response_time"])
        reverse = signed_window(mirror,beta,cfg["response_time"])
        np.testing.assert_allclose(reverse,-signed,atol=1e-12)
        np.testing.assert_allclose(signed,signed_window(h,beta,cfg["response_time"]),atol=2e-9)
        weak = dict(cfg, **cfg["weak_contact"], probe_gap=energy[1]-energy[0])
        weak_actual = experiment(h,weak,beta,(0,1))
        np.testing.assert_allclose(experiment(candidate,weak,beta,(0,1)),weak_actual,atol=2e-9,rtol=0)
        rows.append(dict(beta=beta,holdouts=holdouts,signed_thermal_response=signed,
                         resonant_contact=dict(probe_gain=weak_actual[0],material_gain=weak_actual[1],
                                               switch_work=weak_actual[2])))
    return dict(four_static_slopes=slopes[:2,:2].tolist(),gaps=np.diff(energy).tolist(),
                oriented_current_from_static_magnitudes=current,temperature_runs=rows)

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
