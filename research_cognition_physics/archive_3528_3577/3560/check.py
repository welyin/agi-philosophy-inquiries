"""Two mirror-related physical deformations of an equilateral exchange triangle."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SITES = np.array([[1/np.sqrt(3),0],[-0.5/np.sqrt(3),0.5],[-0.5/np.sqrt(3),-0.5]])
BASIS = np.array([[2/np.sqrt(6),0],[-1/np.sqrt(6),1/np.sqrt(2)],
                  [-1/np.sqrt(6),-1/np.sqrt(2)]])
PARITY = np.diag([1.,-1.])


def hamiltonians(u, v, slope):
    size = len(u)
    length = np.hypot(u,v)
    factor = np.ones_like(length)
    np.divide(np.sinh(length),length,out=factor,where=length!=0)
    mat = np.zeros((size,2,2))
    mat[:,0,0] = np.cosh(length) + factor*u
    mat[:,1,1] = np.cosh(length) - factor*u
    mat[:,0,1] = mat[:,1,0] = factor*v
    out = np.zeros((size,2,2))
    for i,j in ((0,1),(1,2),(2,0)):
        actual = mat @ (SITES[i]-SITES[j])
        coupling = np.exp(-slope*(np.linalg.norm(actual,axis=1)-1))
        diff = BASIS[i]-BASIS[j]
        out += coupling[:,None,None]*np.outer(diff,diff)
    return out


def run(cfg, centre, time, slices):
    frac = np.arange(slices+1)/slices
    theta = np.pi*(3*frac**2-2*frac**3)
    u = centre + cfg["radius"]*np.cos(theta)
    v = cfg["radius"]*np.sin(theta)
    plus = hamiltonians(u,v,cfg["distance_slope"])
    minus = hamiltonians(u,-v,cfg["distance_slope"])
    np.testing.assert_allclose(minus,PARITY@plus@PARITY,atol=2e-14)
    init_val, init_vec = np.linalg.eigh(plus[0])
    final_val, final_vec = np.linalg.eigh(plus[-1])
    init = init_vec[:,0].astype(complex)
    si = round(float(init.real@PARITY@init.real))
    sf = round(float(final_vec[:,0]@PARITY@final_vec[:,0]))
    assert abs(si)==abs(sf)==1

    def evolution(arr):
        mid = (arr[1:]+arr[:-1])/2
        mean = np.trace(mid,axis1=1,axis2=2)/2
        h = mid - mean[:,None,None]*np.eye(2)
        split = np.hypot(h[:,0,0],h[:,0,1])
        dt = time/slices
        unitaries = np.cos(split*dt)[:,None,None]*np.eye(2) - (
            1j*dt*np.sinc(split*dt/np.pi)[:,None,None]*h)
        unitaries *= np.exp(-1j*mean*dt)[:,None,None]
        state = init.copy()
        work = 0.
        for k,gate in enumerate(unitaries):
            # Switch to the midpoint Hamiltonian, evolve, then switch to endpoint.
            delta = mid[k]-arr[k]
            work += np.vdot(state,delta@state).real
            state = gate@state
            work += np.vdot(state,delta@state).real
        assert abs(np.vdot(state,state)-1)<2e-11
        return state,work

    upper, work = evolution(plus)
    lower, other_work = evolution(minus)
    echo = np.vdot(lower,upper)
    dark = np.vdot((upper-lower)/2,(upper-lower)/2).real
    flip = (1-si*np.vdot(upper,PARITY@upper).real)/2
    ground = abs(np.vdot(final_vec[:,0],upper))**2
    assert abs(echo.imag)<1e-11 and abs(dark-flip)<1e-11
    assert abs(work-other_work)<1e-11
    assert abs(work-(np.vdot(upper,plus[-1]@upper).real-init_val[0]))<5e-11
    assert abs(ground-(dark if si!=sf else 1-dark))<2e-11
    return {"initial_parity":si,"final_lower_parity":sf,"minimum_gap":float(
                np.min(np.diff(np.linalg.eigvalsh(plus),axis=1))),
            "ancilla_minus":dark,"arm_overlap":echo.real,"final_lower_population":ground,
            "control_net_work":work,"initial_lower_energy":init_val[0],
            "final_lower_energy":final_val[0]}


def compute(cfg):
    result = {}
    for label,centre in (("enclosing",0.),("nonenclosing",cfg["nonenclosing_center"])):
        result[label] = {}
        for time in cfg["passage_times"]:
            fine = run(cfg,centre,time,cfg["clock_steps"])
            coarse = run(cfg,centre,time,cfg["clock_steps"]//2)
            assert abs(fine["ancilla_minus"]-coarse["ancilla_minus"]) < 2e-6
            result[label][str(time)] = fine
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = compute(json.loads((HERE/"inputs.json").read_bytes()))
    out = HERE/"results.json"
    if parser.parse_args().check:
        saved = json.loads(out.read_bytes())
        for label,group in data.items():
            for t,row in group.items():
                for key,val in row.items():
                    np.testing.assert_allclose(val,saved[label][t][key],rtol=2e-8,atol=3e-11)
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
