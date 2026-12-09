"""Finite, isolated partitioning quench; Hamiltonians act on Majorana sites."""
import json
import math
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def leg(cells, matter, handle):
    d = math.sqrt(matter*handle)
    links = 2*np.tile(np.array([matter, d, handle, d]), cells)[:-1]
    return np.diag(links,1)+np.diag(links,-1)


def occupation(energies, temperature):
    return (1-np.tanh(energies/(2*temperature)))/2


def quench(cells, defect, th, tc):
    left, right = leg(cells,.05,.032),leg(cells,.05,.05)
    size = len(left)
    full = np.zeros((2*size,2*size))
    full[:size,:size] = left
    full[size:,size:] = right
    full[size-1,size] = full[size,size-1] = 2*defect
    energies,modes = np.linalg.eigh(full)
    assert min(np.diff(energies)) > 1e-15
    hot = np.zeros_like(full)
    odd = np.zeros_like(full)
    for idx,block in enumerate([left,right]):
        spec,basis = np.linalg.eigh(block)
        ph,pc = occupation(spec,th),occupation(spec,tc)
        subsection = slice(idx*size,(idx+1)*size)
        overlap = modes[subsection,:].T @ basis
        hot += (overlap*(ph if idx==0 else pc))@overlap.T
        odd += ((.5 if idx==0 else -.5)*overlap*(ph-pc))@overlap.T
    delta = energies[:,None]-energies[None,:]
    j = size-1
    weights = [np.outer(modes[j-1],modes[j+1]),np.outer(modes[j],modes[j+2]),
               np.outer(modes[j],modes[j+1])]
    def current_pair(cov, kernel):
        return np.array([2*defect*full[j-1,j]*np.sum(weights[0]*cov*kernel.imag),
                         2*defect*full[j+1,j+2]*np.sum(weights[1]*cov*kernel.imag)])
    windows = {}
    reference = math.pi/24*(th*th-tc*tc)
    for start,end in [(0,100),(600,1000),(1000,1600)]:
        avg = np.exp(-1j*delta*(start+end)/2)*np.sinc(delta*(end-start)/(2*math.pi))
        even_raw = current_pair(hot,avg)
        antisym = current_pair(odd,avg)
        link_delta = 2*defect*np.sum(weights[2]*hot*(np.cos(delta*end)-np.cos(delta*start)))
        error = (even_raw[0]-even_raw[1])*(end-start)-link_delta
        assert abs(error) < 1e-12
        windows[f"{start}_{end}"] = {"hot_left_raw_current_L_R":even_raw.tolist(),
                    "swapped_temperature_odd_current_L_R":antisym.tolist(),
                    "odd_mean_current_over_ideal":antisym.mean()/reference,
                    "change_in_contact_energy_hot_left":link_delta,"energy_balance_error":error}
    s2=defect**2/(.032*.05)
    return {"whole_sites":2*size,"cells_per_side":cells,"handle_to_right_contrast":defect,
            "hot_temperature":th,"cold_temperature":tc,"infrared_transmission":4*s2/(1+s2)**2,
            "ideal_heat_current":reference,"windows":windows}


def calculate():
    return [quench(n,d,.004,.002) for n,d in [(64,.02),(96,.02),(96,.04),(96,.06),(96,.08)]]


def compare(rows,saved):
    if isinstance(rows,dict):
        assert rows.keys()==saved.keys()
        for key in rows:
            compare(rows[key],saved[key])
    elif isinstance(rows,list) and rows and isinstance(rows[0],dict):
        assert len(rows)==len(saved)
        for x,y in zip(rows,saved):
            compare(x,y)
    else:
        np.testing.assert_allclose(rows,saved,atol=2e-12,rtol=1e-8)


if __name__=="__main__":
    result = calculate()
    p=BASE/"independent_results.json"
    if "--check" in sys.argv:
        compare(result,json.loads(p.read_text(encoding="utf8")))
        print("3367 finite Majorana leads, switched thermal current and contact-energy balance verified")
    else:
        p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
