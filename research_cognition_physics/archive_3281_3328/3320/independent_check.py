"""Independent species-resolved scale vertices and finite-size form factors at fixed charge."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("bound3308",HERE.parent/"3308"/"check.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
Q_VALUES=(2000,4000)
WAVENUMBERS=(0,.25,.6)


def ports(q,mesh):
    r,u,v,om=previous.solve(q,32,mesh)
    h=r[0]
    f=u/r
    sig=v/r
    center=(4*sig[0]-sig[1])/3
    grad=np.gradient(np.r_[center,sig,0],h)[1:-1]
    w=4*np.pi*h*r*r
    mass=previous.observables((r,u,v,om),4)["E"]
    values=np.array([2*f*f*(1-sig)**2,sig*sig,2*f*f*sig*(1-sig)])
    rows=[]
    for k in WAVENUMBERS:
        measure=w*np.sinc(k*r/np.pi)
        response=values@measure
        grad_part=grad**2@measure
        identity=(1+k*k/2)*response[1]+grad_part
        rows.append({"k":k,"species_m_M_v":response.tolist(),"common":sum(response),
                     "weighted_neutral_gradient":grad_part,
                     "neutral_eom_difference":response[2]-identity,
                     "derivative_completion_per_unit_c":k*k*response[1]})
        assert abs(response[2]-identity)<.06
    assert abs(rows[0]["species_m_M_v"][2]-2*(mass-om*q))<.11
    assert abs(rows[0]["common"]-mass)<.11
    return {"Q":q,"omega":om,"mass":mass,"rows":rows,
            "v_charge_legendre_identity":2*(mass-om*q)}


def scaled_v_energy(q,v,mesh):
    qscaled=q/v**2
    state=previous.solve(qscaled,32,mesh)
    return v*v*previous.observables(state,4)["E"]


def scaled_ledger(q):
    r,u,v,omega=previous.solve(q,32,1280)
    def totals(scale):
        x=r/scale
        step=x[0]
        f,sig=u/x,v/x
        w=omega*scale
        measure=4*np.pi*step*x**2
        kinetic=4*np.pi/step*(np.sum(np.diff(np.pad(u,1))**2)+.5*np.sum(np.diff(np.pad(v,1))**2))
        energy=kinetic+measure@(w*w*f*f+f*f*(scale-sig)**2+.5*scale**2*sig**2)
        charge=measure@(2*w*f*f)
        return np.array([energy,charge])
    original=totals(1)
    out=[]
    for log_scale in [-.08,.08]:
        scale=math.exp(log_scale)
        er,qr=totals(scale)/original
        assert math.isclose(er,scale,rel_tol=2e-12) and abs(qr-1)<2e-12
        out.append({"u":log_scale,"energy_ratio":er,"charge_ratio":qr,
                    "radius_ratio":1/scale,"omega_ratio":scale})
    return {"Q":q,"rescaled_box_ledger":out}


def calibrate(pair):
    totals=np.array([entry["rows"][0]["species_m_M_v"] for entry in pair])
    normalized=totals/totals.sum(axis=1)[:,None]
    null=np.cross(normalized[0],normalized[1])
    null/=max(abs(null))
    if null[0]<0:
        null=-null
    rates=1+.85*null
    assert np.all(rates>0)
    assert np.allclose(totals@rates,totals.sum(axis=1))
    deviations=[]
    for entry in pair:
        for row in entry["rows"]:
            p=np.array(row["species_m_M_v"])
            shift=p@(rates-1)
            deviations.append({"Q":entry["Q"],"k":row["k"],"alternative":p@rates,
                "common":p.sum(),"difference":shift,"difference_over_total_mass":shift/entry["mass"],
                "difference_over_common_form_factor":shift/p.sum()})
    matrix=np.array([row["species_m_M_v"] for entry in pair for row in entry["rows"]])
    # Calibrate low-Q k=0 and high-Q k=0, then one finite-k port for the third direction.
    rows=matrix[[0,3,5]]
    singular=np.linalg.svd(rows/np.linalg.norm(rows,axis=1)[:,None],compute_uv=False)
    return {"weights_order_m_M_v":rates.tolist(),"direction_invisible_to_both_total_masses":null.tolist(),
            "deviations":deviations,"three_normalized_calibration_row_singular_values":singular.tolist()}


def run():
    meshes=[1280,2560]
    seq=[[ports(q,n) for q in Q_VALUES] for n in meshes]
    final=seq[-1]
    tests=[]
    for entry in final:
        q=entry["Q"]
        h=0.001
        vder=(scaled_v_energy(q,math.exp(h),meshes[-1])-scaled_v_energy(q,math.exp(-h),meshes[-1]))/(2*h)
        assert abs(vder-entry["rows"][0]["species_m_M_v"][2])<.003
        tests.append({"Q":q,"v_log_finite_difference_by_reoptimizing_neighbor_charges":vder,
                      "direct_v_port":entry["rows"][0]["species_m_M_v"][2]})
    earlier=calibrate(seq[0])
    later=calibrate(final)
    # Apply the coarse-grid calibrations to the fine-grid charges without refitting.
    alt=np.array(earlier["weights_order_m_M_v"])
    for entry in final:
        base=np.array(entry["rows"][0]["species_m_M_v"])
        assert abs(base@(alt-1))/entry["mass"]<2e-6
    return {"mesh_intervals":meshes,"box_radius":32,"universal_finite_scalings":[scaled_ledger(q) for q in Q_VALUES],
            "profiles_by_mesh":seq,"finite_difference_v_tests":tests,
            "two_mass_calibration":later,"coarse_mesh_calibration":earlier["weights_order_m_M_v"]}


def close(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-8)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    data=run()
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert close(data,json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: species-resolved fixed-charge responses, differential identities and form-factor holdouts")
