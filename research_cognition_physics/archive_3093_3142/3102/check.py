"""Isolated scalar/pseudoscalar poles and a two-port polarization holdout."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METRIC = np.diag([1.,-1.,-1.,-1.])


def dot(a,b):
    return a @ METRIC @ b


def vertex(k,kout,e,eo):
    even = dot(k,kout)*dot(e,eo)-dot(k,eo)*dot(kout,e)
    odd = np.linalg.det(np.array([k,e,kout,eo]))
    return even,odd


def angular_case(energy, mass, angle):
    c,s=np.cos(angle),np.sin(angle)
    # Exact energy-momentum for photon elastic scattering on a resting massive source.
    eout=energy/(1+energy/mass*(1-c))
    k=energy*np.array([1.,0.,0.,1.])
    ko=eout*np.array([1.,s,0.,c])
    initial=np.array([[0.,1.,0.,0.],[0.,0.,1.,0.]])
    final=np.array([[0.,c,0.,-s],[0.,0.,1.,0.]])
    t=dot(k-ko,k-ko)
    assert np.isclose(dot(np.array([mass,0,0,0])+k-ko,np.array([mass,0,0,0])+k-ko),mass**2)
    even=np.empty((2,2))
    odd=np.empty((2,2))
    for i,e in enumerate(initial):
        for j,eo in enumerate(final):
            even[j,i],odd[j,i]=vertex(k,ko,e,eo)
            gauge_test=vertex(k,ko,e-.73*k,eo+1.43*ko)
            assert np.allclose(gauge_test,[even[j,i],odd[j,i]],rtol=1e-9,atol=1e-12)
    d=-t/2
    assert np.allclose(even/d,np.diag([1.,-1.]))
    assert np.allclose(odd/d,[[0.,1.],[1.,0.]])
    helicity=np.array([[1,1],[1j,-1j]])/np.sqrt(2)
    assert np.allclose(np.diag(helicity.conj().T @ even @ helicity),0.)
    return {"theta_rad":angle,"absolute_t":abs(t),"vertex_norm":np.linalg.norm(even,2),
            "vertex_times_scalar_propagator_norm":np.linalg.norm(even/t,2),
            "featureless_reference_simple_pole":1/abs(t)}


def calculate():
    p=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    g=p["geometry"]
    cases=[angular_case(g["incident_E"],g["target_mass"],a) for a in g["angle_rad"]]
    optical=p["okada"]
    n=optical["index_approx"]
    f=optical["first_Faraday_mrad_approx"]/1000
    h=(1+n)*np.tan(f)
    # External transmission and internal reflection from the same Hall sheet.
    rotations=[]
    for y in [h+0j,-h+0j]:
        sheet=1j*y
        rotations.append((2/(1+n+sheet),(n-1-sheet)/(n+1+sheet)))
    direct=abs(np.angle(rotations[0][0]/rotations[1][0]))/2
    back=abs(np.angle(rotations[0][1]/rotations[1][1]))/2
    assert np.isclose(direct,f)
    assert np.isclose(np.tan(back),2*n*h/(n*n-1-h*h))
    return {"round":3102,"polarization_tests":cases,"held_out_Kerr_mrad":1000*back,
            "held_out_second_pulse_total_mrad_same_sign":1000*(direct+back),
            "reported_Kerr_mrad_approx":optical["reported_Kerr_mrad_approx"],
            "inferred_dimensionless_Hall_sheet_abs":h,"linear_Kerr_to_Faraday_ratio":2*n/(n-1)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=ROOT/"results.json"
    def rounded(val):
        if isinstance(val,dict):
            return {k:rounded(v) for k,v in val.items()}
        if isinstance(val,list):
            return [rounded(v) for v in val]
        return float(format(val,".10g")) if isinstance(val,float) else val
    values=rounded(calculate())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==values
        print("3102 photon gauge vertices, recoil and independent echo verified")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

