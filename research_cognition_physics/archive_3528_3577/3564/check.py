"""Retarded mass carried by an occupied gapped orbital and the corresponding lattice modes."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def compute(c):
    detuning=c["energy_detuning"]
    hop=c["bond_peak_hop"]
    energy,vec=np.linalg.eigh([[0.,hop,0.],[hop,detuning,0.],[0.,0.,detuning]])
    occ=vec[:,0]
    a=c["equilibrium_length"]
    deriv=np.array([[0.,0.,hop],[0.,0.,0.],[hop,0.,0.]])/a
    gaps=energy[1:]-energy[0]
    strength=abs(vec[:,1:].T@deriv@occ)**2
    mass=2*c["hbar"]**2*np.sum(strength/gaps**3)
    kd=4*hop**2/np.sqrt(detuning**2+4*hop**2)/a**2
    dark_gap=detuning-energy[0]
    w2=(dark_gap/c["hbar"])**2
    assert abs(mass-2*occ[1]**2*c["hbar"]**2/(dark_gap*a**2))<1e-12
    rows={}
    axes=np.array([[1.,0.],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    for k in c["dimensionless_wave_numbers"]:
        # Along a reflection axis the eigenvectors are fixed independently of frequency.
        weights=4*np.sin(k*axes[:,0]/2)**2
        row={}
        for label,j in (("longitudinal",0),("transverse",1)):
            aa=weights@(axes[:,j]**2)
            bb=weights.sum()-aa
            stiffness=kd*aa
            induced=mass*bb
            massless=stiffness*w2/(stiffness+induced*w2)
            m=c["calibrated_node_mass"]
            mid=m*w2+stiffness+induced*w2
            low=2*stiffness*w2/(mid+np.sqrt(mid**2-4*m*stiffness*w2))
            high=mid/m-low
            # Independent generalized response as a symmetric two-coordinate pencil.
            # Solve for the angular internal coordinate before eliminating it.
            stiff=np.array([[stiffness+induced*w2,-np.sqrt(induced)*w2],
                            [-np.sqrt(induced)*w2,w2]])
            norm=np.diag([1/np.sqrt(m),1.])
            np.testing.assert_allclose(np.linalg.eigvalsh(norm@stiff@norm),[low,high],rtol=1e-9)
            row[label]={"spatial_stiffness":stiffness,"induced_inertia_at_zero_frequency":induced,
                        "with_node_mass_low_frequency":np.sqrt(low),
                        "zero_node_mass_relative_frequency":np.sqrt(massless)}
        rows[str(k)]=row
    return {"static_radial_stiffness":kd,"internal_dark_gap":dark_gap,
            "internal_angular_inertia":mass*a*a,"internal_radial_inertia":0.,
            "homogeneous_translation_added_mass":0.,"wave_readings":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    values=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    def verify(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a:
                verify(a[key],b[key])
        else:
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
    if parser.parse_args().check:
        verify(values,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
