"""Shared orbital stability at arbitrary positions and occupancy, including coincident nodes."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def fourier(grid,a,cut):
    m=int(np.ceil(cut/a))
    i,j=np.meshgrid(np.arange(-m,m+1),np.arange(-m,m+1),indexing="ij")
    x,y=a*i,a*j
    r2=x*x+y*y
    g=np.exp((1-r2)/2)*(r2<=cut*cut)
    norm2=0.
    for axis in (x,y):
        cell=np.zeros((grid,grid))
        np.add.at(cell,(i.ravel()%grid,j.ravel()%grid),(g*axis).ravel())
        norm2+=abs(np.fft.fft2(cell))**2
    return np.sqrt(norm2)


def compute(cfg):
    a,cut=cfg["a"],cfg["cutoff"]
    estimates={}
    for n in cfg["mesh_sizes"]:
        sigma=fourier(n,a,cut)
        estimates[str(n)]=sigma.mean()
    # Discrete tail bound for cutting the Gaussian. Use enclosing square point counts.
    radius=cut
    single=((2*(radius+a)/a+1)**2)*np.sqrt(np.e)*radius*np.exp(-radius**2/2)
    ratio=((2*(radius+2*a)/a+1)/(2*(radius+a)/a+1))**2
    ratio*=(1+a/radius)*np.exp(-a*radius-a*a/2)
    tail=single/(1-ratio)
    upper=np.sqrt(np.pi*np.e/2)+tail
    assert upper<2.068 and ratio<.25
    delta=cfg["detuning"]
    rows={}
    for m in cfg["replicas"]:
        # Avoid cancellation on the very dark high-k bins.
        v=m*sigma
        filled=-2*v*v/(delta+np.sqrt(delta**2+4*v*v))
        pair=(delta-np.sqrt(delta**2+4*m*m))/2
        rows[str(m)]={"full_grid_fermion_energy_per_A":float(filled.mean()/m),
                      "two_piles_fermion_energy_per_A":pair/m,
                      "two_piles_boson_energy_per_A":pair,
                      "two_piles_boson_free_node_trial_per_A":pair+8*np.exp(15/32)}
    # A finite all-pair geometry with unequal species counts, one duplicate of each role.
    aa=np.array([[0,0],[0,0],[1,4],[3,-2],[11,6],[4,3]])*a
    bb=np.array([[2,1],[4,1],[4,1],[13,-3]])*a
    z=aa[:,None,:]-bb[None,:,:]
    v=np.exp((1-np.sum(z*z,axis=2))/2)[:,:,None]*z
    singular=np.linalg.svd(v.reshape(len(aa),-1),compute_uv=False)
    test=float(singular.sum()/np.sqrt(len(aa)*len(bb)))
    assert test<upper
    return {"periodic_BZ_norm_means":estimates,"continuum_uncut_majorant":np.sqrt(np.pi*np.e/2),
            "discrete_cutoff_tail_upper":tail,"uniform_grid_upper":upper,"comparison_rows":rows,
            "unequal_configuration_normalized_trace_norm":test}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    def verify(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a:
                verify(a[key],b[key])
        else:
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
    if p.parse_args().check:
        verify(result,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
