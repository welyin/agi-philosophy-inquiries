"""Spatial support of the impedance test and true fixed-flux minimum energies."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def build_constraints(L):
    V=L**3
    D=np.zeros((V,3*V))
    for m in range(V):
        for i in range(3):
            n=list(np.unravel_index(m,(L,L,L)))
            n[i]=(n[i]+1)%L
            q=np.ravel_multi_index(n,(L,L,L))
            D[m,3*m+i]=1
            D[q,3*m+i]=-1
    return np.vstack([D[1:,:],np.tile(np.eye(3),(1,V))])


def winding_stiffness(constraints,z,x,source,eta):
    """Schur complement for the three physical summed electric fluxes."""
    V=source.size
    K=np.array([[0.,1,0],[1,0,0],[0,0,0]])
    U=np.eye(3)+(x/z)*(1+eta*source**2)[:,None,None]*K
    A=z*(np.eye(3)+U@U)/2
    C=constraints.reshape(-1,V,3)
    weighted=np.einsum("avi,vij->avj",C,np.linalg.inv(A),optimize=True)
    H=weighted.reshape(C.shape[0],-1)@constraints.T
    rhs=np.zeros((H.shape[0],3))
    rhs[-3:,:]=np.eye(3)
    return np.linalg.solve(H,rhs)[-3:,:]


def calculate():
    cfg=read(HERE/"inputs.json")
    device=read(HERE/"../3692/inputs.json")
    L=device["cells_per_axis"]
    V=L**3
    assert cfg["L"]==L and cfg["neutral_shear_slope"]==1
    z,eta=cfg["z0"],max(cfg["charge_capacitance_eta"])
    gamma=2*eta/V
    source=np.zeros(V)
    source[[np.ravel_multi_index((s,0,0),(L,L,L)) for s in cfg["source_sites_x"]]]=cfg["source_charges_qstar"]
    box_x,box_y=np.ptp(cfg["windings_x"]),np.ptp(cfg["windings_y"])
    unit=device["Planck_Js"]*device["f0_Hz"]*1e18/device["length_unit_m"]
    factor=-unit*box_x*box_y/V
    # Rows: old neutral pi-mode, new charged pi-mode, neutral winding,
    # new neutral k_z=pi/3 mode, charged winding.
    records={}
    for name,polar,uniform,finite in (("local_charge",eta,0.,0.),
                                       ("harmonic_flux",0.,gamma,0.),
                                       ("adjacent_layers",0.,0.,gamma)):
        rows=[]
        for charged,ind in ((False,3),(True,3),(False,0),(False,1),(True,0)):
            s=1+2*polar/V*int(charged)+uniform*int(ind==0)
            s+=finite*(1+np.cos(2*np.pi*ind/L))/2
            rows.append(float(s))
        records[name]={"normalized_probe_slopes":rows,"four_charged_force_aN":factor*rows[-1],
                       "four_neutral_force_aN":factor*rows[2],
                       "four_neutral_force_doubled_windings_aN":4*factor*rows[2]}
    constraints=build_constraints(L)
    widths=[cfg["displacement_over_ell"],0.005,0.0005,0.00001]
    finite_charged=[]
    for step in widths:
        upper=winding_stiffness(constraints,z,step,source,eta)
        lower=winding_stiffness(constraints,z,-step,source,eta)
        secant=(upper[0,1]-lower[0,1])/(2*step)
        finite_charged.append(float(factor*V*secant))
    assert abs(finite_charged[-1]/records["local_charge"]["four_charged_force_aN"]-1)<1e-6
    P=np.ones((L,L))/L
    T=np.roll(np.eye(L),1,axis=0)
    near=(2*np.eye(L)+T+T.T)/4
    for k in range(L):
        phase=np.exp(2j*np.pi*k*np.arange(L)/L)/np.sqrt(L)
        np.testing.assert_allclose(np.vdot(phase,P@phase),int(k==0),atol=1e-14)
        np.testing.assert_allclose(np.vdot(phase,near@phase),(1+np.cos(2*np.pi*k/L))/2,atol=1e-14)
    return {"normalized_probe_order":["neutral_pi","charged_pi","neutral_k0_winding",
            "neutral_pi_over_3","charged_k0_winding"],"models":records,
            "charged_thermodynamic_work_to_force_secant_x_halfwidth":widths,
            "charged_local_eta72_four_force_secant_aN":finite_charged,
            "neutral_harmonic_preparation_energy_above_zero_J":{
                "t_x_pm6_t_y_pm12":device["Planck_Js"]*device["f0_Hz"]*z*(6**2+12**2)/(2*V),
                "t_x_pm12_t_y_pm24":device["Planck_Js"]*device["f0_Hz"]*z*(12**2+24**2)/(2*V)}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            compare(left,right)
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"independent_results.json"))
        print("3707 spatial kernels, closed winding tests and finite-work contrasts checked")
    else:
        print(json.dumps(result,indent=2))
