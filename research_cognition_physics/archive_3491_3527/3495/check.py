"""Spin splitting, soft inertia, relay poles and forces of a strained four-port lattice."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD=json.loads((HERE/P["original_ports"]).read_text(encoding="utf-8"))
BRIDGE=json.loads((HERE/P["strain_hardware"]).read_text(encoding="utf-8"))["devices"][P["handle"]]
J0=OLD["J"]
assert J0==P["J0"]
SIGMA=np.array(P["sigma"])
GAMMA=BRIDGE["gamma_1"]


def bare(u,power):
    ell=np.exp(SIGMA*u)
    j=J0*np.exp(-GAMMA*(ell-1))
    dlog=-GAMMA*SIGMA*ell
    w=J0*(j/J0)**power
    return ell,j,dlog,w


def coefficients(u,m,power,gap):
    ell,j,dlog,w=bare(u,power)
    z=1 if gap is None else gap/(gap+m)
    a=j*j/m+z*w
    ap=(2*j*j/m+power*z*w)*dlog
    moments=[]
    for n in range(3):
        i,b=(n+1)%3,(n+2)%3
        beta=np.sqrt(w[i]*w[b])*z
        beta_dirac=j[i]*j[b]/m
        c=beta_dirac+beta
        cp=(beta_dirac+.5*power*beta)*(dlog[i]+dlog[b])
        inertia=np.sqrt(a[i]*a[b])
        inertia_prime=.5*inertia*(ap[i]/a[i]+ap[b]/a[b])
        area=ell[i]*ell[b]
        area_slope=SIGMA[i]+SIGMA[b]
        gram_defect=(z/m)*(j[i]*np.sqrt(w[b])-j[b]*np.sqrt(w[i]))**2
        assert abs(a[i]*a[b]-c*c-gram_defect)<1.e-12
        moments.append({"normal":"xyz"[n],"C_index":float(c),"C_lab":float(c*area),
                        "inertially_inferred_C_index":float(inertia),
                        "g_over_two":float(c/inertia),
                        "spin_force_difference_per_registered_flux":float(-cp),
                        "spin_force_difference_per_fixed_lab_field":float(-area*(cp+area_slope*c)),
                        "inertia_force_prediction_per_registered_flux":float(-inertia_prime),
                        "flux_source_work_per_u_per_lab_field":float(area*area_slope*c)})
    return {"u":u,"mass":m,"Wilson_power":power,"relay_detuning":gap,"soft_positive_relay_factor":z,
            "J_xyz":j.tolist(),"bare_w_xyz":w.tolist(),"inverse_index_kinetic_mass_xyz":a.tolist(),
            "inverse_lab_kinetic_mass_xyz":(ell*ell*a).tolist(),"magnetic":moments}


def energy(u,m,power,gap,axis,k):
    _,j,_,w=bare(u,power)
    amp=j[axis]*math.sin(k)
    wilson=2*w[axis]*math.sin(k/2)**2
    if gap is None:
        return math.hypot(m+wilson,amp),0.
    contact=math.sqrt(gap*wilson)
    # At zero flux, each active spinor helicity couples to just one bright combination per tau.
    h=np.array([[m,amp,contact,0],[amp,-m,0,contact],
                [contact,0,-gap,0],[0,contact,0,gap]])
    energies,v=np.linalg.eigh(h)
    e=energies[2]
    determinant=((e-m-gap*wilson/(e+gap))*(e+m-gap*wilson/(e-gap))-amp*amp)
    assert abs(determinant)<2.e-13
    return float(e),float(np.sum(abs(v[2:,2])**2))


def run():
    rows=[]
    for m in OLD["masses"]:
        for power in (1,2):
            for gap in [None]+P["relay_detunings"]:
                for u in P["log_strains"]:
                    row=coefficients(u,m,power,gap)
                    step=P["force_difference_step"]
                    plus=coefficients(u+step,m,power,gap)
                    minus=coefficients(u-step,m,power,gap)
                    for i,(actual,pos,neg) in enumerate(zip(row["magnetic"],plus["magnetic"],minus["magnetic"])):
                        for coefficient,force in (("C_index","spin_force_difference_per_registered_flux"),
                                                  ("C_lab","spin_force_difference_per_fixed_lab_field")):
                            fd=-(pos[coefficient]-neg[coefficient])/(2*step)
                            assert abs(fd-actual[force])<3.e-7
                        if power==2:
                            assert abs(actual["g_over_two"]-1)<1.e-14
                        if u==0:
                            den=J0+m*row["soft_positive_relay_factor"]
                            z=row["soft_positive_relay_factor"]
                            j,b=(i+1)%3,(i+2)%3
                            coeff=(m*z*J0*GAMMA**2*(SIGMA[j]-SIGMA[b])**2/(8*den**2)) if power==1 else 0.
                            actual["coefficient_of_u_squared_in_one_minus_g_over_two"]=float(coeff)
                            test=coefficients(.0001,m,power,gap)["magnetic"][i]["g_over_two"]
                            assert abs((1-test)/1.e-8-coeff)<3.e-5
                    if u==.12 and power==2 and gap==12:
                        line=[]
                        for k in P["registered_momenta_for_finite_relay_test"]:
                            results=[energy(u,m,power,gap,axis,k) for axis in (0,1,2)]
                            sec=np.array([2*(e-m)/k**2 for e,_ in results])
                            line.append({"k":k,"lowest_positive_energy":[e for e,_ in results],
                                         "auxiliary_weight":[w for _,w in results],
                                         "secant_inverse_inertias":sec.tolist(),
                                         "C_z_over_secant_inertial_inference":
                                             float(row["magnetic"][2]["C_index"]/np.sqrt(sec[0]*sec[1]))})
                        row["finite_registered_momentum"]=line
                    rows.append(row)
    return {"J0":J0,"gamma":GAMMA,"registered_masses":OLD["masses"],"samples":rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if a is None or isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=3.e-9,abs_tol=2.e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    res=run()
    file=HERE/"results.json"
    if cli.parse_args().check:
        assert close(res,json.loads(file.read_text(encoding="utf-8")))
        print("3495 inertia, spin, relay, and strain checks passed")
    else:
        file.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
