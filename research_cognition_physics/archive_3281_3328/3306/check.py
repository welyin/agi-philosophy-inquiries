"""Partner-generated binding, piston readout, and battery-assisted number-conserving hopping."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())


def calibrate():
    cal=CFG["local_calibration_n0_n1"]
    gaps=np.array(cal["level_gaps"])
    p=np.array(cal["ground_probability_partner_A"])
    differences=gaps*(2*p-1)  # Delta-g*n, signed by the labeled readout
    flips=gaps*np.sqrt(p*(1-p))
    np.testing.assert_allclose(flips,flips[0],atol=1e-15)
    return differences[0]-differences[1],flips.mean(),differences[0]


def levels(n,g,t,delta):
    h=np.array([[n*g,-t],[-t,delta]])
    en,v=np.linalg.eigh(h)
    if v[0,0]<0:
        v[:,0]*=-1
    return h,en,v


def local(g,t,delta):
    h,E0,v=levels(0,g,t,delta)
    del h,v
    def energy(n,vol=1.):
        return levels(n,g/vol,t,delta)[1][0]-E0[0]
    data=[]
    for n in range(7):
        _,en,vec=levels(n,g,t,delta)
        p=vec[0,0]**2
        work=n*energy(1)-energy(n)
        pressure=n*g*p
        vstep=.00001
        fd=(energy(n,1-vstep)-energy(n,1+vstep))/(2*vstep)
        np.testing.assert_allclose(fd,pressure,atol=1e-9)
        data.append({"n":n,"excess_ground_energy":energy(n),"gap":en[1]-en[0],
                     "partner_A_probability":p,"binding_against_n_separated_units":work,
                     "force_on_unit_area_piston":pressure,
                     "energy_to_add_next":energy(n+1)-energy(n)})
    return data


def battery_transfer(start,g,t,delta):
    ni,nj=start
    N=ni+nj
    J=CFG["bare_two_site_hopping"]
    local=[levels(n,g,t,delta) for n in range(N+1)]
    gs=lambda n:local[n][2][:,0]
    material_energy=lambda n:local[n][1][0]
    gap=material_energy(ni)+material_energy(nj)-material_energy(ni+1)-material_energy(nj-1)
    assert gap>0
    # Each occupation has two partner qubits (4 states), plus a real two-level energy bank.
    dim=(N+1)*4
    H=np.zeros((dim,dim))
    tunnel=np.zeros_like(H)
    for n in range(N+1):
        sl=slice(4*n,4*n+4)
        H[sl,sl]=np.kron(local[n][0],np.eye(2))+np.kron(np.eye(2),local[N-n][0])
        if n<N:
            sr=slice(4*n+4,4*n+8)
            tunnel[sr,sl]=-J*np.sqrt((n+1)*(N-n))*np.eye(4)
            tunnel[sl,sr]=tunnel[sr,sl].T
    Hbank=np.kron(np.eye(dim),np.diag([0.,gap]))
    Hmat=np.kron(H,np.eye(2))
    coupling=np.kron(tunnel,[[0.,1.],[1.,0.]])
    en,v=np.linalg.eigh(Hmat+Hbank+coupling)
    def psi(n,bank):
        x=np.zeros((N+1,4,2))
        x[n,:,bank]=np.kron(gs(n),gs(N-n))
        return x.ravel()
    init=psi(ni,0)
    effective=J*np.sqrt((ni+1)*nj)*np.dot(gs(ni+1),gs(ni))*np.dot(gs(nj-1),gs(nj))
    multiplicity=2 if ni==nj else 1
    read_time=np.pi/(2*np.sqrt(multiplicity)*effective)
    state=v@(np.exp(-1j*en*read_time)*(v.T@init))
    density=abs(state.reshape(N+1,4,2))**2
    def mean(op):
        return float(np.vdot(state,op@state).real)
    selected=[ni+1] if ni!=nj else [ni-1,ni+1]
    joint=sum(abs(psi(n,1)@state)**2 for n in selected)
    delta_mat=mean(Hmat)-float(init@Hmat@init)
    bank=mean(Hbank)
    switch_work=-mean(coupling)
    np.testing.assert_allclose(delta_mat+bank,switch_work,atol=2e-13)
    np.testing.assert_allclose(density.sum(),1,atol=3e-14)
    return {"start":list(start),"predicted_bank_gap":gap,
            "one_direction_ground_matrix_element":effective,"read_time_from_ground_channel":read_time,
            "inclusive_occupation_probabilities_left_0_to_N":density.sum(axis=(1,2)).tolist(),
            "bank_excited_probability":density[:,:,1].sum(),
            "selected_cluster_and_ground_partners_and_excited_bank":joint,
            "material_energy_change":delta_mat,"bank_energy_gain":bank,"external_switch_work":switch_work}


def compute():
    g,t,delta=calibrate()
    l=local(g,t,delta)
    u=CFG["alternative_two_body_contact_at_reference"]
    flat=[]
    for h in CFG["flat_limit_flip_tests"]:
        states=[levels(n,g,h,delta) for n in range(4)]
        overlap=float(np.dot(states[1][2][:,0],states[2][2][:,0])**2)
        flat.append({"t":h,"n1_to_n2_ground_overlap_squared":overlap,
                     "upper_error_to_min_gn_delta":h,
                     "n2_excess_ground_energy":states[2][1][0]-states[0][1][0]})
    return {"recovered_g_t_delta":[g,t,delta],"occupancies":l,
            "limiting_excess_energy":(delta+np.hypot(delta,2*t))/2,
            "double_occupancy_second_difference":l[2]["excess_ground_energy"]-2*l[1]["excess_ground_energy"],
            "other_positive_g_with_same_two_gaps_given_t_and_delta":2*delta-g,
            "n2_n3_binding_with_hidden_bare_contact":[l[n]["binding_against_n_separated_units"]-u*n*(n-1)/2 for n in (2,3)],
            "n2_n3_pressure_with_hidden_bare_contact":[l[n]["force_on_unit_area_piston"]+u*n*(n-1)/2 for n in (2,3)],
            "occupation_one_energy_minus_same_mean_empty_double_mixture":l[1]["excess_ground_energy"]-l[2]["excess_ground_energy"]/2,
            "flat_limit":flat,"two_site_with_bank":[battery_transfer(x,g,t,delta) for x in CFG["source_partitions"]]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=3e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("3306 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
