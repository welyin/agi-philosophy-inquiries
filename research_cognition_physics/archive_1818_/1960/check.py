"""Compose a native phased birth, its true loading, and the existing routed heat gate."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
P0, P1 = np.diag([1,0]), np.diag([0,1])


def read(path):
    return json.loads((HERE/path).read_bytes())


def api(path):
    return runpy.run_path(str(HERE/path))


def same(left,right):
    np.testing.assert_allclose(left,right,atol=3e-12,rtol=0)


def entropy(values):
    return -sum(v*math.log(v) for v in values if v>1e-14)


def binary(p):
    return entropy([p,1-p])


def relative_entropy(p,a):
    return p*math.log(p/a)+(1-p)*math.log((1-p)/(1-a))


def compose(spec):
    seed=read(spec["tree_inputs"])["seed"]
    birth=api(spec["encoding"])["birth_in_sign_basis"](seed)
    shape=api(spec["material_tree"])
    signs=np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    done=api(spec["actual_loader"])["physical_birth_return"](read(spec["loader_inputs"]))
    assert done["verified_columns_including_nonblank_relation"]==8
    # All eight complex loading columns have just been verified on the original physical code.
    load=np.zeros((8,8))
    for s,g,l in np.ndindex(2,2,2):
        load[4*l+2*g+s,4*s+2*g+l]=1
    u=api(spec["heat_circuit"])["full_route"](api(spec["bare_exchange"]))
    link=np.kron(load,np.eye(4))
    on_control=np.kron(u,np.eye(4)).reshape((2,)*10)
    order=[0,3,4,1,2,5,8,9,6,7] # S,A,B,g,l -> S,g,l,A,B (both input and output)
    joint=link @ on_control.transpose(order).reshape(32,32) @ link
    same(joint,np.kron(np.eye(4),u))
    enc=np.zeros((16,4))
    for g,l in np.ndindex(2,2):
        word=(g,g^l,1-g,1-(g^l))  # left anchor & child, right anchor & child
        enc[np.ravel_multi_index(word,(2,2,2,2)),2*g+l]=1
    for theta in (0,math.pi/6):
        pulse=signs.conj().T@np.diag([1,np.exp(2j*theta)])@signs
        state=np.array([-1j*math.sin(theta),math.cos(theta)])
        for g in (0,1):
            actual=shape["native_tree"](1,birth,pulse,I[:,g]).ravel()
            same(actual, np.exp(1j*theta)*enc@np.kron(I[:,g],state))
    nb=np.kron(I,P1)
    ledger=np.kron(I,nb)-np.kron(P0,np.eye(4))
    same(u.conj().T@ledger@u,ledger)
    return u


def two_copy_witness(pair):
    instrument=np.zeros((16,16))
    for a,b,c,d in np.ndindex(2,2,2,2):
        if a!=c:
            instrument[8*c+4*d+2*a+b,8*a+4*b+2*c+d]=1
    return np.trace(instrument@np.kron(pair,pair)).real


def scenario(u,a,pa,pb,c,z,marked=False,cross=0.0):
    q,r=pa-c,pb-c
    v=0 if marked else -1j*math.sqrt(a*(1-a))
    reg=np.array([[a,v],[np.conj(v),1-a]],complex)
    bath=np.diag([1-pa-pb+c,r,q,c]).astype(complex)
    bath[1,2],bath[2,1]=z,np.conj(z)
    bath[0,1]=bath[1,0]=cross
    bath[2,3]=bath[3,2]=-cross
    assert min(np.linalg.eigvalsh(bath))>-1e-13
    b4=bath.reshape(2,2,2,2)
    same(np.trace(b4,axis1=0,axis2=2),np.diag([1-pb,pb]))
    same(np.trace(b4,axis1=1,axis2=3),np.diag([1-pa,pa]))
    output=(u@np.kron(reg,bath)@u.conj().T).reshape(2,4,2,4)
    rel=np.trace(output,axis1=1,axis2=3)
    heat=np.trace(output,axis1=0,axis2=2).reshape(2,2,2,2)
    bob=np.trace(heat,axis1=0,axis2=2)
    alice=np.trace(heat,axis1=1,axis2=3)
    j=(1-a)*q-a*r
    vout=(1-q-r)*v+1j*(2*a-1)*np.conj(z)
    same(rel,[[a+j,vout],[np.conj(vout),1-a-j]])
    same([bob[1,1],alice[1,1]],[pb+j,pa-j])
    # y=1-l; embed the actual correlation in the two new local relation coordinates.
    copy=np.eye(4)[:,[3,0]]
    pair=copy@rel@copy.T
    wing=np.trace(pair.reshape(2,2,2,2),axis1=1,axis2=3)
    same(wing,np.diag([1-a-j,a+j]))
    transpose=pair.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    negativity=-min(0.0,min(np.linalg.eigvalsh(transpose)))
    witness=two_copy_witness(pair)
    same([negativity,witness],[abs(vout),2*abs(vout)**2])
    ds=binary(a+j)-binary(a)
    clausius=math.log((1-pb)/pb)*j
    db=entropy(np.linalg.eigvalsh(bob))-binary(pb)
    if 0<a<1:
        same(ds,math.log((1-a)/a)*j-relative_entropy(a+j,a))
    if a==pb and cross==0:
        same(db,ds)
    return {"transfer_B_common_gap_units":j,"left_relative_occupation":a+j,
        "single_wing_entropy_change_nats":ds,"beta_B_times_local_heat":clausius,
        "difference_betaQ_minus_single_wing_entropy":clausius-ds,
        "B_entropy_change_nats":db,"B_coherence_magnitude":abs(bob[0,1]),
        "negativity_of_new_across_face_pair":negativity,"two_copy_opposite_exchange":witness}


def calculate(spec):
    u=compose(spec)
    a=math.sin(math.pi/6)**2
    same(a,0.25)
    a=0.25
    heat=read(spec["heat_sources"])
    pa,pb=heat["probability_excited_A"],heat["probability_excited_B"]
    assert a==pb
    c=pa*pb
    z=spec["real_exchange_coherence_example"]
    clock=read(spec["transport_clock"])["clock_K"]
    geo=read(spec["measured_geometry"])
    assert spec["fixed_face_area"] == geo["old_shape_face_areas"][1]
    basic={"no_D_product":scenario(u,0,pa,pb,c,0),"D_product":scenario(u,a,pa,pb,c,0),
        "D_then_which_relation_page":scenario(u,a,pa,pb,c,0,marked=True),
        "D_real_positive":scenario(u,a,pa,pb,c,z),"D_real_negative":scenario(u,a,pa,pb,c,-z),
        "D_with_cross_sector_terms":scenario(u,a,pa,pb,c,0,cross=spec["cross_energy_coherence_example"])}
    min_neg=(1-pa-pb)*math.sqrt(a*(1-a))-abs(1-2*a)*math.sqrt(pa*pb)
    minimum=scenario(u,a,pa,pb,0,-math.sqrt(pa*pb))
    same(min_neg,minimum["negativity_of_new_across_face_pair"])
    assert min_neg>0
    beta_low=math.log(3)
    fixed_j=0.1
    q_with_pulse=(fixed_j-a*(pa-pb))/(1-2*a)
    unmatched=[scenario(u,0,pa,pb,pa-fixed_j,0),
               scenario(u,a,pa,pb,pa-q_with_pulse,0)]
    same([item["transfer_B_common_gap_units"] for item in unmatched],[fixed_j,fixed_j])
    small=[]
    for new_pa in spec["probe_A_excitation_values"]:
        row=scenario(u,a,new_pa,pb,new_pa*pb,0)
        same(row["transfer_B_common_gap_units"],(10*new_pa-1)/16)
        small.append({"p_A":new_pa,**row})
    mismatch=spec["temperature_mismatch_B_excitation"]
    # At J=0, derivative of h is log(3), independently of the changed thermal odds.
    return {"fixed_surface_area":spec["fixed_face_area"],"p_initial_rel_zero":a,"clock_K":clock,
        "B_local_gap_over_A":1/clock,"beta_B_times_B_local_gap":beta_low,
        "cases":basic,"same_heat_with_different_source_pulse":unmatched,
        "lower_negativity_all_admissible_heat_states":min_neg,
        "lower_two_copy_witness_for_independent_equal_heat_samples":2*min_neg**2,
        "variable_A_at_fixed_B":small,"mismatched_reference_B_slope":math.log((1-mismatch)/mismatch),
        "face_entropy_slope_at_zero_transfer":math.log((1-a)/a)}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),11) or 0.0
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=clean(calculate(read("inputs.json")))
    wire=(json.dumps(result,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_bytes())==result,"Stored results differ"
    else:
        target.write_bytes(wire)
    print("1960 verified",hashlib.sha256(wire).hexdigest()[:12])
