"""Implement both physical contracts on every input column of two qutrit pairs."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
EYE=np.eye(9,dtype=complex)


def word_index(word):
    return 3*int(word[0])+int(word[1])


def hop(dim, active, t):
    out=np.eye(dim,dtype=complex)
    i,j=active
    out[i,i]=out[j,j]=np.cos(t)
    out[i,j]=out[j,i]=-1j*np.sin(t)
    return out


def native(cfg):
    cols=[list(map(word_index, pair)) for pair in cfg["column_active_words"]]
    n=np.repeat(np.array(cfg["levels"]),3)
    energy_per_column=n+np.tile(np.array(cfg["levels"]),3)
    energies=np.add.outer(energy_per_column,energy_per_column).ravel()
    moments=np.tile(energy_per_column,9)
    masks=[np.diagflat([int(k==arg[0])-int(k==arg[1]) for k in range(9)])
           for arg in cols]
    rot_x,rot_y=[],[]
    for c in cols:
        phase=np.diag(np.exp(1j*np.pi*(n-n[c[0]])/(2*(n[c[1]]-n[c[0]]))))
        h=phase@hop(9,c,np.pi/4)@phase
        rot_x.append(h)
        rot_y.append(phase@h)
    diag=np.multiply.outer(n,n).ravel()
    s=[hop(9,c,np.pi/2) for c in cols]
    toggle=[(np.kron(s[0] if i else EYE,s[1] if j else EYE),(-1)**(i+j))
            for i,j in product(range(2),repeat=2)]
    i,j=cols[0]
    k,l=cols[1]
    chi_mixed=(n[i]-n[j])*(n[k]-n[l])
    goal_pair=[9*i+k,9*j+l]
    return cols, energies, moments, masks, rot_x,rot_y,diag,toggle,chi_mixed,goal_pair


def echo(angle, diag, toggles, contrast):
    out=np.eye(81,dtype=complex)
    bare_time=0.
    for rotation,sign in toggles:
        # This nonnegative duration is valid for integer bare eigenvalues.
        tau=(sign*angle/contrast)%(2*np.pi)
        bare_time+=tau
        kick=rotation.conj().T@(np.exp(-1j*tau*diag)[:,None]*rotation)
        out=kick@out
    return out,bare_time


def calculate(cfg):
    previous=json.loads((HERE/cfg["source"]).read_text(encoding="utf-8-sig"))
    assert previous["logical_00_phase_after_source_return"]==-1
    cols,energies,moments,z,hx,hy,diag,toggles,mixed,pair=native(cfg)
    rx,ry=np.kron(*hx),np.kron(*hy)
    symbol=np.kron(z[0],z[1]).diagonal()
    tests=[]
    for angle in cfg["radian_angles_for_full_replay"]:
        e1,t1=echo(angle/2,diag,toggles,mixed)
        e2,t2=echo(-angle/2,diag,toggles,mixed)
        np.testing.assert_allclose(e1, np.diag(np.exp(-1j*angle/2*symbol)),atol=1e-12)
        full=(rx@e1@rx.conj().T)@(ry@e2@ry.conj().T)
        target=hop(81,pair,angle)
        error=np.linalg.norm(full-target,ord=2)
        assert error<2e-12
        for charge in (energies,moments):
            np.testing.assert_allclose((charge[:,None]-charge)*full,0,atol=1e-12)
        tests.append({"angle_rad":round(angle,8),"operator_error":round(error,11),
                      "total_density_contact_time_in_hbar_over_chi":round(t1+t2,8)})
    prefix=[9*word_index((a[0],b[0]))+word_index((a[1],b[1]))
            for a in cfg["logical_positive"] for b in cfg["logical_negative"]]
    local_gate=np.kron(EYE,hop(9,cols[1],np.pi))
    embed=np.eye(81)[:,prefix]
    np.testing.assert_allclose(local_gate@embed,embed@np.diag([-1,1,1,1]),atol=1e-12)
    birth=np.kron(hop(9,cols[0],np.pi/2),hop(9,cols[1],np.pi/2))
    assert np.isclose(birth[pair[1],pair[0]],-1)
    # A single off-code input demonstrates unequal raw channels, not just global phase.
    phase_of_flip = np.diag(local_gate)
    wrong_raw=np.count_nonzero(abs(phase_of_flip - np.diag(hop(81,pair,np.pi)))>1)
    assert wrong_raw==16
    intermediate=np.kron(hop(9,cols[0],np.pi/4),hop(9,cols[1],np.pi/4))[:,pair[0]]
    one_only=abs(intermediate[pair[0]//9*9+pair[1]%9])**2
    one_only+=abs(intermediate[pair[1]//9*9+pair[0]%9])**2
    assert np.isclose(one_only,.5)
    return {"round":2517,"full_input_dimension":81,"logical_prefix_indices":prefix,
            "exact_bare_four_cell_phase_mismatch_count_for_local_pi":int(wrong_raw),
            "calibrated_diagonal_energy_contrast_over_chi":int(mixed),
            "local_equal_halfpulse_one_column_loaded_probability":round(one_only,8),
            "separable_fidelity_bound_for_correlated_equal_superposition":0.5,
            "arbitrary_partner_complete_operator_checks":tests}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    data=(json.dumps(calculate(cfg),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes())!=json.loads(data):
            raise SystemExit("2517 results mismatch")
    else:
        path.write_bytes(data)
    print("2517 main",hashlib.sha256(data).hexdigest()[:12])
