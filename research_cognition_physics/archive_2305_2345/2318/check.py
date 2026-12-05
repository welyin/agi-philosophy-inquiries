"""The eight-leaf packet on a fresh link: return, thermal multiplicities, and controls."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(rel):
    return json.loads((HERE / rel).read_bytes())


def load(name, rel):
    spec = spec_from_file_location(name, HERE / rel)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(x,y):
    np.testing.assert_allclose(x,y,atol=3e-12,rtol=2e-12)


def real(x):
    return float(f"{x:.11g}")


def moments(values, weights):
    return np.array([sum(weights*values**i) for i in (1,2,3)])


def test_temperature(cfg, rank_one, diagonal, r):
    settings = read(cfg["dwell"])
    x=(r-settings["baseline"])*settings["count_slope_in_clock_units"]
    energies=np.linalg.eigvalsh(settings["rank_one_frequency_in_clock_units"]*rank_one+x*diagonal)
    beta=read(cfg["calibrations"])["dimensionless_beta"]
    raw=moments(np.exp(-beta*energies), np.ones(3)/3)
    m,m2,m3=raw
    var=m2-m*m
    central=m3-3*m*m2+2*m**3
    skew=central**2/var**3
    assert 0 <= skew <= .5+1e-12
    invariant_weights=np.array([1,8])/9
    matched_boltzmann=np.array([m+math.sqrt(8*var),m-math.sqrt(var/8)])
    assert matched_boltzmann.min()>0
    match=moments(matched_boltzmann,invariant_weights)
    close(match[:2],raw[:2])
    alt_skew=(match[2]-3*m*m2+2*m**3)**2/var**3
    close(alt_skew,49/8)
    # An optional fourth-temperature test still works with arbitrary fixed
    # positive sector weights. The moment matrix is a weighted Gram matrix.
    energies_boltz=np.exp(-beta*energies)
    vandermonde=np.array([energies_boltz**j for j in range(3)])
    gram=vandermonde@vandermonde.T/3
    close(np.linalg.det(gram),np.linalg.det(vandermonde)**2/27)
    assert np.linalg.det(gram)>0
    rival_rows=np.array([matched_boltzmann**j for j in range(3)])
    assert np.linalg.matrix_rank(rival_rows) == 2
    err,e2,e3=cfg["relative_error_each_moment"]*raw
    dv=e2+2*m*err+err**2
    dc=e3+3*(m*e2+m2*err+err*e2)+2*(3*m*m*err+3*m*err**2+err**3)
    assert var>dv
    upper=(abs(central)+dc)**2/(var-dv)**3
    assert upper<49/8
    return {
        "r":r, "normalized_on_off_moments":list(map(real,raw)),
        "third_moment_of_matched_invariant_model":real(match[2]),
        "squared_skew_on_code":real(skew), "squared_skew_rival":real(alt_skew),
        "upper_skew_bound_with_declared_moment_errors":real(upper),
        "invariant_singlet_and_octet_energies":list(map(real,-np.log(matched_boltzmann)/beta)),
    }


def calculate():
    cfg=read("inputs.json")
    old=load("basis_2283",cfg["material_code"])
    operators=load("material_2315",cfg["transition_code"])
    stock=read(cfg["transaction"])["same_initial_tag_j_W_R_H"]
    assert stock==[3,1,2,14,0]
    s=np.array([0,1,-1,0])/math.sqrt(2)
    basis=old.physical_basis()
    d=np.kron(basis[:,1:4],s[:,None])
    vac=np.kron(basis[:,0],s)
    tag=(np.eye(256)-operators.swap(8,6,7))/2
    q=np.eye(256)-tag
    bare_exchange=q@operators.swap(8,0,6)@tag
    parent=2/math.sqrt(3)*bare_exchange@d
    close(d.conj().T@vac,0)
    close(bare_exchange.conj().T@parent,math.sqrt(3)/2*d)
    def transmit(code):
        # axes: left edge end, right conjugate edge end, eight named spins, logical input
        return np.einsum("ai,sb->absi",np.eye(3),code)/math.sqrt(3)
    wd=transmit(d)
    wp=transmit(parent)
    close(np.einsum("st,abti->absi",2/math.sqrt(3)*bare_exchange,wd),wp)
    close(np.einsum("absi,absj->ij",wd.conj(),wd),np.eye(3))
    # Backed by the rotor, radiation and work inventories during a bare reciprocal cycle.
    old_energies=read("../../archive_2198_2240/2225/inputs.json")["matter_levels"]
    assert old_energies["B_daughter"]+1+2+14==old_energies["B_parent"]+1+2+6==24
    settings=read(cfg["dwell"])
    v=np.ones(3)/math.sqrt(3)
    p=np.outer(v,v)
    b=np.diag(settings["singlet_shifts"])
    time=settings["rank_one_phase_time"]
    u=old.unitary(p,time)
    # Physical high action is the identity outside the three selected daughter columns.
    high_act=np.eye(256)+d@(u-np.eye(3))@d.conj().T
    high_acted=np.einsum("st,abti->absi",high_act,wd)
    left_acted=np.einsum("az,zbsi->absi",u,wd)
    def pull(back):
        return np.einsum("absi,absj->ij",wd.conj(),back)
    close(pull(high_acted),np.trace(u)*np.eye(3)/3)
    close(pull(left_acted),u)
    measured_reference=read(cfg["calibrations"])
    trials=[test_temperature(cfg,p,b,r) for r in measured_reference["daughter_counts"]]
    for row,z in zip(trials,measured_reference["partition_at_beta_2beta_3beta"]):
        np.testing.assert_allclose(3*np.array(row["normalized_on_off_moments"]),z,rtol=2e-9)
    return {
        "round":2318, "material_bare_energy_alternation": [24,24,24],
        "link_activation_or_transport_energy":None, "independent_link_and_spin_load_probability":None,
        "fresh_high_joint_singlet_and_adjoint_multiplicities":[1,8],
        "same_eigenvalues_high_or_left_action": {
            "receipts_W_R_H_initial_and_final":stock[-3:],
            "high_action_probability_of_edge_return":real(abs(np.trace(u)/3)**2),
            "left_action_probability_of_edge_return":1,
            "unknown_input_on_high_after_new_edge_entanglement_fidelity":real(1/9),
        },
        "three_temperature_source_tests":trials, "experimental":False,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if cli.parse_args().check:
        if target.read_bytes()!=data:
            raise SystemExit("2318 result mismatch")
    else:
        with target.open("xb") as fp:
            fp.write(data)
    print("2318",sha256(data).hexdigest()[:12])
