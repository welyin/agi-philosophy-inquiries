"""Test the clock identifiability condition and propagate the working store and radiation together."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def null_basis(matrix):
    _, singular, vh = np.linalg.svd(matrix, full_matrices=True)
    return vh[np.count_nonzero(singular > 1e-10):].T


def matrix_rank(matrix):
    if min(matrix.shape) == 0:
        return 0
    return int(np.linalg.matrix_rank(matrix, tol=1e-10))


def clock_identified(reaction, work_observations, local_energy):
    blind_release = reaction @ null_basis(work_observations)
    return matrix_rank(np.column_stack((blind_release,local_energy))) > matrix_rank(blind_release)


def forward_gates(config, initial):
    """Extend each admissible forward step to a unitary permutation of a closed finite system."""
    ein,eout = config["input_energy"],config["daughter_energy"]
    matter_energy = np.array([ein[0],eout[0],ein[1],eout[1]])
    size_w = initial+1
    size_r = max(ein)+1
    indices = np.arange(4*size_w*size_r).reshape(4,size_w,size_r)
    total = (matter_energy[:,None,None]+np.arange(size_w)[None,:,None]+np.arange(size_r)).ravel()
    def step(source, target, change_work, change_radiation):
        perm = np.arange(len(total))
        for w,r in itertools.product(range(size_w),range(size_r)):
            wp,rp = w+change_work,r+change_radiation
            if 0 <= wp < size_w and 0 <= rp < size_r:
                a,b = indices[source,w,r],indices[target,wp,rp]
                perm[a],perm[b] = b,a
        assert np.array_equal(perm[perm],np.arange(len(total)))
        assert np.array_equal(total[perm],total)
        return perm
    at_a = step(0,1,0,ein[0]-eout[0])
    at_b = step(2,3,0,ein[1]-eout[1])
    move_input = step(0,2,ein[0]-ein[1],0)
    move_daughter = step(1,3,eout[0]-eout[1],0)
    start = indices[0,initial,0]
    final = (move_daughter[at_a[start]],at_b[move_input[start]])
    return [np.unravel_index(int(x),indices.shape) for x in final]


def physical_observations(cfg, energy):
    species = cfg["species"]
    reactions = np.zeros((len(energy),len(species)))
    for row,(neutron,parent,daughter) in zip(reactions,cfg["captures"]):
        row[[neutron,parent,daughter]] = [1,1,-1]
    # Normalize the clock column to roughly unit norm when comparing numerical ranks.
    clock_column = energy / max(energy)
    base = np.column_stack((reactions,-clock_column))
    witnesses = []
    minimum_no_neutron = len(species)+1
    checked_menus = 0
    units = np.eye(len(species))
    for k in range(len(species)+1):
        for chosen in itertools.combinations(range(len(species)),k):
            observations = units[list(chosen)]
            allowed = clock_identified(reactions,observations,clock_column)
            augmented = np.vstack((base, np.column_stack((observations,np.zeros(k)))))
            # Independent criterion: any freedom remaining in the clock coordinate?
            visible = np.linalg.norm(null_basis(augmented)[-1]) < 1e-8
            assert allowed == visible
            checked_menus += 1
            if allowed and 0 not in chosen:
                if k < minimum_no_neutron:
                    minimum_no_neutron = k
                if k == minimum_no_neutron:
                    witnesses.append([species[i] for i in chosen])
    pairs = {}
    for i,j in itertools.combinations(range(len(energy)),2):
        pairs[cfg["reaction_labels"][i]+"_"+cfg["reaction_labels"][j]] = (
            (energy[j]+energy[i]) / abs(energy[j]-energy[i]))
    # Two calibrated daughter transport phases cannot distinguish this specific change.
    invisible = np.array([1,-1,0,-1,0,-1,0])
    assert np.allclose(reactions @ invisible, 0)
    return {"known_clock_remaining_work_dimensions":len(species)-matrix_rank(reactions),
            "local_clocks_only_remaining_dimensions":base.shape[1]-matrix_rank(base),
            "single_species_transport_menus_checked":checked_menus,
            "minimum_individual_transports_without_neutron":minimum_no_neutron,
            "smallest_individual_menus_without_neutron":witnesses,
            "relative_condition_for_neutron_free_pairs":pairs}


def coherent_reaction(config):
    e_in = config["input_energy"]
    e_out = config["daughter_energy"]
    release = np.array(e_in)-e_out
    transport = [e_out[1]-e_out[0],e_in[1]-e_in[0]]
    initial = config["work_stock_initial"]
    # Each coordinate denotes matter's state, real work balance, and radiated energy.
    early = [(e_in[0],initial,0), (e_out[0],initial,release[0]), (e_out[1],initial-transport[0],release[0])]
    late = [(e_in[0],initial,0), (e_in[1],initial-transport[1],0), (e_out[1],initial-transport[1],release[1])]
    for route in (early,late):
        assert all(sum(state) == e_in[0]+initial for state in route)
    inputs = np.eye(2, dtype=complex)
    # Columns carry the whole unknown logical qubit, axes are its rail, work, radiation.
    dim_work = max(initial+1,2)
    dim_radiation = int(max(release))+1
    tensor = np.zeros((2,dim_work,dim_radiation,2), complex)
    records = []
    for rail, route in enumerate((early,late)):
        _, balance, emitted = route[-1]
        assert forward_gates(config,initial)[rail] == (3,balance,emitted)
        tensor[rail,balance,emitted,rail] = 1
        record = np.zeros((dim_work,dim_radiation))
        record[balance,emitted] = 1
        records.append(record.ravel())
    energy = np.add.outer(np.arange(dim_work),np.arange(dim_radiation)).ravel()
    cross = np.outer(records[0],records[1])
    signed_read = cross + cross.T
    assert np.allclose((energy[:,None]-energy[None,:])*signed_read, 0)
    # The two output ports constitute an isometry on the actual incoming two-state subspace.
    tensor = tensor.reshape(2,-1,2)
    for sign in (1,-1):
        readout = (records[0]+sign*records[1])/np.sqrt(2)
        partial_map = np.einsum("e,aei->ai",readout,tensor)
        corrected = np.diag([1,sign]) @ partial_map
        assert np.allclose(corrected,inputs/np.sqrt(2))
    # Coarse-graining either permanent local energy record leaves a dephased Choi state.
    choi = np.zeros((2,2,tensor.shape[1]),complex)
    for rail in range(2):
        choi[rail,rail] = tensor[rail,:,rail]/np.sqrt(2)
    reduced = np.einsum("abe,cde->abcd",choi,choi.conj()).reshape(4,4)
    bell = np.array([1,0,0,1])/np.sqrt(2)
    unreturned = float((bell @ reduced @ bell).real)
    assert np.isclose(unreturned, 0.5)
    nu = (release[0]+transport[1]-transport[0])/config["upper_local_release"]
    return {"early_route_matter_work_radiation": [list(map(int,row)) for row in early],
            "late_route_matter_work_radiation": [list(map(int,row)) for row in late],
            "joint_environment_energy":int(energy[np.flatnonzero(records[0])[0]]),
            "inferred_upper_clock_gain":nu,
            "outcome_probabilities_for_every_input":[0.5,0.5],
            "joint_receipt_partner_overlap_after_correction":1,
            "local_fine_receipt_partner_overlap":unreturned}


def bounded_readout(cfg):
    spectral_width = sum(cfg["test_hilbert_widths"])
    epsilon = cfg["readout_commutator_bound_in_energy_units"]
    visibility = cfg["unconditional_visibility_lower_bound"]
    local = cfg["finite_reaction"]["upper_local_release"]
    # Test the continuum inequality with exact noncommuting finite matrices.
    rng = np.random.default_rng(2221)
    for _ in range(64):
        h = np.diag(np.arange(6))
        a = rng.normal(size=(6,6))+1j*rng.normal(size=(6,6))
        obs = (a+a.conj().T)/2
        obs /= np.linalg.norm(obs,ord=2)
        a,b = rng.normal(size=(2,6))+1j*rng.normal(size=(2,6))
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        mean_a,mean_b = (np.vdot(v,h@v).real for v in (a,b))
        lhs = abs((mean_a-mean_b)*np.vdot(a,obs@b))
        rhs = (np.linalg.norm(h@obs-obs@h,ord=2)
               +np.linalg.norm(h@a-mean_a*a)+np.linalg.norm(h@b-mean_b*b))
        assert lhs <= rhs+1e-10
    return {"width_and_commutator_budget":spectral_width+epsilon,
            "max_energy_mismatch":(spectral_width+epsilon)/visibility,
            "max_clock_gain_mismatch":(spectral_width+epsilon)/(visibility*local)}


def balanced_column(total, left):
    """Number amplitudes of two distinguishable resonant modes after a real balanced beamsplitter."""
    right = total-left
    column = np.zeros(total+1)
    for k in range(total+1):
        coefficient = sum(math.comb(left,j)*math.comb(right,k-j)*(-1)**(right-k+j)
                          for j in range(max(0,k-right),min(k,left)+1))
        ratio = math.factorial(k)*math.factorial(total-k)/(math.factorial(left)*math.factorial(right))
        column[k] = coefficient*np.sqrt(ratio/2**total)
    assert np.isclose(column @ column,1)
    return column


def birth_encoder():
    # Reuse the previously audited change of basis of the actual archived ENCODE.
    spec = importlib.util.spec_from_file_location("round1940_seed",HERE.parent/"../archive_1930_1965/1940"/"check.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source.seed_isometry()


def ordinary_exchange(cfg):
    encoder = birth_encoder()
    ein, eout = cfg["input_energy"],cfg["daughter_energy"]
    qa,qb = (ein[j]-eout[j] for j in (0,1))
    wd,wi = eout[1]-eout[0],ein[1]-ein[0]
    mirror_stock = wd+qb
    assert mirror_stock == wi+qa
    tested = []
    for initial in (cfg["work_stock_initial"],mirror_stock):
        early,late = initial-wd,initial-wi
        assert forward_gates(cfg,initial) == [(3,early,qa),(3,late,qb)]
        total = early+qa
        assert late+qb == total
        col0,col1 = (balanced_column(total,i) for i in (early,late))
        prob0,prob1 = col0**2,col1**2
        counts = np.arange(total+1)
        variances = [sum(p*(counts-total/2)**2) for p in (prob0,prob1)]
        assert np.allclose(variances,[(total+2*i*(total-i))/4 for i in (early,late)])
        overlap = float(sum(abs(col0*col1)))
        if initial == mirror_stock:
            for k in counts:
                # The two archived child words are 01 and 10; the first child controls the route.
                mapping = np.kron(np.diag([col0[k],(-1.)**(total-k)*col1[k]]),np.eye(2))
                assert np.allclose(encoder.conj().T @ mapping @ encoder,col0[k]*np.eye(2))
        tested.append({"starting_work_stock":initial,"total_at_reader":total,
                       "count_variance_by_route":variances,"optimally_corrected_Bell_overlap":(1+overlap)/2,
                       "exact_heralded_return_probability_with_filter":float(np.minimum(prob0,prob1).sum())})
    for total in range(1,13):
        columns = np.array([balanced_column(total,k) for k in range(total+1)])
        assert np.allclose(columns @ columns.T,np.eye(total+1))
        for a,b in itertools.combinations(range(total+1),2):
            assert bool(np.allclose(columns[a]**2,columns[b]**2)) == (a+b==total)
    return tested


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(format(value,".10g"))
    return value


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check",action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    previous = json.loads((HERE/cfg["prior_nuclear_input"]).read_bytes())
    energies = np.array([previous["table_VIII_binding_eV"][label][0] for label in cfg["reaction_labels"]])
    out = rounded({"physical_reaction_rows":physical_observations(cfg,energies),
                   "coherent_forward_routes":coherent_reaction(cfg["finite_reaction"]),
                   "ordinary_two_mode_exchange_on_actual_birth_code":ordinary_exchange(cfg["finite_reaction"]),
                   "conditional_calibration_resolution":bounded_readout(cfg)})
    if args.parse_args().check:
        assert out == json.loads((HERE/"results.json").read_bytes())
        print("2221 verified clock observability, optimal neutron-free transfer and joint energy-conserving readout.")
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
