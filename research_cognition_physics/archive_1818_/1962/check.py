"""One paid tree, two strictly local mechanical drives, and a third distance readout."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1])
EX = np.zeros((4, 4))
EX[1, 2] = EX[2, 1] = 1


def read(path):
    return json.loads((HERE / path).read_bytes())


def near(a, b):
    np.testing.assert_allclose(a, b, atol=4e-12, rtol=0)


def exp_hermitian(matrix, scale):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.exp(-1j * scale * values)) @ vectors.conj().T


def station(controls, sense):
    j_minus, j_plus = controls["signed_local_exchange_at_minus_and_plus_stop"]
    j0, g = (j_plus+j_minus)/2, (j_plus-j_minus)/2
    t1 = math.pi * controls["exchange_duration_over_pi"]
    t2 = math.pi * controls["rotation_duration_over_pi"]
    hbar = controls["hbar"]
    # Local Hilbert order: two charged slots, neutral material position.
    h_interaction = np.kron(EX, j0*I+g*Z)
    drive = exp_hermitian(h_interaction, t1/hbar)
    turn = exp_hermitian(X, sense*controls["rotation_omega"]*t2/2)
    unitary = np.kron(np.eye(4),turn) @ drive
    ready = np.kron(np.eye(4),np.ones((2,1))/math.sqrt(2))
    output = (unitary @ ready).reshape(4,2,4)
    effects = [output[:,i,:].conj().T @ output[:,i,:] for i in range(2)]
    near(sum(effects), np.eye(4))
    near(effects[0]-effects[1], sense*EX)  # exact frozen working point
    read_x = (unitary @ ready).conj().T @ np.kron(np.eye(4),X) @ (unitary @ ready)
    near(read_x, np.eye(4)-EX@EX)
    near(EX @ np.diag([2,0,0,-2]),np.diag([2,0,0,-2]) @ EX)
    near(np.kron(X,X) @ EX @ np.kron(X,X),EX)
    return effects, read_x


def actual_pair(u, ref, pa, pb, corr):
    c = pa*pb
    bath = np.diag([1-pa-pb+c,pb-c,pa-c,c]).astype(complex)
    bath[1,2] = bath[2,1] = corr
    assert min(np.linalg.eigvalsh(bath)) > 0
    out = (u @ np.kron(ref,bath) @ u.conj().T).reshape(2,4,2,4)
    rel = np.trace(out,axis1=1,axis2=3)
    bath_out = np.trace(out,axis1=0,axis2=2)
    heat = (bath_out[1,1]+bath_out[3,3]).real-pb
    return rel, heat


def wing_state(rel, ref):
    # The two relative coordinates are simultaneously complemented on both wings.
    # The actual right raw charges are opposite the left; simultaneous local flips
    # preserve EX, so this uses the local anchored representation on both wings.
    joint = np.kron(rel,ref)
    identity = np.eye(16)
    encode = identity[:,[15,10,5,0]]
    return encode @ joint @ encode.T


def test_second_birth(old,spec,ket):
    """Append one more paid pair to either root sign, including arbitrary old leaves."""
    seed = old["read"](spec["tree_inputs"])["seed"]
    birth = old["api"](spec["encoding"])["birth_in_sign_basis"](seed)
    basis = np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    pulse = basis.conj().T @ np.diag([1,np.exp(1j*math.pi/3)]) @ basis
    for g in (0,1):
        partial = (birth @ I[:,g]).reshape(2,2)
        # Contract explicitly from the anchor C to C,N and then split N.
        full = np.einsum("bck,kl,il->ibc",birth.reshape(2,2,2),pulse,partial)
        target = np.zeros((2,2,2),complex)
        for l in (0,1):
            t = g ^ l
            target[g,t,1-t] = np.exp(1j*math.pi/6)*ket[l]
        near(full,target)


def sample(state, effects_a, effects_b, lengths_a, lengths_b):
    rows = []
    for i,j in np.ndindex(2,2):
        x,y = 1-2*i,1-2*j
        p = np.trace(state @ np.kron(effects_a[i],effects_b[j])).real
        u,v = lengths_a[i],lengths_b[j]
        rows.append([x,y,p,u*v/2,math.hypot(u,v)])
    p = np.array([row[2] for row in rows])
    near(sum(p),1)
    x,y = np.array(rows)[:,:2].T
    near([p@x,p@y],[0,0])
    area,length = np.array(rows)[:,3:].T
    return {"probabilities_plusplus_plusminus_minusplus_minusminus":p.tolist(),
            "correlation":p@(x*y),"mean_area":p@area,"mean_diagonal":p@length,
            "mean_squared_diagonal":p@(length**2)}


def run(cfg):
    old = runpy.run_path(str(HERE/"../1960/check.py"))
    spec = read(cfg["heat_model"])
    u = old["compose"](spec)
    src = old["read"](spec["heat_sources"])
    pa,pb = src["probability_excited_A"],src["probability_excited_B"]
    a = 1/4
    ket = np.array([-1j*math.sqrt(a), math.sqrt(1-a)])
    test_second_birth(old,spec,ket)
    ref = np.outer(ket,ket.conj())
    rad = read(cfg["radar"])
    o,b,c = np.asarray(rad["survey_vertices"])[cfg["aperture"]]
    near((b-o)@(c-o),0)
    arms = np.linalg.norm([b-o,c-o],axis=1)
    ds = np.array(cfg["tip_half_travel"])
    lengths = np.stack([arms+ds,arms-ds],axis=1)
    fx, read_x = station(cfg,1)
    rev, _ = station(cfg,-1)
    z = spec["real_exchange_coherence_example"]
    rows = {}
    for key,value in [("positive",z),("negative",-z),("thermal_dephased",0)]:
        rel,heat = actual_pair(u,ref,pa,pb,value)
        near(heat,13/112)
        rho = wing_state(rel,ref)
        row = sample(rho,fx,fx,*lengths)
        corr = 2*np.real(rel[0,1]*ref[1,0])
        near(row["correlation"],corr)
        near(row["mean_area"],6+ds.prod()*corr/2)
        row["one_axis_reversed_correlation"] = sample(rho,rev,fx,*lengths)["correlation"]
        row["reference_dephased_correlation"] = sample(wing_state(rel,np.diag(np.diag(ref))),fx,fx,*lengths)["correlation"]
        near(row["one_axis_reversed_correlation"],-corr)
        near(row["reference_dephased_correlation"],0)
        x_end = np.trace(rho @ np.kron(read_x,np.eye(4))).real
        d = cfg["initial_symmetric_well_gap"]
        row.update(heat_B_over_gap=heat, v_hot_imag=rel[0,1].imag,
                   per_site_work_before_latch=d*(1-x_end)/2,
                   per_site_extra_work_to_zero_tunnel_latch=d*x_end/2,
                   mean_diagonal_clock=2*row["mean_diagonal"]/rad["round_trip_speed"]+rad["reflector_delay"])
        rows[key] = row
    high,low = rows["positive"],rows["negative"]
    diffs = {k: high[k]-low[k] for k in ["correlation","mean_area","mean_diagonal","mean_diagonal_clock"]}
    max_rt = 2*math.hypot(*lengths[:,0])/rad["round_trip_speed"]+rad["reflector_delay"]
    assert max_rt < cfg["latch_hold"]
    # Conservative gap allowing distinct angular errors for the two heat signs,
    # followed by independent implementation errors in total variation per sign.
    systematic_gap = (math.cos(cfg["maximum_exchange_angle_error"])**2 * high["correlation"]
                      -low["correlation"]-4*cfg["per_batch_instrument_TV"])
    assert systematic_gap > 0
    n = math.ceil(4*math.log(1/cfg["alpha"])/systematic_gap**2)
    radius = cfg["tip_position_error"]
    area_two_error = (sum(lengths[:,0])*radius+radius**2)
    range_two_error = 2*math.sqrt(2)*radius+rad["clock_tick"]*rad["round_trip_speed"]
    # With fair rail marginals, all score differences are parity differences.
    k_diag = diffs["mean_diagonal"]/diffs["correlation"]
    # The TV ball can also change one-leg means; price that at full range.
    full_width = math.hypot(*lengths[:,0])-math.hypot(*lengths[:,1])
    gain_gap = systematic_gap+4*cfg["per_batch_instrument_TV"]
    raw_tv_limit = (abs(k_diag)*gain_gap-range_two_error)/(2*full_width)
    tighter = cfg["tighter_TV_for_raw_geometry_example"]
    raw_length_margin = abs(k_diag)*gain_gap-range_two_error-2*tighter*full_width
    max_area = lengths[0,0]*lengths[1,0]/2
    min_area = lengths[0,1]*lengths[1,1]/2
    raw_area_margin = ds.prod()/2*gain_gap-area_two_error-2*tighter*(max_area-min_area)
    assert min(raw_area_margin,raw_length_margin)>0
    return {"scenarios":rows,"positive_minus_negative":diffs,
            "verified_native_heat_columns":8,"paid_tree_rest_units":11,
            "radar_max_round_trip":max_rt,"joint_score_robust_gap":systematic_gap,
            "independent_trials_per_sign_for_one_sided_reversal_risk":n,
            "two_batch_rail_area_error_if_right_angle_exact":area_two_error,
            "two_batch_rail_and_tick_diagonal_error":range_two_error,
            "max_unstructured_TV_per_sign_for_direct_diagonal_sign":raw_tv_limit,
            "raw_diagonal_gap_with_tighter_TV":raw_length_margin,
            "raw_area_gap_with_tighter_TV":raw_area_margin,
            "trials_per_sign_direct_raw_diagonal_example":math.ceil(
                math.log(1/cfg["alpha"])*(full_width+range_two_error)**2/raw_length_margin**2),
            "diagonal_parity_coefficient":k_diag}


def rounded(node):
    if isinstance(node,dict):
        return {k:rounded(v) for k,v in node.items()}
    if isinstance(node,list):
        return [rounded(v) for v in node]
    if isinstance(node,(float,np.floating)):
        return round(float(node),12)+0.0
    return node


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = rounded(run(read("inputs.json")))
    data = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.check:
        if read("results.json") != result:
            raise SystemExit("recalculation differs")
    else:
        (HERE/"results.json").write_text(data,encoding="utf-8")
    print("1962",hashlib.sha256(data.encode()).hexdigest()[:12])
