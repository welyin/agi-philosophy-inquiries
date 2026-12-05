"""Reversible two-parent fusion, the finite donor weight and a matched companion."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def close(a,b):
    np.testing.assert_allclose(a,b,atol=7e-11,rtol=0)


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10) or 0.
    return x


def routes(prev):
    base = prev["HERE"]
    cfg = prev["CFG"]
    spin = runpy.run_path(str(base/cfg["singlets"]))
    four,six = [spin["singlet_basis"](n) for n in (4,6)]
    direct = runpy.run_path(str(base/cfg["fusion"]))["fusion_map"](four,six)
    outs = []
    for cut in prev["CUTS"]:
        order = cut+tuple(i for i in range(6) if i not in cut)
        out = (six@direct).reshape([2]*6+[4]).transpose((*np.argsort(order),6))
        outs.append(six.conj().T@out.reshape(64,4))
    for u in outs:
        close(u.conj().T@u,np.eye(4))
    close(sum(u@u.conj().T for u in outs),8*np.eye(5))
    return outs


def exact_rank(prev):
    # Rational spin contractions in two independent unnormalized valence pairings.
    f = [prev["four_shape"](p) for p in (((0,1),(2,3)),((0,2),(1,3)))]
    dark = next(v for h in f if np.any(v:=prev["insert_pair"](h,(4,5))-prev["insert_pair"](h,(0,1))))
    raw = np.stack([np.einsum("ai,ij,jb->ab",a.reshape(8,2),prev["EPS"],b.reshape(2,8)).ravel()
                    for a,b in itertools.product(f,repeat=2)],axis=1)
    rows = []
    for cut in prev["CUTS"]:
        order = cut+tuple(i for i in range(6) if i not in cut)
        u = raw.reshape([2]*6+[4]).transpose((*np.argsort(order),6)).reshape(64,4)
        rows.append(dark@u)
    for indices in itertools.combinations(range(10),4):
        a = np.array([rows[i] for i in indices],dtype=int)
        det = 0
        for p in itertools.permutations(range(4)):
            inversions = sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
            det += (-1)**inversions*math.prod(int(a[i,p[i]]) for i in range(4))
        if det:
            return {"cuts_zero_based":[list(prev["CUTS"][i]) for i in indices],
                    "four_integer_rows":a.tolist(),"det":det}
    raise AssertionError("Dark reactant projections do not span the two-parent space")


def unitary(h,t):
    v,q = np.linalg.eigh(h)
    return (q*np.exp(-1j*t*v))@q.conj().T


def gate(block,heat,angle):
    up = np.zeros((9,9),complex)
    up[4:,:4] = block
    move = np.kron(np.array([[0,0],[1,0]]),up)
    h = move+move.conj().T
    u = unitary(h,angle)
    return h,[math.sqrt(q)*u.reshape(2,9,2,9)[o,:,j,:] for j,q in enumerate(heat) for o in range(2)]


def model(ports,px,py,delta,beta,angle,companion):
    # Companion: conditioned on A open, B closed is uniform on five shapes
    # and only its four-dimensional image couples. When B is open all four couple.
    access = 4/5 if companion else 1.
    overlap = .5 if companion else 1.
    lower = np.diag([1]*4+[0]*5)
    upper = np.eye(9)-lower
    ratio = math.exp(delta*beta)
    closed = (ratio*4+1)*access
    p6 = closed/(4+closed)
    endpoint = lower.astype(complex)/4
    end6 = np.zeros((9,9),complex)
    end6[4:,4:] = (ratio*px+py)/(4*ratio+1)
    sigma = (1-p6)*endpoint+p6*end6
    h0 = np.zeros((9,9),complex)
    h0[4:,4:] = -delta*px
    superop = np.zeros((81,81),complex)
    fwd = np.zeros(2)
    rev = np.zeros(2)
    percut = []
    for port in ports:
        row = []
        for i,(proj,cell_gap) in enumerate([(px,delta),(py,0.)]):
            high = 1/(1+math.exp(beta*cell_gap))
            h,ks = gate(overlap*proj@port/2,[1-high,high],angle)
            total = np.kron(np.diag([0,cell_gap]),np.eye(9))+np.kron(np.eye(2),h0)
            close(total@h,h@total)
            if companion:
                ks = [math.sqrt(access)*k@lower for k in ks]+[k@upper for k in ks]+[math.sqrt(1-access)*lower]
            close(sum(k.conj().T@k for k in ks),np.eye(9))
            forward = sum(np.trace(upper@k@endpoint@k.conj().T).real for k in ks)
            backward = sum(np.trace(lower@k@end6@k.conj().T).real for k in ks)
            close(forward/backward,p6/(1-p6))
            fwd[i] += forward/(2*len(ports))
            rev[i] += backward/(2*len(ports))
            row.append([forward,backward])
            superop += sum(np.kron(k.conj(),k) for k in ks)/(2*len(ports))
        percut.append(row)
    flat = sigma.ravel(order="F")
    close(superop@flat,flat)
    assert abs(sum(fwd)/sum(rev)-p6/(1-p6))<1e-10
    ev = np.sort(abs(np.linalg.eigvals(superop)))[::-1]
    reset = np.outer(flat,np.eye(9).ravel(order="F"))
    slots = CFG["finite_reaction_slots"]
    dist = min(1.,4.5*np.linalg.norm(np.linalg.matrix_power(superop,slots)-reset,2))
    heat_out = (1-p6)*fwd[0]*delta
    close(heat_out,p6*rev[0]*delta)
    return {"closed_probability":p6,"closed_to_open_statistical_weight":p6/(1-p6),
            "tagged_latched_area_over_current_four":1+.5*p6,"two_lumps_area_over_four":2-.5*p6,
            "conditional_reaction_rate_given_open":sum(fwd),"conditional_reverse_rate_given_closed":sum(rev),
            "forward_rate_x_and_y_including_fair_color_choice":fwd.tolist(),
            "reverse_rate_x_and_y_including_fair_color_choice":rev.tolist(),
            "full_stationary_trials_forward_events":(1-p6)*sum(fwd),
            "positive_cell_energy_per_all_stationary_trials":heat_out,
            "negative_cell_energy_per_all_stationary_trials":-heat_out,
            "reaction_rate_one_fixed_cut_given_44_per_raw_incoming_mixture":CFG["source_44_probability_example"]*sum(percut[0][i][0] for i in range(2))/2,
            "second_eigenvalue_modulus_numerical":ev[1],
            "finite_slots":slots,
            "worst_state_and_partner_trace_distance_upper_numerical":max(1e-9,dist)}


def physical_companion_check(port,other,px,delta,beta,angle):
    # One genuine 40-dimensional opposite-latch material and its real bath qubit.
    shift = np.zeros((40,40),complex)
    shift[20:,:20] = np.kron(px@port,other.conj().T)/4
    up = np.kron(np.array([[0,0],[1,0]]),shift)
    h0 = np.zeros_like(shift)
    h0[20:,20:] = np.kron(-delta*px,np.eye(4))
    energy = np.kron(np.eye(2),h0)+np.kron(np.diag([0,delta]),np.eye(40))
    close(energy@up,up@energy)
    high=1/(1+math.exp(beta*delta))
    u = unitary(up+up.conj().T,angle).reshape(2,40,2,40)
    forward = (1-high)*np.linalg.norm(u[1,20:,0,:20],"fro")**2/20
    eff = np.linalg.svd(px@port,compute_uv=False)
    close(forward,(1-high)*(4/5)*np.mean(np.sin(angle*eff/4)**2))
    return forward


def previous_fusion_stock(px,py,x,y):
    old = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1853/check.py"))
    _,frame,lower,_,_,_,generator,_,_,_ = old["physical_basis"]()
    cfg = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1835/check.py"))["IN"]
    switch = unitary(generator,math.pi/(2*cfg["coupling_g"]))
    six = np.zeros((7,7),complex)
    six[2:,2:] = (x*px+y*py)/(4*x+y)
    before = np.kron(np.diag([1,0,0]),six)
    after = (switch@before@switch.conj().T).reshape(3,7,3,7)
    selected = np.einsum("j,ajbk,k->ab",lower.conj(),after,lower)
    selected = frame.T@selected@frame
    close(selected,np.diag([0,x,y])/(4*x+y))
    success = np.trace(selected).real
    real_fusion = json.loads((HERE.parent/"1857/results.json").read_bytes())
    total = real_fusion["singlet_and_admission_given_44"]*success
    trials = CFG["registered_two_parent_source_trials_example"]
    shortfall = trials*total-CFG["finite_reaction_slots"]
    assert shortfall>0
    return {"duration_times_old_g":math.pi/2,"probe_success_per_selected_six":success,
            "single_gap_heat_unit_given_actual_two_four_parents":total,
            "actual_44_source_stock":trials,
            "log10_probability_too_few_accepted_upper":-2*shortfall**2/trials/math.log(10)}


def main():
    prev = runpy.run_path(str(HERE/CFG["geometry_and_thermal_origin"]))
    ports = routes(prev)
    _,py,rel = prev["metric_and_dark_line"]()
    px = np.eye(5)-py
    dx,dy = 2*math.sqrt(1+1/(1+CFG["strain"])**2),2*math.sqrt(2)
    beta = math.log(5/2)/dy
    delta = dy-dx
    x,y = math.exp(-beta*dx),math.exp(-beta*dy)
    close(rel,y/x)
    z = 4*x+y
    slots = CFG["finite_reaction_slots"]
    stock = CFG["three_level_source_stock_example"]
    accepted = (x+y)/(1+x+y)
    assert stock*accepted > slots
    stock_log = -2*(stock*accepted-slots)**2/stock/math.log(10)
    target = z/(2+z)
    old = json.loads((HERE/CFG["previous_port"]).read_bytes())
    close(target,old["stationary_six_probability"])
    angle = CFG["angle"]
    one = model(ports,px,py,delta,beta,angle,False)
    two = model(ports,px,py,delta,beta,angle,True)
    close(two["closed_probability"],target)
    h_latch = dy-math.log(2)/beta
    def closed(cost):
        weight = math.exp(beta*(dy-cost))*z
        return weight/(4+weight)
    close(closed(h_latch),target)
    radar = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1828/check.py"))
    pts = np.array(radar["SPEC"]["survey_vertices"],float)
    initial,_,_,_,_ = radar["reconstruction"](pts)
    pts[:,0] *= 1+CFG["strain"]
    current,_,_,_,_ = radar["reconstruction"](pts)
    actual_two_area = current*(2-target/2)+initial*(1.5+target/2)
    worst = (1+angle)/CFG["weak_filter_detuning_over_coupling"]
    return rounded({"source_gram_exact_certificate":exact_rank(prev),"gap_x":dx,"gap_y":dy,
           "beta":beta,"heat_unit_from_same_field":{"gap":delta,"upper_probability":y/(x+y),
                   "accepted_per_three_level_Gibbs_sample":(x+y)/(1+x+y)},
           "heat_unit_from_actual_1857_conditioned_six":previous_fusion_stock(px,py,x,y),
           "original_latch_cost_example":dy/2,"old_latch_cost_uncompensated_closed_probability":closed(dy/2),
           "latch_cost_to_recover_single_shell":h_latch,"old_singlet_measurement_success_given_44":.25,
           "true_pulse_probability_unsplit_ready":math.sin(angle/2)**2,
           "one_station":one,"paired_unstrained_companion":two,
           "physical_paired_gate":{"total_material_and_cell_dimension":80,
                  "first_cut_x_forward_given_cell_setting_open":physical_companion_check(ports[0],ports[-1],px,delta,beta,angle)},
           "single_shell_closed_probability":target,
           "alternative_latch_gaps_minimum_area_difference_tagged_and_total":.5*abs(one["closed_probability"]-target),
           "radar":{"unstrained_four":initial,"stretched_four":current,
                    "two_station_all_external_faces_mean":actual_two_area},
           "finite_weak_selection":{"g":delta/CFG["weak_filter_detuning_over_coupling"],
                  "duration":angle*CFG["weak_filter_detuning_over_coupling"]/delta,
                  "one_gate_operator_error_upper":worst,
                  "all_slots_worst_additive_error_with_example_coupling":slots*worst},
           "finite_source_supply":{"source_stock":stock,"slots":slots,
                  "log10_probability_too_few_accepted_upper":stock_log,
                  "any_route_timeout_upper":slots*(6/16)**CFG["max_route_dice_attempts_per_slot"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = main()
    p = HERE/"results.json"
    if args.check:
        if result != json.loads(p.read_bytes()):
            raise AssertionError("Frozen results differ")
        print("1858 PASS",hashlib.sha256(p.read_bytes()).hexdigest()[:12])
    else:
        p.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
