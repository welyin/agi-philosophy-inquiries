"""Four-momentum shell intersection and a partner witness for a transverse donor."""
import argparse
import hashlib
import json
from itertools import product
from math import isclose, sqrt, pi
from pathlib import Path


HERE = Path(__file__).resolve().parent
SIGNS = (-1, 1)


def kin(mass, p):
    return p*p/(sqrt(mass*mass+p*p)+mass)


def defect(m, kx, nz, p=2.0):
    eff = sqrt(m*m + kx*kx + nz*nz)
    return kin(eff,p)-kin(sqrt(m*m+3),p)


def label_state(s, transverse, longitudinal):
    # H internal sign s with H at rest; R modes in registered units.
    return (s, 0, transverse, longitudinal)


def out_state(s, transverse):
    # Reset into the already present +1 internal basis state.
    return (1, 2*s, transverse, 0)


def totals(state, m, heavy):
    _, hy, rz, ry = state
    return (hy+ry,rz,sqrt(heavy*heavy+hy*hy)+sqrt(m*m+rz*rz+ry*ry))


def mode_swap_audit(m, heavy, crossed):
    k = sqrt(3)
    swaps = {}
    for s, j in product(SIGNS, repeat=2):
        a = label_state(s,j*k,2*s)
        b = out_state(s,j*k)
        ta,tb = totals(a,m,heavy),totals(b,m,heavy)
        assert all(abs(x-y)<1e-13 for x,y in zip(ta,tb))
        amp = 1j if crossed and (s,j)==(-1,-1) else -1j
        swaps[a] = (b,amp)
        swaps[b] = (a,amp)
    assert len({b for b,_ in swaps.values()})==len(swaps)
    # Old spectator entangled with H, while R is independent and coherent.
    initial = {(s,label_state(s,j*k,2*u)):1/sqrt(8)
               for s,j,u in product(SIGNS,repeat=3)}
    after = {}
    for (ref,a), psi in initial.items():
        b, amp = swaps.get(a,(a,1.0))
        after[ref,b] = amp*psi
    assert isclose(sum(abs(x)**2 for x in after.values()),1)
    good = {state:x for state,x in after.items() if state[1][1]!=0}
    success = sum(abs(x)**2 for x in good.values())
    bell_prob = 0.0
    for j in SIGNS:
        projection = sum(good[s,out_state(s,j*k)] for s in SIGNS)/sqrt(2)
        bell_prob += abs(projection)**2
    right_which = abs((good[-1,out_state(-1,k)]-
                       good[-1,out_state(-1,-k)])/sqrt(2))**2
    hist = sorted(round(abs(psi)**2,12) for psi in good.values())
    return {
        "success":success, "success_and_old_Bell":bell_prob,
        "old_Bell_given_success":bell_prob/success,
        "success_and_H_minus_and_R_X_minus":right_which,
        "H_minus_and_R_X_minus_given_success":right_which/success,
        "joint_success_momentum_cell_weights":hist}


def rounded(data):
    if isinstance(data,float):
        return float(format(data,".12g"))
    if isinstance(data,dict):
        return {k:rounded(v) for k,v in data.items()}
    if isinstance(data,(list,tuple)):
        return [rounded(x) for x in data]
    return data


def compute():
    model = json.loads((HERE.parent/"2152"/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE.parent/"2151"/"results.json").read_text(encoding="utf-8"))
    sx,sy,sz = model["mode_steps_xyz"]
    nx,ny,nz = model["band_cutoffs"]
    assert (sx,sy,sz,nx,ny,nz)==(.11,1,1,6,2,1)
    m = 1/1.00811342523
    mlo,mhi = old["mass_light"]
    heavy = sqrt(m*m+3)
    assert abs(heavy-old["central_add_mass"])<1e-12
    ys = [y for y in range(-ny,ny+1) if abs(y-2)<=ny and abs(y+2)<=ny]
    assert ys==[0]
    cells = [(defect(m,i*sx,j*sz),i,j) for i in range(nx+1) for j in range(nz+1)]
    old_min,i,j = min(cells)
    assert (i,j)==(6,1)
    # |k|^2 just below and above 3 on a grid extended to arbitrary integers.
    shells = sorted({121*a*a + 10000*b*b for a in range(20) for b in range(3)})
    below = max(v for v in shells if v<30000)
    above = min(v for v in shells if v>30000)
    assert 30000 not in shells and below==27424 and above==30449
    # Larger nonnegative indices have |k|^2>4>=3.0449.
    near_defects = [kin(sqrt(m*m+v/10000),2)-kin(heavy,2) for v in [below,above]]
    return rounded({
        "scope":"Central mass branch M^2=m^2+3. c=hbar=1. No unregistered recoil on success.",
        "m":m,"M":heavy,"P_longitudinal":2,
        "old_box":{
            "allowed_common_final_y_indices":ys,
            "maximum_transverse_norm_squared":(sx*nx)**2+(sz*nz)**2,
            "required_for_the_light_R":3,
            "smallest_kinetic_defect_central":old_min,
            "smallest_defect_with_worst_mass_and_x_step":defect(mhi,6*.1101,1),
            "rounded_monotone_lower_bound_with_x_step_0.11_plusminus_0.0001":.1484,
            "bracketing_untruncated_transverse_squared_norms_at_exact_old_step":
                [below/10000,above/10000],
            "kinetic_defects_at_these_two_untruncated_shells":near_defects},
        "replaced_z_period":{
            "period":2*pi/sqrt(3),"original_period":2*pi,"new_abs_z_momentum":sqrt(3),
            "R_initial_energy_at_y2":sqrt(m*m+3+4),"R_final_energy":heavy,
            "R_initial_kinetic_from_rest":sqrt(heavy*heavy+4)-m,
            "remaining_transverse_kinetic":heavy-m,
            "y2_kinetic_transfer":kin(heavy,2),"heldout_y1_kinetic_transfer":kin(heavy,1),
            "heldout_y1_energy_for_rest_light_R_instead":kin(m,1)},
        "phase_witness":{
            "unmarked":mode_swap_audit(m,heavy,False),
            "marked":mode_swap_audit(m,heavy,True)}
    })


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    assert data["old_box"]["smallest_defect_with_worst_mass_and_x_step"] > .1484
    clean,marked = data["phase_witness"].values()
    assert clean["joint_success_momentum_cell_weights"] == marked["joint_success_momentum_cell_weights"]
    assert clean["old_Bell_given_success"]==1 and marked["old_Bell_given_success"]==.5
    text = json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=text:
            raise SystemExit("independent results differ")
    else:
        target.write_text(text,encoding="utf-8",newline="\n")
    print(hashlib.sha256(text.encode()).hexdigest()[:12])
