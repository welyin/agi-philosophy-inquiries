"""Count-preserving source collisions and joint finite-window field-stress readouts."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def recoil_energy(mass, momentum):
    return momentum * momentum / (math.hypot(mass, momentum) + mass)


def collect_ledger(n, p, mass, support_mass, released, budget):
    energy = math.hypot(p, mass)

    def work(j, r):
        return budget + j * (released - energy) - recoil_energy(support_mass, r * p)

    lowest = budget
    largest_error = 0.0
    for j in range(1, n+1):
        for r in range(1-j, j, 2):
            for direction in (-1, 1):
                new_r = r - direction
                old_energy = released + recoil_energy(support_mass, r*p) + work(j-1,r)
                new_energy = energy + recoil_energy(support_mass, new_r*p) + work(j,new_r)
                largest_error = max(largest_error, abs(old_energy-new_energy))
                lowest = min(lowest, work(j,new_r))
    assert lowest >= 0 and largest_error < 1e-12
    by_k = []
    for k in range(n+1):
        r = 2*k-n
        by_k.append({"k":k, "recoil_momentum":r*p, "support_kinetic":recoil_energy(support_mass,r*p),
                     "remaining_work":work(n,r)})
    return {"min_work_all_paths":lowest, "max_step_energy_defect":largest_error,
            "endpoints":by_k, "released_material_total":n*released, "field_total":n*energy}


def readout(mass, p, window, phase):
    energy = math.hypot(mass,p)
    co, counter = energy-p, energy+p
    scale = co*co + counter*counter
    overlap = math.sin(window)/window if window else 1
    off = co*counter/scale * overlap * cmath.exp(1j*phase)
    return ((co*co/scale, off), (off.conjugate(), counter*counter/scale))


def joint(n, k, first, second, keep_addresses):
    words = [word for word in range(1<<n) if word.bit_count()==k]
    result = 0j
    for x in words:
        a, b = x&1, (x>>1)&1
        for ap in (0, 1):
            for bp in (0, 1):
                y=(x & ~3) | ap | (bp<<1)
                if y.bit_count()!=k or (keep_addresses and y!=x):
                    continue
                result += first[a][ap]*second[b][bp]/len(words)
    assert abs(result.imag)<1e-13 and -1e-13 <= result.real <= 1+1e-13
    return result.real


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.10g}") if abs(x)>1e-13 else 0.0
    return x


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    n, w, chosen = cfg["n"],cfg["bright_fraction"],cfg["conditional_k"]
    mass,p = cfg["scalar_mass"],cfg["momentum_magnitude"]
    win = cfg["spread_p_times_uniform_window_width"]
    r0 = readout(mass,p,win,0)
    rpi = readout(mass,p,win,math.pi)
    rquad = readout(mass,p,win,math.pi/2)
    rows = []
    total = 0.0
    for k in range(n+1):
        pk = math.comb(n,k)*w**k*(1-w)**(n-k)
        j0 = joint(n,k,r0,r0,False)
        jpi = joint(n,k,r0,rpi,False)
        flat = joint(n,k,r0,r0,True)
        quadrature = joint(n,k,r0,rquad,False)
        fraction = k*(n-k)/(n*(n-1))
        diff = j0 - jpi
        predicted = 4*abs(r0[0][1])**2*fraction
        assert abs(diff-predicted) < 2e-13
        assert abs(flat - (j0+jpi)/2)<2e-13 and abs(flat-quadrature)<2e-13
        assert abs(flat-joint(n,k,r0,rpi,True))<2e-13
        rows.append({"k":k,"probability":pk,"single":((n-k)*r0[0][0]+k*r0[1][1])/n,
                     "joint_at_0":j0,"joint_at_pi":jpi,"joint_fully_logged":flat,
                     "contrast":diff,"all_start_contribution":pk*diff})
        total += pk*diff
    assert abs(total-4*abs(r0[0][1])**2*w*(1-w))<2e-13
    m0=readout(0,p,win,0)
    assert m0[0][1]==0
    return clean({"round":2493,"calibrated_single_effect":{
        "diag_plus_minus":[r0[0][0],r0[1][1]], "point_offdiagonal":abs(readout(mass,p,0,0)[0][1]),
        "smeared_offdiagonal":abs(r0[0][1])}, "selected_shell":rows[chosen],
        "contrast_all_starts":total,"massless_collinear_contrast":0,"all_shells":rows,
        "ledger":collect_ledger(n,p,mass,cfg["support_mass"],cfg["energy_released_per_internal_transition"],cfg["initial_available_work"])})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    out=(json.dumps(calculate(),sort_keys=True,indent=2)+"\n").encode("utf-8")
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=out:
            raise SystemExit("2493 mismatch")
    else:
        path.write_bytes(out)
    print("2493",hashlib.sha256(out).hexdigest()[:12])


if __name__=="__main__":
    main()
