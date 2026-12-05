"""Resolved versus unresolved force on the original ladder spring. Δ=ℓ=1."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = F(1,4)                # Stiffness of either pair of axial members
D = F(1,2)                # Offset in natural length
REMAINDER = F(3,4)        # Coefficient of x² in the rest of the original spring


def state(x, sign):
    ext = [x+sign*D,x-sign*D]
    tension = [K*v for v in ext]
    energies = [K*v*v/2 for v in ext]
    return tension, energies


def energy(x, sign):
    return sum(state(x,sign)[1])+REMAINDER*x*x


def measured_force(x,sign,angle):
    (inner,outer),_ = state(x,sign)
    strands = [(-2,float(outer)/2),(-1,float(inner)/2),
               (1,float(inner)/2),(2,float(outer)/2)]
    resultant = sum(t for _,t in strands)
    moment = sum(v*t for v,t in strands)
    resolved = sum(math.cos(angle*v)*t for v,t in strands)
    return resultant,moment,resolved


def motor_work(x, sign, shift):
    tension,_=state(x,sign)
    return (tension[0]-tension[1])*shift+K*shift*shift


def stored(obj):
    if isinstance(obj,dict):
        return {k:stored(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [stored(v) for v in obj]
    if isinstance(obj,F):
        return str(obj)
    if isinstance(obj,float):
        return round(obj,12) or 0.0
    return obj


def calculate():
    previous=json.loads((HERE.parent/"../archive_2561_2595/2595"/"results.json").read_text(encoding="utf-8"))
    two=[(row["upper_occupation"],row["step_success"]) for row in previous["rows"]
         if row["successful_step_heat_debit_Delta"]==4]
    assert len(two)==2
    for x in [F(n,8) for n in range(-8,17)]:
        for sign in (-1,1):
            assert energy(x,sign)==x*x+F(1,16)
            assert sum(state(x,sign)[0])+2*REMAINDER*x==2*x
            r,m,_ = measured_force(x,sign,.5)
            assert abs(r-float(2*K*x))<1e-14 and m==0
    reports=[]
    finite_error=float(F(1,100)) + .5*float(2*K)*(2*.04+.05)**2
    for sign in (-1,1):
        detail={}
        for x in (0,1):
            tension,ens=state(x,sign)
            total=sum(tension)
            contrast=tension[1]-tension[0]
            resultant,moment,seen=measured_force(x,sign,math.pi)
            assert abs(seen-float(contrast))<1e-14
            assert (total-contrast)**2/(8*K)==ens[0]
            assert (total+contrast)**2/(8*K)==ens[1]
            assert (ens[1]-ens[0])==total*contrast/(2*K)
            detail[str(x)]={"tensions_inner_outer":tension,"stored_inner_outer":ens,
                            "stress_qh_pi":contrast,"zero_mode":resultant,
                            "section_first_moment_in_h_units":moment,
                            "instrument_work_plus_minus_half":[motor_work(x,sign,D),
                                                              motor_work(x,sign,-D)]}
        reports.append({"preparation_sign":sign,"clamps":detail})
    # Bound on stresses using registered force and spatial uncertainty.
    assert finite_error < float(2*K*D)
    traces=[]
    for x in (0,1):
        before=energy(x,1)
        vals=[energy(x,F(s,4)) for s in range(4,-5,-1)]
        traces.append([v-before for v in vals])
        assert vals[0]==vals[-1] and min(vals)-vals[0]==-F(1,16)
    return stored({"bundle_stiffness":K,"natural_length_offsets":[-D,D],
                   "baseline_preload_energy":F(1,16),"unresolved_spring_energy_change":1,
                   "equal_ticket_round2595":two,"force_certification_error":finite_error,
                   "resolved_states":reports,"quasistatic_reversal_relative_energy":traces})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode("utf-8")
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
