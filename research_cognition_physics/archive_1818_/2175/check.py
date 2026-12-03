"""Finite mechanical rotor, two-state heat carrier, and all three material spins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = ({4:1/math.sqrt(2), 2:-1/math.sqrt(2)},
     {4:1/math.sqrt(6), 2:1/math.sqrt(6), 1:-2/math.sqrt(6)})
U = [{7 ^ i:-z for i,z in d.items()} for d in D]


def pulse(initial, diagonal, links, time):
    # Finite sector norm <= 3+max(diagonal); Taylor series has ample tail margin.
    v = initial[:]
    result = v[:]
    for j in range(1, 64):
        v = [(-1j*time/j)*(e*x+sum(v[n] for n in neighbors))
             for e,x,neighbors in zip(diagonal,v,links)]
        result = [a+b for a,b in zip(result,v)]
    return result


def evolve(code, packet, hot, kick, kinetic, time):
    # Conserved labels: total spin+carrier excitations, and l-kick*n3.
    states = [w for w in range(8) if 0 <= 1+hot-w.bit_count() <= 1]
    links = [[j for j,w in enumerate(states) if (v^w).bit_count()==1] for v in states]
    out = {}
    initial_labels = {l-kick*(s&1) for l in packet for s in code}
    for label in sorted(initial_labels):
        momenta = [label+kick*(s&1) for s in states]
        initial = [code.get(s,0)*packet.get(l,0) for s,l in zip(states,momenta)]
        vector = pulse(initial,[kinetic*l*l for l in momenta],links,time)
        for s,l,z in zip(states,momenta,vector):
            out[s,l] = z
    assert abs(sum(abs(z)**2 for z in out.values())-1)<1e-12
    return out


def record(packet, p, kick, kinetic, time):
    output = []
    rows = []
    init_energy = kinetic*sum(l*l*a*a for l,a in packet.items())
    for code in D:
        hot = evolve(code,packet,1,kick,kinetic,time)
        cold = evolve(code,packet,0,kick,kinetic,time)
        absorbed = {(s,l):z for (s,l),z in hot.items() if s.bit_count()==2}
        absorb_hot = sum(abs(z)**2 for z in absorbed.values())
        direction = sum(l/abs(kick)*abs(z)**2 for (s,l),z in absorbed.items())/absorb_hot
        released = sum(abs(z)**2 for (s,l),z in cold.items() if s==0)
        final_en = 0
        for prob,full in ((p,hot),(1-p,cold)):
            final_en += prob*kinetic*sum(l*l*abs(z)**2 for (s,l),z in full.items())
        rows.append({"p_absorb":p*absorb_hot,"p_release":(1-p)*released,
                     "plate_momentum_on_absorption":direction,
                     "net_control_work_plate_only":final_en-init_energy})
        output.append(absorbed)
    all_l = sorted({l for d in output for _,l in d})
    bell = 0
    for l in all_l:
        amp = sum(sum(c*source.get((spin,l),0) for spin,c in target.items())
                  for target,source in zip(U,output))/2
        bell += abs(amp)**2
    bell_and_heat = p*bell
    heat = sum(d["p_absorb"] for d in rows)/2
    return rows,{"p_absorb":heat, "p_bell_and_absorb":bell_and_heat,
                 "conditional_bell":bell_and_heat/heat},output


def calculate(data):
    s = data["plate_momentum_cutoff"]
    h = data["carrier_orbital_difference"]
    kinetic = data["plate_rotational_energy_over_hbar_g"]
    p = data["heat_high_probability"]
    time = math.pi*data["pulse_area_over_pi"]
    denom = math.sqrt(math.comb(4*s,2*s))
    packet = {l:math.comb(2*s,s+l)/denom for l in range(-s,s+1)}
    def visibility(shift):
        return sum(a*packet.get(l+shift,0) for l,a in packet.items())
    c, c2 = visibility(h),visibility(2*h)
    success = (5+4*c)/9
    recoil = -(7+2*c)/(3*(5+4*c))
    predicted_bell = p*(33+28*c+20*c2)/81
    lim,bell0,ports = record(packet,p,h,0,time)
    assert abs(lim[1]["p_absorb"]-p*success)<1e-12
    assert abs(lim[1]["plate_momentum_on_absorption"]-recoil)<1e-12
    assert abs(bell0["p_bell_and_absorb"]-predicted_bell)<1e-12
    assert abs(lim[1]["p_release"]-(1-p)*(1-success)*math.sin(math.sqrt(3)*time)**2)<1e-12
    for l in range(-s-h,s+h+1):
        a,b,d = (packet.get(n,0) for n in (l-h,l,l+h))
        truth = ((a+2*b)**2/3 + 2*(b+2*d)**2/3)/9
        calc = sum(abs(z)**2 for (spin,n),z in ports[1].items() if n==l)
        assert abs(truth-calc)<1e-12
    forward,bell,_ = record(packet,p,h,kinetic,time)
    backward,mirror_bell,_ = record(packet,p,-h,kinetic,time)
    for pos,neg in zip(forward,backward):
        for key in pos:
            assert abs(pos[key]-(neg[key] if "momentum" not in key else -neg[key]))<1e-12
    assert all(abs(bell[k]-mirror_bell[k])<1e-12 for k in bell)
    eta = time*kinetic*(s+h)**2
    span = (s+h)/h
    recoil_budget = (2*span+abs(recoil))*eta/(success-eta)
    assert abs(forward[1]["plate_momentum_on_absorption"]-recoil)<recoil_budget
    return {"packet_C_and_C2": [c,c2], "kick_unit_l":h,
            "frozen_limit_d0_d1":lim,"frozen_limit_bell":bell0,
            "finite_rotor_d0_d1":forward,"finite_rotor_bell":bell,
            "mirror_finite_d0_d1":backward,
            "finite_rotor_state_norm_error_upper":eta,
            "d1_conditional_mean_error_upper":recoil_budget,
            "hot_conditional_sample_count_for_halfwidth_0p2_risk_0p05":
                 math.ceil(2*span**2*math.log(40)/.2**2),
            "carrier_gap_over_rotational_unit":h*h-2*h*data["carrier_twist"]}


def rounded(x):
    if isinstance(x,float):
        return round(x,12)
    if isinstance(x,list):
        return [rounded(i) for i in x]
    if isinstance(x,dict):
        return {k:rounded(i) for k,i in x.items()}
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    token=json.dumps(result,indent=2)+"\n"
    dest=HERE/"results.json"
    if args.check:
        if json.loads(dest.read_text(encoding="utf8"))!=result:
            raise SystemExit("results.json differs")
        print("2175 OK",hashlib.sha256(token.encode()).hexdigest()[:12])
    else:
        dest.write_text(token,encoding="utf8")
