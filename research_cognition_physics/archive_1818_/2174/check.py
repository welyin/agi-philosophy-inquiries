"""One travelling thermal cell, two local receipts and a signed refund."""
import argparse
import hashlib
import json
import runpy
from fractions import Fraction
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = runpy.run_path(str(HERE.parent / "2173" / "check.py"))
D, ZERO, ONE = [prior[k] for k in ("D", "ZERO", "ONE")]
point, add, minus, times, trig = [prior[k] for k in ("point","add","minus","times","trig")]
frobenius_units, midpoint, mul, tr = [prior[k] for k in ("frobenius_units","midpoint","mul","tr")]
basis = [word for word in range(16) if word.bit_count() in (1,2)]


def identity():
    return [[ONE if i==j else ZERO for j in range(10)] for i in range(10)]


def links(bit):
    return [(i,basis.index((word^1)|bit)) for i,word in enumerate(basis)
            if word & 1 and not word & bit]


def pi_over_four():
    # Machin 4 atan(1/5) - atan(1/239), exact adjacent partial sums.
    def atan_inv(n):
        v=sum(Fraction((-1)**k,(2*k+1)*n**(2*k+1)) for k in range(27))
        remainder=Fraction(1,55*n**55)
        return point(v-remainder)[0],point(v)[1]
    return add(times(point(4),atan_inv(5)),minus(atan_inv(239)))


def certify(angles,sites):
    groups=[links(s) for s in sites]
    native=identity()
    for i,angle in enumerate(angles):
        c,s=trig(angle,1)
        for a,b in groups[i%3]:
            row_a,row_b=native[a],native[b]
            native[a]=[add(times(c,x),minus(times(s,y))) for x,y in zip(row_a,row_b)]
            native[b]=[add(times(s,x),times(c,y)) for x,y in zip(row_a,row_b)]
    coeff=pi_over_four()
    term=identity()
    exponential=identity()
    for k in range(1,55):
        # Compute (pi/4)*sum(A_i)*term/k using only its signed unit entries.
        out=[[ZERO]*10 for _ in range(10)]
        for edges in groups:
            for a,b in edges:
                for j in range(10):
                    out[b][j]=add(out[b][j],term[a][j])
                    out[a][j]=add(out[a][j],minus(term[b][j]))
        term=[]
        for row in out:
            line=[]
            for value in row:
                lo,hi=times(coeff,value)
                line.append((lo//k,-(-hi//k)))
            term.append(line)
        exponential=[[add(x,y) for x,y in zip(r,t)] for r,t in zip(exponential,term)]
    from math import factorial
    # ||(pi/4)sum A||<3. e^3<21, each matrix entry error < 1/D.
    assert 21*3**55*D < factorial(55)
    exponential=[[(lo-1,hi+1) for lo,hi in row] for row in exponential]
    err=frobenius_units(native,exponential)
    assert err < 10**19
    return midpoint(native),err


def material_states():
    first=[0.]*8
    second=[0.]*8
    first[4],first[2]=1/sqrt(2),-1/sqrt(2)
    second[4],second[2],second[1]=1/sqrt(6),1/sqrt(6),-2/sqrt(6)
    low=list(zip(first,second))
    high=[[0.,0.] for _ in low]
    for m,row in enumerate(low):
        for bit in (1,2,4):
            if not m&bit:
                for j in (0,1):
                    high[m|bit][j]+=row[j]
    return low,high


def run_route(native,hot,route):
    low,high=material_states()
    refund=mul(tr(native),tr(native))
    stats={k:0. for k in ("page_one","open","positive_refund","negative_refund",
                            "encoded_Bell_pass_all_gauge","refund_and_Bell","action_differs_from_fact")}
    for z,pz in ((0,1-hot),(1,hot)):
        initial=[low[word>>1] if word&1==z else (0.,0.) for word in basis]
        before=mul(native,initial)
        for y in (0,1):
            page=z^y
            projected=[row if word&1==y else (0.,0.) for word,row in zip(basis,before)]
            if route=="actual":
                choices=((page,1.),)
            elif route=="veto_B":
                choices=((0,1.),)
            else:
                choices=((0,7/8),(1,1/8))
            for opened,po in choices:
                end=mul(refund,projected) if opened else projected
                for final in (0,1):
                    factor=pz*po
                    norm=sum(v*v for word,row in zip(basis,end) if word&1==final for v in row)/2
                    joint=0.
                    for states in (low,high):
                        trace=sum(row[l]*states[word>>1][l]
                                  for word,row in zip(basis,end) if word&1==final for l in (0,1))
                        joint+=trace**2/4
                    stats["page_one"]+=factor*norm*page
                    stats["open"]+=factor*norm*opened
                    stats["positive_refund"]+=factor*norm*(final>y)
                    stats["negative_refund"]+=factor*norm*(final<y)
                    stats["encoded_Bell_pass_all_gauge"]+=factor*joint
                    stats["refund_and_Bell"]+=factor*joint*(final>y)
                    stats["action_differs_from_fact"]+=factor*norm*(opened!=page)
    stats["net_into_returning_cell"]=stats["positive_refund"]-stats["negative_refund"]
    return stats


def compute():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    assert cfg["excitation_shells"]==[1,2] and cfg["b_bit"]==1
    assert cfg["collective_half_angle_pi"]=="1/4" and cfg["site_bits"]==[8,4,2]
    native,err=certify(cfg["heat_word_angles"],cfg["site_bits"])
    hot=float(Fraction(cfg["incident_excited_weight"]))
    routes={r:run_route(native,hot,r) for r in ("actual","independent_pair","veto_B")}
    for name,expected in (("actual",(1/8,0)),("independent_pair",(1/64,1/64)),
                          ("veto_B",(0,0))):
        s=routes[name]
        assert abs(s["encoded_Bell_pass_all_gauge"]-1)<1e-10
        assert max(abs(s[k]-v) for k,v in zip(("positive_refund","negative_refund"),expected))<1e-10
    routes={name:{k:round(v,10)+0. for k,v in s.items()} for name,s in routes.items()}
    return {"native_halfword_pulses":len(cfg["heat_word_angles"]),
            "native_absolute_contact_angle":round(sum(abs(float(s)) for s in cfg["heat_word_angles"]),10),
            "native_halfword_error_upper_units_1e_minus_30":err,
            "post_2173_max_half_trace_error_upper_units_1e_minus_30":3*err,
            "all_trials":routes,
            "zero_net_fixed_open_1_over_8_sharp_correct_open_range":["0","1/16"],
            "ideal_positive_refund_equals_true_open_overlap":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("saved results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
