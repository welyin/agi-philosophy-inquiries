"""Audit measured drive sweeps separately from a conditional ac charge-force prediction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


SOURCES = (
    ("2267_source4.rar", "Fig 5/b/Fig5b.txt", "cfee233a3efa21455abea1551d21cb0c425fef81c9785d6ec7fccafaf3839701"),
    ("2267_source3.rar", "Fig 4/b/Fig 4b.txt", "12443bc6d9d8795bc1bdbdc250dc9c6d97f2a075e9c82bd7d89d83fed0cfa213"),
    ("2267_source3.rar", "Fig 4/c/Fig 4c.txt", "4abfd5df546809f0f7dbcac7c199c01ef06bc5d63683e2a3f326b877d7893a00"),
)
# Columns of Fig5b, in SI: x^2, uncertainty, shift in angular frequency, uncertainty.
DRIVE = [
    (2.14817995011306e-19,7.08887132078106e-20,0,45582.7848630473),
    (3.73471552817676e-19,1.40544370424891e-19,50534.8273720145,64893.0249020979),
    (4.29048388494598e-19,1.63463909047517e-19,48807.0007010102,64822.6615422592),
    (4.43147675915281e-19,1.57607592231012e-19,126756.716771007,56106.965174906),
    (5.42230002272137e-19,1.98682748802099e-19,141135.367609024,58701.2139058337),
    (6.63658481247108e-19,2.19633171022478e-19,126465.533401012,43751.6880284771),
    (7.16473029664454e-19,2.50579135614623e-19,152578.853772998,48939.6472165212),
    (7.66515177765113e-19,2.55710824831964e-19,209358.839437008,43957.6913123056),
    (8.64691814097266e-19,2.99136118914217e-19,183994.783767998,47557.2179772779),
    (9.39374234270959e-19,3.52957840906223e-19,237302.559919,56528.3549469039),
]
BARE, BARE_ERR = 3.02577e7,6090.33484
RATE, RATE_ERR = 1.9419e8,3.64195e7


def source_audit(folder):
    for i,(archive,entry,expected) in enumerate(SOURCES):
        raw = subprocess.check_output(["tar","-xOf",str(folder/archive),entry])
        assert hashlib.sha256(raw).hexdigest()==expected
        rows = [tuple(map(float,line.split())) for line in raw.splitlines() if line.strip()]
        if i==0:
            assert rows==DRIVE
        else:
            assert [r[1:] for r in rows if r[0]==.764]==[[(BARE,BARE_ERR),(RATE,RATE_ERR)][i-1]]


def r(x):
    return round(x,10)


def common_interval(column, scale, units):
    return [r(units*fn(row[column]+sgn*scale*row[column+1] for row in DRIVE))
            for fn,sgn in ((max,-1),(min,1))]


def ac(x):
    one = 1/(1-1j*x)
    two = (2/(1-.5j*x)+1/(1-2j*x))/3
    assert abs(one.real-abs(one)**2)<1e-13
    mix_variance = 2/9*abs(1/(1-.5j*x)-1/(1-2j*x))**2
    assert abs(two.real-abs(two)**2-mix_variance)<1e-13
    return {"one_IN_QUAD":list(map(r,(one.real,one.imag))),
            "mixture_IN_QUAD":list(map(r,(two.real,two.imag))),
            "mixture_semicircle_deficit":r(mix_variance)}


def hidden_terminals():
    # Occupation generator and the actual two physical lead currents.
    def f(e): return 1/(1+math.exp(e))
    a = math.log(3)
    for energy in (-3.,-1.,0.,1.,3.):
        target,fl,fr = f(energy),f(energy-a),f(energy+a)
        gl = (target-fr)/(fl-fr)
        gr = 1-gl
        assert 0 < gl < 1
        assert abs(gl*fl+gr*fr-target)<1e-13
        assert abs(gl*(1-fl)+gr*(1-fr)-(1-target))<1e-13
        il,ir = gl*(fl-target), gr*(fr-target)
        assert abs(il+ir)<1e-13 and il>0
        if energy==0:
            assert abs(il-.125)<1e-14
    return r(1.602176634e-19*(2*math.pi*RATE)/8*1e12)


def calculate():
    x = BARE/RATE
    xc = ((BARE-BARE_ERR)/(RATE+RATE_ERR),(BARE+BARE_ERR)/(RATE-RATE_ERR))
    radius = max((u[2]-v[2])/(u[3]+v[3]) for u in DRIVE for v in DRIVE)
    assert abs(1/(1-2j*x)-(1/(1-1j*x))/(2-1/(1-1j*x)))<1e-12
    return {"source_member_sha256":{p:h for _,p,h in SOURCES},
            "fig5b_ten_drive_rows":{"constant_shift_minimum_common_width_multiplier":r(radius),
            "two_width_intersection_lower_upper_rad_per_s":common_interval(2,2,1),
            "one_width_intersection_lower_upper_x2_in_1e_minus19_m2":common_interval(0,1,1e19),
            "two_width_intersection_lower_upper_x2_in_1e_minus19_m2":common_interval(0,2,1e19)},
            "fig4bc_gate_V":.764,"ratio_bare_to_electronic_rate":r(x),
            "one_width_rectangular_loss_to_storage_ratio":list(map(r,xc)),
            "conditional_phase_degrees":r(math.degrees(math.atan(x))),
            "at_bare_frequency":ac(x),"at_double_bare_frequency":ac(2*x),
            "two_real_hidden_leads_center_directional_current_pA_at_tabulated_central_rate":hidden_terminals()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--verify-archives",type=Path,help="Directory of the publisher's two RAR files, named as in SOURCES")
    args=parser.parse_args()
    if args.verify_archives:
        source_audit(args.verify_archives)
    raw=(json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_bytes()!=raw: raise SystemExit("independent results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
