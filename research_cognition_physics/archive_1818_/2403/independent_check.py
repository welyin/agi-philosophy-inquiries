"""Source reversal, two clocks and two free-probe baselines. All ledgers exact."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


def specimen(b, symmetric_stock):
    m = (symmetric_stock-b)/2
    points = [(1-b,m+b),(-1-b,m),(-b,1-symmetric_stock)]
    def moment(k):
        return sum(mass*x**k for x,mass in points)
    assert moment(0)==1 and moment(1)==0
    def W(R,order):
        # R derivatives of Phi(R)-Phi(-R), outside all three parcels, G=1.
        factors = [-1,1,-2]
        return factors[order]*sum(mass*(1/(R-x)**(order+1)-1/(R+x)**(order+1)) for x,mass in points)
    return points,moment,W


def calc():
    b = F(1,1000)
    cases = {"tuned":(1+2*b*b)/3, "control":F(1,2)}
    rows = {}
    for name, stock in cases.items():
        points,moment,W = specimen(b,stock)
        assert (moment(3)==0)==(name=="tuned")
        apertures = []
        for radius in (3,4,5,30):
            R,H = F(radius),F(1,100)
            clock = W(R,0)
            force = W(R,1)
            tidal_baseline = (W(R+H,1)-W(R-H,1))/(2*H)
            corrected = clock-R*force
            ratio = R*R*tidal_baseline/corrected
            assert ratio>0
            if name=="tuned":
                prod=F(1)
                for x,_ in points:
                    prod*=R**2-x**2
                assert clock==-2*moment(5)/prod
                log_slope = sum(2*R/(R*R-x*x) for x,_ in points)
                assert force==-clock*log_slope
            # Uniform frame acceleration contributes an arbitrary term B R.
            residual = F(3,8)
            tagged_clock = clock+residual*R
            tagged_force = force+residual
            assert tagged_clock-R*tagged_force == corrected
            apertures.append({"R_over_a":radius, "positive_h_over_a":float(H),
                              "W_units_GM_over_a":float(f"{float(clock):.12g}"),
                              "frame_free_clock_minus_R_slope":float(f"{float(corrected):.12g}"),
                              "tidal_to_corrected_clock_ratio":round(float(ratio),10),
                              "infinitesimal_baseline_ratio":round(float(R*R*W(R,2)/corrected),10)})
        rows[name] = {"M3":str(moment(3)),"M5":str(moment(5)),"apertures":apertures}
    assert rows["tuned"]["apertures"][-1]["tidal_to_corrected_clock_ratio"] > 6
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    blob = (json.dumps(calc(),indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if path.exists() or verify:
        assert path.read_bytes()==blob
    else:
        with path.open("xb") as out:
            out.write(blob)
    print("2403 independent",hashlib.sha256(blob).hexdigest()[:12])
