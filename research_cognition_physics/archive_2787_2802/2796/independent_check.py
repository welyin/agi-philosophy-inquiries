"""Integrate each measured free leg after a second boost on the same bounded clock window."""
import argparse
import json
import math
from pathlib import Path

P = Path(__file__).resolve().parent


def boost(v, beta):
    """Passive boost along y; accept arrays in (energy,c*p_x,c*p_y,c*p_z)."""
    gamma = 1/math.sqrt(1-beta**2)
    return (gamma*(v[0]-beta*v[2]),v[1],gamma*(v[2]-beta*v[0]),v[3])


def covector_test(momentum, ray, beta, transform_window):
    p, k = boost(momentum,beta), boost(ray,beta)
    dot = p[0]*k[0]-sum(x*y for x,y in zip(p[1:],k[1:]))
    dt = p[0]/momentum[0] if transform_window else 1.0
    return dt*dot**2/p[0]


def inspect():
    result=json.loads((P.parent/"../archive_2777_2786/2786/results.json").read_text(encoding="utf8"))
    heat=json.loads((P.parent/"2791/results.json").read_text(encoding="utf8"))
    rows=[]
    for trial in result["trials"]:
        gamma=1/math.sqrt(1-trial["com_beta"]**2)
        # In Y the two recorded lab p_y values are unchanged by the original x boost.
        q=trial["cargo_out_Y_E_cpx_cpy"][2]
        ea=trial["cargo_out_Y_E_cpx_cpy"][0]/gamma
        eb=trial["target_out_Y_E_cpx_cpy"][0]/gamma
        kx,ky,kz=(1,1,0,0),(1,0,1,0),(1,0,0,1)
        def window(p_y,k,correct=True):
            x=((ea,q,0,0),(eb,-q,0,0))
            y=((ea,0,q,0),(eb,0,-q,0))
            return sum(weight*sum(covector_test(leg,k,.4,correct) for leg in legs)
                       for weight,legs in ((1-p_y,x),(p_y,y)))
        contrast=window(1,ky)-window(1,kx)
        wrong=window(1,ky,False)-window(1,kx,False)
        assert contrast>0 and abs(wrong-contrast)>.01
        assert abs(window(.5,kx)-window(.5,ky))<1e-10
        for test in (.35,.5,.7,1):
            xy=[window(test,k) for k in (kx,ky,kz)]
            est=(xy[1]-xy[2])/(xy[0]+xy[1]-2*xy[2])
            assert abs(est-test)<1e-11
        # Equally many agreements and disagreements gives a positive anisotropy.
        assert abs(window(.75,ky)-window(.75,kx)-contrast/2)<1e-10
        rows.append({"trial":trial["trial"],"source_contrast":contrast,
                     "wrong_equal_lab_durations":wrong,
                     "upstream_double_difference_lower":contrast*heat["readout_included_history_effect_lower"]})
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=inspect()
    file=P/"independent_results.json"
    if parser.parse_args().write:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        assert json.loads(file.read_text(encoding="utf8"))==data
    print("2796: three lab reconstructions with transported cuts and four independent direction fractions")
