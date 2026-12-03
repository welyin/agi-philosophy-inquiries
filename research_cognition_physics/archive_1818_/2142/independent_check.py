"""What happens to a reported height when the horizontal transport window changes?"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent


def evaluate():
    # Nesvizhevsky et al., section 3.1, textual results of three speed preparations.
    v=(4.9,6.5,7.8)
    dv=(0.2,0.2,0.3)
    x=(13.1,12.20,11.90)
    dx=(0.2,0.15,0.25)
    def middle(vs, slow, fast):
        frac=(1/vs[1]-1/vs[2])/(1/vs[0]-1/vs[2])
        assert 0 < frac < 1
        return fast+frac*(slow-fast)
    bounds=[]
    for signs in itertools.product((-1,1), repeat=5):
        vs=[u+s*err for u,err,s in zip(v,dv,signs)]
        bounds.append(middle(vs,x[0]+signs[3]*dx[0],x[2]+signs[4]*dx[2]))
    cfg=json.loads((HERE.parent/'2141'/'inputs.json').read_bytes())
    spectrum=json.loads((HERE.parent/'2141'/'results.json').read_bytes())
    g=cfg['corner_cube_g_m_s2']
    z=spectrum['length_scale_um']*spectrum['root_values'][0]
    omega=7.292115e-5
    # Two reported widths of each group centre; fixed direction, no assumption on the latitude.
    dg=2*omega*(v[2]+2*dv[2]-v[0]+2*dv[0])
    min_g=g-2*omega*(v[2]+2*dv[2])
    max_dz=z*g**(1/3)*min_g**(-4/3)*dg/3
    assert max_dz < 0.0003
    return dict(group_centre_m_per_s=v, fit_intercepts_um=x,
                slow_minus_fast_um=round(x[0]-x[2],6),
                two_width_rectangle_for_slow_minus_fast_um=[
                    round(x[0]-x[2]+s*2*(dx[0]+dx[2]),5) for s in (-1,1)],
                max_coriolis_first_turning_height_change_um_in_centre_model=round(max_dz,8),
                reciprocal_speed_middle_prediction_um=round(middle(v,x[0],x[2]),8),
                one_width_rectangle_for_predicted_middle_um=[round(min(bounds),8),round(max(bounds),8)],
                measured_middle_single_width_um=[round(x[1]-dx[1],6),round(x[1]+dx[1],6)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    out=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert out.read_text(encoding='utf8')==raw
    else:
        out.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
