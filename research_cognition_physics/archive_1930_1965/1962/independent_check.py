"""Four local stop settings on the actual heated relation and an unheated phase reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0,1],[1,0]])
Z=np.diag([1,-1])


def material_pair(prob, coherence):
    # Both relative word conventions may be reversed together, a local relabelling.
    embed=np.eye(4)[:,[0,3]]
    rho=np.array([[prob,coherence],[coherence.conjugate(),1-prob]])
    assert np.linalg.eigvalsh(rho).min()>-1e-10
    return embed @ rho @ embed.T


def readhead(block, eta):
    out=np.eye(4)
    out[1:3,1:3]=eta*block
    return out


def calculate():
    old=json.loads((HERE.parent/"1960"/"results.json").read_bytes())
    areas=json.loads((HERE.parent/"../archive_1818_1854/1828"/"inputs.json").read_bytes())["survey_vertices"]
    ly,lz=areas[2][1],areas[3][2]
    assert (ly,lz)==(3,4)
    a=.25
    ref=material_pair(a,-1j*math.sqrt(a*(1-a)))
    eta=.94
    shift=.4
    cos=2/math.sqrt(5)
    sin=1/math.sqrt(5)
    pairs=[(Z,cos*Z+sin*X),(Z,cos*Z-sin*X),(X,cos*Z+sin*X),(X,cos*Z-sin*X)]
    output={}
    for name in ("D_real_positive","D_real_negative","D_then_which_relation_page"):
        row=old["cases"][name]
        b=row["left_relative_occupation"]
        v=row["negativity_of_new_across_face_pair"]
        # For these original real z preparations both coherences have the same known phase.
        hot=material_pair(b,-1j*v)
        state=np.kron(hot,ref).reshape((2,)*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
        joint=np.diag([0,1,1,0])
        prob=np.trace(state @ np.kron(joint,joint)).real
        assert abs(prob-(b*(1-a)+(1-b)*a))<1e-10
        corr=[]
        mean_areas=[]
        for aa,bb in pairs:
            aa,bb=readhead(aa,eta),readhead(bb,eta)
            term=np.trace(state @ np.kron(aa,bb)).real
            areas_op=0
            for polarity in (-1,1):
                areas_op=areas_op+np.kron(ly*np.eye(4)+polarity*shift*aa,
                                          lz*np.eye(4)+polarity*shift*bb)/4
            mean=np.trace(state @ areas_op).real
            assert abs(2*(mean-ly*lz/2)/shift**2-term)<1e-10
            corr.append(term)
            mean_areas.append(round(mean,10))
        signed=sum(corr[:3])-corr[3]
        t=2*v*math.sqrt(a*(1-a))/prob
        assert abs(signed-(2*(1-prob)+2*prob*eta**2*(cos+t*sin)))<1e-10
        output[name]={"eligible_probability":round(prob,10),"sector_transverse_correlation":round(t,10),
            "polarity_averaged_four_areas":mean_areas, "all_trials_CHSH":round(signed,10)}
    u,v=(ly+shift)**2,(lz+shift)**2
    minimum=(ly-shift)*(lz-shift)/2
    eps=1e-4
    area_error=(4*(u+v)*eps+9*eps**2)/(16*minimum)
    systematic=8*area_error/shift**2
    # Four independent bounded settings; range in normalized area units, sign included.
    width=((ly+shift)*(lz+shift)-(ly-shift)*(lz-shift))/shift**2
    shots=math.ceil(2*width**2*math.log(40)/.035**2)
    assert output["D_real_positive"]["all_trials_CHSH"]-systematic-.035>2
    return {"mechanical_polarity_error_each_accepted":(1-eta)/2,
            "common_stop_shift":shift,"per_squared_distance_error_contract":eps,
            "CHSH_survey_error_upper":round(systematic,10),"trials_per_setting_for_95pct_error_0p035":shots,
            "rates_per_two_ready_pairs":output}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=calculate()
    wire=json.dumps(data,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_bytes())==data
    else:
        target.write_text(wire,encoding="utf8")
    print("1962 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
