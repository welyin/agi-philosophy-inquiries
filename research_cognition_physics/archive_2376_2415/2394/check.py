"""Count the common ancestor sector, and verify actual returned-pair observables."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def dark_port(rho):
    antisymmetric = np.array([0., 1., -1., 0.])/np.sqrt(2)
    return float(antisymmetric @ rho @ antisymmetric)


def reduced_return(pure, first, second):
    # The two retained outputs carry the bits originally held at these sites.
    rest = [i for i in range(9) if i not in (first, second)]
    block = pure.reshape((2,)*9).transpose([first,second]+rest).reshape(4,-1)
    return block @ block.T


def full_state_check():
    accepted = [bits for bits in itertools.product((0,1),repeat=9)
                if sum(bits)==3 and sum(bits[:5])==2]
    assert len(accepted)==40
    pure = np.zeros(2**9)
    for bits in accepted:
        address = sum(bit << (8-i) for i,bit in enumerate(bits))
        pure[address] = 1/np.sqrt(len(accepted))
    answers = {}
    for n in (1,3):
        pair = np.zeros((4,4))
        for i,j in itertools.product(range(n), repeat=2):
            pair += reduced_return(pure,i,5 if i==j else j)/(n*n)
        diag = np.diag(pair)
        answers[n] = (diag[1]+diag[3],diag[3],dark_port(pair),dark_port(np.diag(diag)))
    return answers


def entropy(p):
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    base=json.loads((HERE/cfg["base"]).read_bytes())
    old=json.loads((HERE/cfg["old_successor"]).read_bytes())["successor"]
    exact=full_state_check()
    rows=[]
    for scale in cfg["scales"]:
        nh, nc = scale*cfg["hot_block_per_scale"],scale*cfg["cold_block_per_scale"]
        kh, kc = scale*cfg["hot_units_per_scale"],scale*cfg["cold_units_per_scale"]
        h, c=F(kh,nh),F(kc,nc)
        assert h==F(base["incoming_excitation_probabilities"]["H"])
        assert c==F(base["incoming_excitation_probabilities"]["B"])
        configs=math.comb(nh,kh)*math.comb(nc,kc)
        success=F(configs,math.comb(nh+nc,kh+kc))
        row={"scale":scale,"sector_rate":float(success),"protocols":{}}
        for n in base["local_contact_sizes"]:
            repeat=F(1,n)
            p_second=repeat*c+(1-repeat)*h
            p_both=repeat*h*c+(1-repeat)*h*F(kh-1,nh-1)
            cross_dark=(h+c-2*h*c)/2
            pure_dark=repeat*cross_dark
            diagonal_dark=pure_dark+(1-repeat)*h*(1-h)*F(nh,nh-1)
            iid_dark=pure_dark+(1-repeat)*h*(1-h)
            assert str(p_second)==old[f"X{n}"]["second_output_given_two_authorized_contacts"]["exact"]
            if scale==1:
                assert np.allclose(exact[n],list(map(float,(p_second,p_both,pure_dark,diagonal_dark))))
            row["protocols"][str(n)]={
                "second_excitation":str(p_second),"both_excited":str(p_both),
                "second_excited_if_first_excited":str(p_both/h),
                "antisymmetric_pure_sector":str(pure_dark),"antisymmetric_dephased_sector":str(diagonal_dark),
                "antisymmetric_independent_Gibbs":str(iid_dark),
                "work_payment_probability_all_ancestors":float(success*F(1,512)*p_second)}
        rows.append(row)
    return {"scale_one_exact_sector_rate":str(F(math.comb(5,2)*math.comb(4,1),math.comb(9,3))),
            "large_scale_negative_log_rate_per_scale":round(9*entropy(1/3)-5*entropy(.4)-4*entropy(.25),10),
            "sectors":rows}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    checking=cli.parse_args().check
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if checking or path.exists():
        if path.read_bytes()!=raw:
            raise ValueError("Common ancestor replay differs")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2394",hashlib.sha256(raw).hexdigest()[:12])
