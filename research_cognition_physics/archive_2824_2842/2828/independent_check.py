import itertools
import json
import sys
from fractions import Fraction as F
from pathlib import Path


def run():
    third=F(1,3)
    allowed=[]
    for labels in itertools.product(range(-4,5),repeat=3):
        flux=[third+n for n in labels]
        if sum(flux)%3==0:
            allowed.append((3*sum(v*v for v in flux),labels))
    e,labels=min(allowed)
    assert e==2 and sorted(labels)==[-1,0,0]
    # Integer labels outside this finite cube cannot lower the optimum: already
    # one such cell contributes at least 3 (5 - 1/3)^2 in uniform-flux units.
    err=F(1,100)
    lower=3*((1-third-err)**2+2*(third-err)**2)
    assert lower>F(3,2)
    return dict(minimum_product_energy_rational=str(e),
                best_unwrapped_integer_triplets=sum(v==e for v,_ in allowed),
                robust_energy_lower_rational=str(lower),
                unsearched_integer_cells_have_energy_at_least=str(3*(5-third)**2))


if __name__=="__main__":
    val=run()
    f=Path(__file__).resolve().parent/"independent_results.json"
    if "--check" in sys.argv:assert json.loads(f.read_text(encoding="utf8"))==val
    else:f.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")
    print("2828 independent: exact rational integer lifts and magnetic-energy lower bound")
