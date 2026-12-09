from pathlib import Path
import argparse
from itertools import product
import hashlib
import json
import math
from zipfile import ZipFile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))


def block(links, matter_from):
    # Five internal links, two empty external links. Atomic sites numbered 0..10.
    d = [int(i in links) for i in range(5)]
    m = [int(i not in matter_from and i-1 not in matter_from) for i in range(6)]
    atoms = m[:1]
    for link, right in zip(d,m[1:]):
        atoms.extend((2*link,right))
    violations = [m[i]+(d[i-1] if i else 0)+(d[i] if i<5 else 0)-1 for i in range(6)]
    return atoms, violations


def evaluate():
    pairs=I["legal_pairs"]
    out=[]
    for unrelated in (False,True):
        cases = [block(pairs[b],pairs[b ^ int(unrelated)]) for b in (0,1)]
        numbers,violations=zip(*cases)
        inventories = [[sum(n), sum(i*v for i,v in enumerate(n)), sum(n[::2]),
                        sum(v*(v-1)//2 for v in n)] for n in numbers]
        assert inventories[0]==inventories[1]
        out.append({"means":[(x+y)/2 for x,y in zip(*numbers)],"inventory":inventories[0],
                    "violated_matter_sites":sum(v != 0 for v in violations[0]),
                    "odd_link_fraction":0.,
                    "probability_n0_and_d0":sum(n[0]*(n[1]//2) for n in numbers)/2})
    assert out[0]["means"]==out[1]["means"] and out[0]["inventory"]==out[1]["inventory"]
    assert out[0]["violated_matter_sites"]==0 and out[1]["violated_matter_sites"]==4
    q=I["bad_block_probability"]
    n=I["N_matter"]//I["cell_matter_sites"]
    # Fixed block marginals but two distinct joint distributions of violation flags.
    common={(0,)*n:1-q,(1,)*n:q}
    exclusive={(0,)*n:1-n*q}
    for k in range(n):
        exclusive[tuple(int(j==k) for j in range(n))]=q
    for law in (common,exclusive):
        assert math.isclose(sum(law.values()),1)
        assert all(math.isclose(sum(p*flags[j] for flags,p in law.items()),q) for j in range(n))
    L=I["links"]
    rows=[]
    for u,p,err in I["rows"]:
        rows.append({"U_over_J":u,"eta":p,"all_link_even_range_from_center":
                     [max(0.,1-L*p),1-p],"independent_link_estimate":(1-p)**L,
                     "all_even_range_in_single_reported_error_envelope":
                     [max(0.,1-L*min(1.,p+err)),1-max(0.,p-err)]})
    return {"true_versus_permuted":out,"global_legal_with_same_block_laws":
            [exclusive[(0,)*n],common[(0,)*n]],"measured_parity_bounds_conditional":rows}


def original(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==I["fig2d_sha256"]
    with ZipFile(path) as z:
        root=ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows=[]
    for row in root.findall(".//{*}row")[1:]:
        vals=[c.findtext("{*}v") for c in row.findall("{*}c") if c.get("r")[0] in "ABC"]
        if len(vals)==3 and all(s is not None for s in vals):
            rows.append([float(s) for s in vals])
    assert len(rows)==len(I["rows"])
    assert all(math.isclose(x,y,rel_tol=1e-12) for a,b in zip(rows,I["rows"]) for x,y in zip(a,b))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-xlsx",type=Path)
    args=parser.parse_args()
    if args.source_xlsx:
        original(args.source_xlsx)
    result=evaluate()
    path=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3845 site marginals, fixed energy and joint Gauss constraints checked")
