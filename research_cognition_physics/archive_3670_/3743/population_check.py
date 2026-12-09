"""Sharp multiplicative spread with unidentified optical–mechanical pairing and binned data."""
import argparse
from hashlib import sha256
import itertools
import json
from math import expm1, isclose, log
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def verify_book(path, optical, mechanical):
    assert sha256(path.read_bytes()).hexdigest() == optical["workbook_sha256"] == mechanical["workbook_sha256"]
    with ZipFile(path) as z:
        for i, captured in enumerate(optical["FigS1a"] + mechanical["FigS1b"], start=1):
            rows = ElementTree.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).findall(".//{*}row")[1:]
            assert [[float(c.findtext("{*}v")) for c in row[:2]] for row in rows] == captured


def frequencies(sheets, total):
    raw_a, raw_total = sheets
    assert [x for x, _ in raw_a] == [x for x, _ in raw_total]
    edges = [x for x, _ in raw_a]
    step = (edges[-1] - edges[0]) / (len(edges) - 1)
    assert max(abs(b-a-step) for a, b in zip(edges, edges[1:])) < 2e-10
    edges.append(edges[-1] + step)
    result = {"A": [], "B": []}
    for i, ((_, a), (_, ab)) in enumerate(zip(raw_a, raw_total)):
        na, both = round(a*total), round(ab*total)
        assert abs(a*total-na) < 1e-8 and abs(ab*total-both) < 1e-8 and 0 <= na <= both
        interval = (log(edges[i]), log(edges[i+1]))
        result["A"].extend([interval] * na)
        result["B"].extend([interval] * (both - na))
    return result


def alignment_span(pairs):
    lower = max(x[0] + y[0] for x, y in pairs)
    upper = min(x[1] + y[1] for x, y in pairs)
    return max(lower-upper, 0.)


def maximum_subset(xs, ys, width):
    # A feasible band starts no later than the largest allowed lower edge.
    starts = {a + b - width for a, _ in set(xs) for b, _ in set(ys)}
    reverse = list(reversed(ys))
    best = 0
    eps = 3e-14
    for start in starts:
        i = j = count = 0
        while i < len(xs) and j < len(reverse):
            x, y = xs[i], reverse[j]
            if x[1] + y[1] < start - eps:
                i += 1
            elif x[0] + y[0] > start + width + eps:
                j += 1
            else:
                count += 1
                i += 1
                j += 1
        best = max(best, count)
    return best


def evaluate():
    optical = read("population_inputs.json")
    mechanical = read(optical["mechanical_histograms"])
    total = mechanical["total_devices"]
    opt = frequencies(optical["FigS1a"], total)
    mech = frequencies(mechanical["FigS1b"], total)
    low, high = mechanical["normal_atomic_weight_interval"]
    mass_span = log(high/low) / 2
    result = {}
    for arm, expected in zip("AB", [mechanical["sample_A"], total-mechanical["sample_A"]]):
        assert len(mech[arm]) == len(opt[arm]) == expected
        pairs = list(zip(opt[arm], reversed(mech[arm])))
        span = alignment_span(pairs)
        midspan = max((sum(x)+sum(y))/2 for x, y in pairs) - min((sum(x)+sum(y))/2 for x, y in pairs)
        remaining = max(span - mass_span, 0.)
        result[arm] = dict(pairs=expected, max_subset_at_natural_mass_span=maximum_subset(opt[arm], mech[arm], mass_span),
                           min_product_log_span=span,
                           min_product_max_to_min_minus_one=expm1(span),
                           bin_midpoint_only_log_span=midspan,
                           min_other_log_span_after_normal_mass=remaining,
                           min_other_max_to_min_minus_one=expm1(remaining),
                           min_one_device_abs_log_error_with_best_constant=remaining/2)
    a = [(0, .1), (.1, .3), (.6, .62), (.82, 1.)]
    b = [(-.7, -.4), (-.3, -.2), (0, .1), (.2, .8)]
    minimum = min(alignment_span(list(zip(a, perm))) for perm in itertools.permutations(b))
    assert isclose(minimum, alignment_span(list(zip(a, reversed(b)))), abs_tol=1e-14)
    for width in (0., .06, .13):
        brute = max(n for n in range(1, len(a)+1)
                    if any(alignment_span(list(zip(x, p))) <= width + 1e-14
                           for x in itertools.combinations(a, n) for p in itertools.permutations(b, n)))
        assert brute == maximum_subset(a, b, width)
    return {"natural_mass_log_span_allowance": mass_span, "chips": result}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    else:
        assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-xlsx", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.source_xlsx:
        data = read("population_inputs.json")
        verify_book(args.source_xlsx, data, read(data["mechanical_histograms"]))
    result = evaluate()
    if args.check:
        verify(result, read("population_results.json"))
        print("3743 binned optical and mechanical marginal span verified")
    else:
        print(json.dumps(result, indent=2))
