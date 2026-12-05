"""All sites of the same finite stock after permuting the two calibrated temperatures."""
import itertools
import math
from fractions import Fraction


def analyze_stock(e, phase_error):
    i, f = (1,1,1,1),(0,2,2,0)
    cold,warm = (1024,32,1),(604,302,151)
    rows = (cold,warm,warm,cold)
    size = sum(cold)

    def joint(words):
        mass = Fraction(1)
        for j, row in enumerate(rows):
            available = list(row)
            for t, word in enumerate(words):
                level = word[j]
                mass *= Fraction(available[level],size-t)
                available[level] -= 1
        return mass

    def activity(k, given=()):
        return sum(joint(given+words) for words in itertools.product((i,f),repeat=k))/joint(given)

    pi, pf = joint((i,)),joint((f,))
    assert pf == 256*pi
    # f dominates. Condition on this original symbol at the observed station.
    given = (f,)
    mean = (size-1)*activity(1,given)
    factorial = (size-1)*(size-2)*activity(2,given)
    max_others = sum(min(row[w[j]]-int(w[j]==f[j]) for j,row in enumerate(rows)) for w in (i,f))
    assert max_others == 182
    growth = (1+e)**2
    x = growth-1
    upper = 1 + float(mean)*x + float(factorial)*x*x*(1+x)**(max_others-2)/2
    signed = 2-phase_error-growth*upper
    bound = (float(pf)*signed-float(pi))/(2*math.sqrt(float(pi*pf)))
    assert bound>7

    total_mean = size*activity(1)
    total_variance = size*(size-1)*activity(2)+total_mean-total_mean**2
    at_least_ten = 1-total_variance/(total_variance+(total_mean-9)**2)
    assert at_least_ten > Fraction(4,5)
    return {"initial_i":str(pi),"initial_f":str(pf),"marginal_active_fraction":float(pi+pf),
            "mean_active_in_stock":round(float(total_mean),9),
            "variance_active_in_stock":round(float(total_variance),9),
            "probability_at_least_ten_active_lower":round(float(at_least_ten),9),
            "conditional_mean_other_active_given_f":round(float(mean),9),
            "conditional_second_factorial_moment":round(float(factorial),9),
            "max_other_active_given_f":max_others,
            "each_site_R_certified":round(bound,9)}
