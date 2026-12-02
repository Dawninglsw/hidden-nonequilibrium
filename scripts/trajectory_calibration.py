"""False positives of the original three-frame test on one reversible trajectory."""
from fractions import Fraction
from itertools import product
from math import comb, fsum

import numpy as np


# Between adjacent exposures, a uniform reset survives with probability 3/8.
# The resulting five iid modulo-five increments have these exact dyadic masses.
STEP = np.array([1/2, 1/8, 1/8, 1/8, 1/8])


def randomized_rule(active):
    """Conditional 5% left-tail test at a given number of active triples."""
    remaining = 2**active
    for same in range(active + 1):
        mass = 20 * comb(active, same)
        if remaining <= mass:
            return same, Fraction(remaining, mass)
        remaining -= mass


def window_mark(left, right):
    if left in (2, 3) and right in (2, 3):
        # Scores relative to the midpoint are -left and right.
        return 1, int(left != right)
    return 0, 0


def joint_counts(n, cap):
    """Exact recurrence (floating evaluation), discarding active counts >cap."""
    law = np.zeros((5,5,5,cap+1,cap+1))
    law[:,:,:,0,0] = STEP[:,None,None] * STEP[None,:,None] * STEP[None,None,:]
    for _ in range(n):
        out = np.zeros_like(law)
        for j in range(5):
            masked = [(z-j)%5 for z in (0,1,4)]
            for k in range(5):
                prefix = law[:,j,k]
                all_prefixes = prefix.sum(axis=0)
                inactive = prefix[masked].sum(axis=0)
                for ell, weight in enumerate(STEP):
                    dest = out[j,k,ell]
                    right = (k+ell)%5
                    if right not in (2,3):
                        dest[:] = all_prefixes * weight
                        continue
                    dest[:] = inactive
                    dest[1:,:] += prefix[(right-j)%5,:-1,:]
                    dest[1:,1:] += prefix[(5-right-j)%5,:-1,:-1]
                    dest *= weight
        law = out
    return law.sum(axis=(0,1,2))


def reject_mass(counts):
    contributions = []
    for active, row in enumerate(counts):
        cutoff, tie = randomized_rule(active)
        contributions.extend(row[:cutoff])
        contributions.append(row[cutoff] * float(tie))
    return fsum(contributions)


def enumerate_short(n):
    """Independent direct-state enumeration on a short trajectory."""
    law = np.zeros((n+1, n+1))
    for increments in product(range(5), repeat=n+3):
        x = [0]
        for z in increments:
            x.append((x[-1]+z)%5)
        active = same = 0
        for i in range(n):
            left = (x[i]-x[i+2])%5
            right = (x[i+4]-x[i+2])%5
            if left in (2,3) and right in (2,3):
                active += 1
                same += (left == right)
        law[active, same] += np.prod(STEP[list(increments)])
    return law


def signed_covariances():
    """Exact small enumeration of all overlap covariances of the signed mark."""
    def sign(block):
        active, same = window_mark(sum(block[:2])%5, sum(block[2:])%5)
        return 2*same-active
    moments = []
    for lag in range(4):
        total = 0
        for z in product(range(5), repeat=4+lag):
            total += 4**z.count(0) * sign(z[:4]) * sign(z[lag:])
        moments.append(Fraction(total,8**(4+lag)))
    return moments


if __name__ == '__main__':
    assert np.array_equal(enumerate_short(3), joint_counts(3,3))
    cov = signed_covariances()
    print("Exact overlapping signed covariances at lags 0,1,2,3:", cov)
    print("333-window variance ratio:",
          1 + 2*sum((333-j)*c for j,c in enumerate(cov) if j)/(333*cov[0]))
    for cap in (65,80):
        counts = joint_counts(333,cap)
        mass = fsum(counts.ravel())
        reject = reject_mass(counts)
        margin = 1e-9
        low, high = reject - margin, reject + max(0, 1-mass) + margin
        print(f"cap {cap} retained {mass:.11f}, rejection in [{low:.11f}, {high:.11f}]")
        assert low > .05

