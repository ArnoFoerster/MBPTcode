"""The CCSD rows of a DF space (dfbase.space.DFSpace) from the pdaggerq term lists (ccsd.generated.ee_cc_sd_terms,
evaluated by dfbase.hamiltonian): the oracle the RI-CCSD kernel (ccsd/kernel.py) is checked against in
tests/test_ccsd_kernel.py. Not production: the space's rows run on the kernel."""
from src.SingleReference.CC.ccsd.model import TERMS


def ground_rows(d):
    """(r1, r2_abab) of the CCSD ground-state residual at the space's amplitudes."""
    return (d.evaluate(TERMS['GS'][(1, 'aa')], d.hd, d.t2), d.evaluate(TERMS['GS'][(2, 'abab')], d.hd, d.t2))


def energy(d):
    """<0|e^{-T} H e^{T}|0> with the reference energy."""
    return float(d.evaluate(TERMS['E'], d.hd, d.t2))


def right_sd(d, r1, r2, s=None):
    """CCSD-form rows (y1, [y2 aaaa, y2 abab]) on (r1, r2) at parity s (the space's by default)."""
    v = dict(d.t2, **d.right_vectors(r1, r2, s))
    y1 = sum(d.evaluate(TERMS['R'][k], d.hd, v) for k in [(1, 1, 'aa'), (1, 2, 'aa')])
    y2 = [sum(d.evaluate(TERMS['R'][(2, n, spin)], d.hd, v) for n in (1, 2)) for spin in ('aaaa', 'abab')]
    return y1, y2


def left_sd(d, l1, l2):
    """Left action of the same rows: columns (singles, (doubles aaaa, abab)) of L A at the space's parity."""
    v = dict(d.t2, **d.left_vectors(l1, l2))
    y1 = sum(d.evaluate(TERMS['L'][k], d.hd, v) for k in [(1, 1, 'aa'), (2, 1, 'aa')])
    y2 = [sum(d.evaluate(TERMS['L'][(n, 2, spin)], d.hd, v) for n in (1, 2)) for spin in ('aaaa', 'abab')]
    return y1, y2
