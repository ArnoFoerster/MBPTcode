"""Elements of the Dyson-form UCC matrix from the commutator engine: the attachment (N+1) sector and the orbital pieces.

The Dyson-form matrix lives on the union of the (N+1)- and (N-1)-electron spaces (Tarantelli and Cederbaum, Phys. Rev.
A 45, 2790 (1992)). Its basis is the bare orbital vectors (a+_p Psi ; a_p Psi) of the UCC ground state Psi and the UCC
satellites of both sectors; every transformed operator is truncated at M nested commutators,
Obar_M = sum_{m <= M} ad_sigma^m(O) / m!. The elements, in the superoperator form (connected at any M), are

    gamma_pq   = <0| {a+_p a_q}bar |0>                 (normal ordered: the correlation part gamma - gamma_HF),
    S+_p,nu    = <nu| (a+_p)bar |0>,     S-_p,mu = <mu| (a_p)bar |0>       (orbital-satellite overlaps),
    U+_p,nu    = <nu| [H, a+_p]bar |0>,  U-_p,mu = -<mu| [H, a_p]bar |0>   (orbital-satellite couplings),
    C+         = <nu| Hbar_M |nu'> - E_0                                    (attachment satellite block),

with nu the (K)p(K-1)h configurations a+_a.. a_i.. |0> of the anion (K >= 2) and mu the (K)h(K-1)p configurations of
the cation; the cation block -(Hbar_M - E_0) and the ground state are those of the non-Dyson IP equations. Labels are
whole names (i0, a0, ...), classified by their leading letter.
"""
from fractions import Fraction
from math import factorial

from src.CodeGeneration.ucc import commutator_engine as engine
from src.CodeGeneration.ucc.commutator_engine import OCC, VIR, Term
from src.CodeGeneration.ucc.spin import MERGE_FROM_BCH

#: name of the free orbital label of an orbital vector (srow, urow), by space; never a bra or summed label name
ORBITAL_NAME = {OCC: 'k0', VIR: 'c0'}


def ea_ket(Lcls, L):
    """EA trial vector of class Lcls: 1/(L! (L-1)!) s(a.., i..) a1+..aL+ i_{L-1}..i_1."""
    a = [L.new(VIR) for _ in range(Lcls)]
    i = [L.new(OCC) for _ in range(Lcls - 1)]
    c = Fraction(1, factorial(Lcls) * factorial(Lcls - 1))
    return Term(c, [(f's{Lcls}', tuple(a + i))], [(x, True) for x in a] + [(x, False) for x in reversed(i)])


def ea_bra(K, L):
    """EA bra of class K: <0| i1+..i_{K-1}+ a_K..a_1, free labels a0.. / i0..; output axes (a.., i..)."""
    occ = [L.new(OCC, n) for n in engine.free_names(K - 1, OCC)]
    vir = [L.new(VIR, n) for n in engine.free_names(K, VIR)]
    return [(x, True) for x in occ] + [(x, False) for x in reversed(vir)], [L.name[x] for x in vir + occ]


def satellite_bra(sector, K, L):
    """Bra of a satellite of class K: 'ea' the anion (K)p(K-1)h, 'ip' the cation (K)h(K-1)p."""
    return ea_bra(K, L) if sector == 'ea' else engine.ip_bra(K, L)


def commutator_with_h(op, L):
    """[H, op] for a single creation or annihilation operator: (H op)_c - (op H)_c (H even, constants drop)."""
    out = []
    for h in engine.hamiltonian(L):
        out += engine.contract(h, op, L, min_c=1)
        out += [Term(-t.coef, t.tensors, t.ops) for t in engine.contract(op, h, L, min_c=1)]
    return out


def operator_element(bra_ops, O_terms, M, ranks, L, free):
    """<bra| Obar_M |0> for an operator given as normal-ordered Terms, fully contracted (no ket: the reference)."""
    bv = sum(1 for lab, c in bra_ops if L.space[lab] == VIR)
    bo = len(bra_ops) - bv
    finals = {(bv, bo, 0, 0)}
    keep = [engine.reachable(finals, ranks, M - m) for m in range(M + 1)]
    bra = Term(Fraction(1), [], bra_ops)
    A = engine.merge([t for t in O_terms if engine.counts(t, L) in keep[0]], L, free)
    result = []
    for m in range(M + 1):
        if m:
            nxt = []
            for O in A:
                for n in ranks:
                    nxt += engine.contract(O, engine.amplitude('t', n, L), L, min_c=1)
                    nxt += engine.contract(engine.amplitude('l', n, L), O, L, min_c=1)
            A = engine.merge([t for t in nxt if engine.counts(t, L) in keep[m]], L, free)
        w = Fraction(1, factorial(m))
        for O in A:
            if engine.counts(O, L) in finals:
                for y in engine.contract(bra, O, L, full=True):
                    result.append(Term(y.coef * w, y.tensors, ()))
        result = engine.merge(result, L, free)
    return engine.merge(result, L, free)


def attachment_block(K, Lcls, M, ranks):
    """(output labels, terms) of C+ from bra class K to ket class Lcls: <nu_K| Hbar_M |s_Lcls> (E_0 not removed)."""
    L = engine.Labels()
    bra, out = ea_bra(K, L)
    terms = engine.hbar_element(bra, ea_ket(Lcls, L), M, ranks, L, set(L.name))
    return out, engine.to_strings(terms, L, exact=M >= MERGE_FROM_BCH)


def orbital_row(kind, sector, space, K, M, ranks):
    """(output labels (p, satellite axes..), terms) of an overlap row ('srow': <nu| (a+_p)bar |0> or <mu| (a_p)bar |0>)
    or a coupling row ('urow': <nu| [H, a+_p]bar |0> or -<mu| [H, a_p]bar |0>) of the class-K satellites of a sector,
    for an orbital p of one space."""
    L = engine.Labels()
    bra, out = satellite_bra(sector, K, L)
    p = L.new(space, ORBITAL_NAME[space])
    op = Term(Fraction(1), [], [(p, sector == 'ea')])            # a+_p (attachment) or a_p (removal)
    if kind == 'srow':
        O = [op]
    else:
        O = commutator_with_h(op, L)
        if sector == 'ip':
            O = [Term(-t.coef, t.tensors, t.ops) for t in O]
    terms = operator_element(bra, O, M, ranks, L, set(L.name))
    return [ORBITAL_NAME[space]] + out, engine.to_strings(terms, L, exact=M >= MERGE_FROM_BCH)


def density_block(sp, sq, M, ranks):
    """(output labels (p, q), terms) of <0| {a+_p a_q}bar |0> for p in space sp and q in space sq: the string is normal
    ordered, so this is gamma_pq - gamma_HF_pq, the correlation part of the one-particle density."""
    L = engine.Labels()
    names = {OCC: iter(engine.free_names(2, OCC)), VIR: iter(engine.free_names(2, VIR))}
    p = L.new(sp, next(names[sp]))
    q = L.new(sq, next(names[sq]))
    terms = operator_element([], [Term(Fraction(1), [], [(p, True), (q, False)])], M, ranks, L, set(L.name))
    return [L.name[p], L.name[q]], engine.to_strings(terms, L, exact=M >= MERGE_FROM_BCH)
