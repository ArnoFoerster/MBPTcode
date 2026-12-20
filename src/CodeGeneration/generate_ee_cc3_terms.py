"""Codegen script (run once, output committed): term lists of the density-fitted closed-shell EE-CC3 kernels.

CC3 Jacobian A = d Omega / d t of the CC3 equations (Christiansen, Koch, Jorgensen, CPL 244, 75 (1995); Koch et al.,
JCP 106, 1808 (1997)), acting on R = R1 + R2 + R3:
    rows 1, 2:  <mu_1,2| [Hbar, R] |0>,                    Hbar = e^{-T} H e^{T}, T = T1 + T2 + T3,
    row 3:      <mu_3| [H^, R2] + [[H^, R1], T2] + [F, R3] |0>,   H^ = e^{-T1} H e^{T1}.
The commutator form holds at any amplitudes, so the same terms give the CC3 Jacobian at CC2, CCSD or CC3 T. The
triples-triples block [F, R3] is the orbital-energy difference for canonical orbitals and is applied at runtime.
CC2 (Christiansen, Koch, Jorgensen, CPL 243, 409 (1995)): Omega_2 = <mu_2| H^ + [F, T2] |0>; Jacobian row 1 as above
at T3 = 0, row 2 <mu_2| [H^, R1] + [F, R2] |0>.

Spin blocks: rows aa, aaaa, abab, aaaaaa, aabaab (axes a, b, c, i, j, k); trial vectors in every Ms = 0 block
(r1_aa, r1_bb; r2_aaaa, r2_abab, r2_bbbb; r3_aaaaaa, r3_aabaab, r3_abbabb, r3_bbbbbb), so one list serves singlets
(spin-flip even) and triplets (odd). Left (transpose) action, (L A)_nu = <L| [Hbar, tau_nu] |0> with L = L1 + L2 in
pdaggerq's (occ.., vir..) storage and the column determinant tau_nu = e1(a,i), e2(b,a,i,j), e3(c,b,a,i,j,k) (the
adjoints of the bras).

Batched triples (cc3/generated/ee_cc3_triples_terms.py): term lists, with the bare f and v, of every block that
touches the triples, for cc3/triples.py to evaluate per occupied batch on a DF Hamiltonian that is T1-dressed
or differentiated along R1 (the dressing of H^ and [H^, R1] enters only through its integrals):
    W  = <mu_3| [H, X2] |0>             (aaaaaa, aabaab)     triples from doubles,
    B1 = <mu_1| [H, X3] |0>, B2 = <mu_2| [H, X3] |0>          singles / doubles from triples,
    L1 = <L1| [H, tau_3] |0>, L2 = <L2| [H, tau_3] |0>        left triples from singles / doubles.
Occupied permutation operators are expanded into relabelled terms, virtual ones kept as output antisymmetrizers
(P(a,b) X = X - X with the a, b output axes swapped); coefficients are exact rationals.

DF singles + doubles (ccsd/generated/ee_cc_sd_terms.py), the same way with T1 in the integrals and T2 explicit,
Hbar_2 = e^{-T2} H e^{T2}:
    GS[k]     = <mu_k| Hbar_2 |0>          (CCSD residual; E = <0| Hbar_2 |0>),
    R[(k,l)]  = <mu_k| [Hbar_2, R_l] |0>   (CC3 rows 1, 2 without T3 = EOM-CCSD form),
    L[(k,l)]  = <L_k| [Hbar_2, tau_l] |0>  (left action, output column rank l),
    CC2: row 2 is <mu_2| [H^, R1] |0> + D2 R2 (CC2R21; left CC2L21 = <L2| [H^, tau_1] |0>),
         Omega_2 = <mu_2|H^|0> + D2 T2.

Run (needs pdaggerq): python -m src.CodeGeneration.generate_ee_cc3_terms [triples] [sd]   (from the repository root)
"""
import os
import re
import sys

from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS, exact_coefficient, pq_helper

CC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'SingleReference', 'CC')
HEADER = ("# GENERATED CODE -- do not edit by hand.\n"
          "# Produced by src/CodeGeneration/generate_ee_cc3_terms.py; see that\n"
          "# module's docstring for the equations/conventions.\n")
T3_SHAPE = '(nv,nv,nv,no,no,no)'
E3_BRA = ['e3(i,j,k,c,b,a)']
ROWS = {
    1: {'aa': (['e1(i,a)'], {'i': 'a', 'a': 'a'}, ['a', 'i'], '(nv,no)')},
    2: {'aaaa': (['e2(i,j,b,a)'], {'i': 'a', 'j': 'a', 'a': 'a', 'b': 'a'}, ['a', 'b', 'i', 'j'], '(nv,nv,no,no)'),
        'abab': (['e2(i,j,b,a)'], {'i': 'a', 'j': 'b', 'a': 'a', 'b': 'b'}, ['a', 'b', 'i', 'j'], '(nv,nv,no,no)')},
    3: {'aaaaaa': (E3_BRA, {'i': 'a', 'j': 'a', 'k': 'a', 'a': 'a', 'b': 'a', 'c': 'a'},
                   ['a', 'b', 'c', 'i', 'j', 'k'], T3_SHAPE),
        'aabaab': (E3_BRA, {'i': 'a', 'j': 'a', 'k': 'b', 'a': 'a', 'b': 'a', 'c': 'b'},
                   ['a', 'b', 'c', 'i', 'j', 'k'], T3_SHAPE)},
}
# column determinants: the adjoints of the bras (e_n(p.., q..) = p^+.. q_n..q_1), so e2(a,b,i,j) would carry a sign
KET = {1: 'e1(a,i)', 2: 'e2(b,a,i,j)', 3: 'e3(c,b,a,i,j,k)'}


def _bare_terms(left, target, labels):
    """<left| [f + v, target] |0> (target an operator name or a ket determinant), spin-blocked."""
    pq = pq_helper('fermi')
    pq.set_left_operators([left])
    for h in ('f', 'v'):
        pq.add_operator_product(1.0, [h, target])
        pq.add_operator_product(-1.0, [target, h])
    pq.simplify()
    return pq.strings(spin_labels=labels)


def _parse_factor(fac):
    m = re.match(r'^<(\w),(\w)\|\|(\w),(\w)>_([ab]{4})$', fac)
    if m:
        return ('g', m.group(5), tuple(m.group(1, 2, 3, 4)))
    m = re.match(r'^(f|[rlt]\d)_([ab]+)\((.*)\)$', fac)
    if not m:
        raise ValueError(f'unparsed factor {fac!r}')
    kind = 'f' if m.group(1) == 'f' else m.group(1)
    return (kind, m.group(2), tuple(m.group(3).split(',')))


def expand_term(term):
    """(coef, factors, virtual_perms) terms of one pdaggerq term: permutation operators on occupied labels are expanded
    by relabelling, those on two virtual labels are kept and applied to the evaluated term as antisymmetrizers."""
    coef = exact_coefficient(term[0])
    perms = [tuple(f[2:-1].split(',')) for f in term[1:] if f.startswith('P(')]
    factors = [_parse_factor(f) for f in term[1:] if not f.startswith('P(')]
    out = [(coef, factors)]
    for p, q in perms:
        if p in OCC_LETTERS:
            swap = {p: q, q: p}
            out += [(-c, [(k, b, tuple(swap.get(x, x) for x in lab)) for k, b, lab in fs]) for c, fs in out]
    vperms = tuple((p, q) for p, q in perms if p not in OCC_LETTERS)
    return [(c, fs, vperms) for c, fs in out]


def triples_terms():
    """Expanded term lists of the batched triples kernels (see the module docstring)."""
    kinds = {'W': (ROWS[3], lambda bra: (bra, 'r2')),
             'B1': ({'aa': ROWS[1]['aa']}, lambda bra: (bra, 'r3')),
             'B2': (ROWS[2], lambda bra: (bra, 'r3')),
             'L1': (ROWS[3], lambda bra: (['l1'], KET[3])),
             'L2': (ROWS[3], lambda bra: (['l2'], KET[3]))}
    out = {}
    for kind, (rows, which) in kinds.items():
        out[kind] = {}
        for spin, (bra, labels, out_idx, _) in rows.items():
            left, target = which(bra)
            terms = [t for raw in _bare_terms(left, target, labels) for t in expand_term(raw)]
            out[kind][spin] = dict(out=tuple(out_idx), terms=terms)
            print(f'{kind} {spin}: {len(terms)} expanded terms', flush=True)
    return out


def _expanded(left, targets, amps, labels):
    pq = pq_helper('fermi')
    pq.set_left_operators([left])
    for coef, tg in targets:
        pq.add_st_operator(coef, tg, list(amps))
    pq.simplify()
    return [t for raw in pq.strings(spin_labels=labels) for t in expand_term(raw)]


def _comm(h_op, x):
    return [(1.0, [h_op, x]), (-1.0, [x, h_op])]


def sd_terms():
    """Expanded term lists of the DF singles + doubles blocks (see the module docstring)."""
    hv = [(1.0, ['f']), (1.0, ['v'])]
    both = lambda x: _comm('f', x) + _comm('v', x)
    out = {'GS': {}, 'R': {}, 'L': {}, 'CC2R21': {}, 'CC2L21': {}}
    pq = pq_helper('fermi')
    for h in ('f', 'v'):
        pq.add_st_operator(1.0, [h], ['t2'])
    pq.simplify()
    out['E'] = dict(out=(), terms=[t for raw in pq.strings(spin_labels={}) for t in expand_term(raw)])
    for k in (1, 2):
        for spin, (bra, labels, out_idx, _) in ROWS[k].items():
            out['GS'][(k, spin)] = dict(out=tuple(out_idx), terms=_expanded(bra, hv, ['t2'], labels))
            for l in (1, 2):
                out['R'][(k, l, spin)] = dict(out=tuple(out_idx), terms=_expanded(bra, both(f'r{l}'), ['t2'], labels))
            if k == 2:
                out['CC2R21'][spin] = dict(out=tuple(out_idx), terms=_expanded(bra, both('r1'), [], labels))
    for l in (1, 2):
        for spin, (_, labels, out_idx, _) in ROWS[l].items():
            for k in (1, 2):
                out['L'][(k, l, spin)] = dict(out=tuple(out_idx), terms=_expanded([f'l{k}'], both(KET[l]), ['t2'],
                                                                                  labels))
            if l == 1:
                out['CC2L21'][spin] = dict(out=tuple(out_idx), terms=_expanded(['l2'], both(KET[1]), [], labels))
    for kind, d in out.items():
        if kind != 'E':
            print(kind, {key: len(v['terms']) for key, v in d.items()}, flush=True)
    return out


def sd_source():
    return HEADER + "TERMS = " + repr(sd_terms()) + "\n"


def triples_source():
    return (HEADER + "# TERMS[kind][spin] = {'out': output labels, 'terms': [(coef, [(kind, block, labels), ...]), "
            "...]}\n" + "TERMS = " + repr(triples_terms()) + "\n")


def write(name, source):
    path = os.path.join(CC_DIR, name)
    with open(path, 'w') as fh:
        fh.write(source)
    print(f'wrote {path}')


if __name__ == '__main__':
    what = sys.argv[1:] or ['triples', 'sd']
    if 'triples' in what:
        write(os.path.join('cc3', 'generated', 'ee_cc3_triples_terms.py'), triples_source())
    if 'sd' in what:
        write(os.path.join('ccsd', 'generated', 'ee_cc_sd_terms.py'), sd_source())
