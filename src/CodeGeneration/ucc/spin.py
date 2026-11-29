"""Spin integration of spin-orbital terms (pdaggerq-style lists from commutator_engine.to_strings).

Every label gets a spin, alpha or beta; a term survives for an assignment where every tensor's spin pattern is allowed:
f(p,q) conserves spin; <pq||rs> needs {s_p, s_q} = {s_r, s_s}; t_n(a.., i..) and l_n(i.., a..) carry as many alpha
virtual as alpha occupied labels; the IP vector r_K(a.., i..) of the alpha-hole ion (Ms = -1/2) has one more alpha
occupied than alpha virtual label, the EA vector s_K(a.., i..) of the alpha-particle anion (Ms = +1/2) one more alpha
virtual than alpha occupied label. Each allowed pattern is mapped to its stored block, alpha before beta within every
antisymmetric slot group (sign of the permutation); the opposite-spin integral is stored as <pq||rs>_abab only.
Output terms keep the pdaggerq-style format with spin-suffixed names (t2_abab(...), <p,q||r,s>_abab, f_bb(...)).
"""
import re
from fractions import Fraction

from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS
from src.CodeGeneration.ucc.commutator_engine import parity

FACTOR = re.compile(r'^(?:<(.*)\|\|(.*)>|([a-z]+\d*)\((.*)\))$')


def parse(term):
    """(coef, [(name, labels)]) of one term list."""
    out = []
    for fac in term[1:]:
        m = FACTOR.match(fac)
        if m.group(1) is not None:
            out.append(('g', m.group(1).split(',') + m.group(2).split(',')))
        else:
            out.append((m.group(3), m.group(4).split(',')))
    return Fraction(term[0]), out


def groups(name, n):
    if name == 'f':
        return [(0,), (1,)]
    if name == 'g':
        return [(0, 1), (2, 3)]
    k = int(name[1:])
    if name[0] == 'r':
        return [g for g in (tuple(range(k - 1)), tuple(range(k - 1, 2 * k - 1))) if g]
    if name[0] == 's':
        return [g for g in (tuple(range(k)), tuple(range(k, 2 * k - 1))) if g]
    return [tuple(range(k)), tuple(range(k, 2 * k))]


def allowed(name, spins):
    """Whether a tensor with these label spins is nonzero."""
    if name == 'f':
        return spins[0] == spins[1]
    if name == 'g':
        return sorted(spins[:2]) == sorted(spins[2:])
    k = int(name[1:])
    if name[0] == 't':
        return sorted(spins[:k]) == sorted(spins[k:])
    if name[0] == 'l':
        return sorted(spins[:k]) == sorted(spins[k:])
    if name[0] == 's':                                      # EA s_K of the alpha-particle anion (Ms = +1/2)
        vir, occ = spins[:k], spins[k:]
        return vir.count('a') == occ.count('a') + 1 and vir.count('b') == occ.count('b')
    vir, occ = spins[:k - 1], spins[k - 1:]                 # IP r_K
    return occ.count('a') == vir.count('a') + 1 and occ.count('b') == vir.count('b')


def stored(name, labels, spins):
    """(name with spin suffix, reordered labels, sign) of the stored block."""
    labels, spins, sign = list(labels), list(spins), 1
    if name == 'g':
        pat = ''.join(spins)
        if pat in ('aaaa', 'bbbb', 'abab'):
            return f'g_{pat}', labels, 1
        p, q, r, s = labels
        if pat == 'baba':
            return 'g_abab', [q, p, s, r], 1
        if pat == 'abba':
            return 'g_abab', [p, q, s, r], -1
        if pat == 'baab':
            return 'g_abab', [q, p, r, s], -1
        raise ValueError(pat)
    if name == 'f':
        return f'f_{spins[0] * 2}', labels, 1
    for g in groups(name, len(labels)):
        order = sorted(range(len(g)), key=lambda k: spins[g[k]])
        sign *= parity(order)
        lab = [labels[g[k]] for k in order]
        sp = [spins[g[k]] for k in order]
        for slot, x, s in zip(g, lab, sp):
            labels[slot], spins[slot] = x, s
    return f"{name}_{''.join(spins)}", labels, sign


def integrate(raw_terms, free_spins, merge=False):
    """Spin-blocked terms for the output block whose free labels have spins free_spins {label: 'a'|'b'}.
    merge=True sums the terms that are equal in a closed-shell reference (merge_terms)."""
    out = []
    for term in raw_terms:
        coef, facs = parse(term)
        labs = []
        for _, ix in facs:
            for x in ix:
                if x not in labs and x not in free_spins:
                    labs.append(x)
        # tensors checked as soon as their labels are all assigned
        last = {}
        for t, (_, ix) in enumerate(facs):
            pos = max((labs.index(x) for x in ix if x not in free_spins), default=-1)
            last.setdefault(pos, []).append(t)
        assign = dict(free_spins)

        def rec(k):
            if k == len(labs):
                c, fs = coef, []
                for name, ix in facs:
                    nm, lab, s = stored(name, ix, [assign[x] for x in ix])
                    c *= s
                    fs.append((nm, tuple(lab)))
                out.append((c, fs))
                return
            for s in 'ab':
                assign[labs[k]] = s
                if all(allowed(facs[t][0], [assign[x] for x in facs[t][1]]) for t in last.get(k, [])):
                    rec(k + 1)
            del assign[labs[k]]

        if all(allowed(facs[t][0], [assign[x] for x in facs[t][1]]) for t in last.get(-1, [])):
            rec(0)
    if merge:
        out = merge_terms(out, set(free_spins))
    return [format_term(c, fs) for c, fs in out]


def format_term(coef, factors):
    """pdaggerq-style list of one spin-blocked term."""
    fs = [f'<{lab[0]},{lab[1]}||{lab[2]},{lab[3]}>_{nm[2:]}' if nm.startswith('g_') else f"{nm}({','.join(lab)})"
          for nm, lab in factors]
    return [f'{float(coef):+.17g}'] + fs


# ---- merging of equal spin-blocked terms --------------------------------------------------------------------------
#
# After the spin integration every label is a spatial orbital; the spin lives in the block names only. In a closed-shell
# reference f, g, t_n and l_n equal their spin flips (f_bb = f_aa, g_bbbb = g_aaaa, t2_bbbb = t2_aaaa,
# t2_abab(a,b,i,j) = t2_abab(b,a,j,i), ...); the ion and attachment vectors r_K and s_K carry M_s = -1/2 and +1/2 and
# are never flipped. Each tensor is first written as the representative of its flip pair, then the summed labels are
# renamed canonically (colour refinement over the tensors' slot orbits) and every tensor takes the least form of its
# symmetry group (same-spin antisymmetry, the pair symmetry of g, the symmetry of f, a flip onto the same block).
# Terms with equal keys are equal up to the tracked sign and are summed with exact fractions. A key never identifies
# two different terms; a missed merge only leaves two terms apart.

#: the generator merges the spin-integrated terms (merge_terms) from this many nested commutators on; below it the
#: modules keep the unmerged terms, whose summation order the landed pins were recorded with
MERGE_FROM_BCH = 4
FLIP = str.maketrans('ab', 'ba')
_GROUPS = {}


def _base(name):
    return name.split('_')[0]


def _flips(base):
    return base in ('f', 'g') or base[0] in 'tl'


def _flipped(name, labels):
    """(name, labels, sign) of the stored block of the spin flip of a closed-shell tensor."""
    base, pat = name.split('_')
    return stored(base, labels, list(pat.translate(FLIP)))


def _symmetry(name, n):
    """[(perm, sign)]: the forms labels[perm[k]] of a tensor equal to it times sign (perm acts on slots)."""
    key = (name, n)
    if key in _GROUPS:
        return _GROUPS[key]
    base, pat = name.split('_')
    gens = []
    slot_groups = [(0, 1), (2, 3)] if base == 'g' else [] if base == 'f' else groups(base, n)
    for g in slot_groups:
        for s in 'ab':
            same = [k for k in g if pat[k] == s]
            for x, y in zip(same, same[1:]):
                perm = list(range(n))
                perm[x], perm[y] = y, x
                gens.append((tuple(perm), -1))
    if base == 'g':
        gens.append(((2, 3, 0, 1), 1))
    if base == 'f':
        gens.append(((1, 0), 1))
    if _flips(base):
        probe = [f'#{k}' for k in range(n)]
        nm, lab, sign = _flipped(name, probe)
        if nm == name:
            gens.append((tuple(int(x[1:]) for x in lab), sign))
    elems = {tuple(range(n)): 1}
    todo = list(elems)
    while todo:
        p = todo.pop()
        for g, sg in gens:
            q = tuple(p[g[k]] for k in range(n))
            sq = elems[p] * sg
            if q not in elems:
                elems[q] = sq
                todo.append(q)
            elif elems[q] != sq:
                raise ValueError(f'{name}: inconsistent symmetry signs')
    orbit = list(range(n))
    for p in elems:
        for k in range(n):
            a, b = orbit[k], orbit[p[k]]
            lo = min(a, b)
            orbit = [lo if o in (a, b) else o for o in orbit]
    _GROUPS[key] = (list(elems.items()), orbit)
    return _GROUPS[key]


def _representative(name, labels):
    """The tensor as the representative block of its flip pair: (name, labels, sign)."""
    if not _flips(_base(name)):
        return name, labels, 1
    nm, lab, sign = _flipped(name, list(labels))
    if nm < name:
        return nm, tuple(lab), sign
    return name, labels, 1


def _key(factors, free):
    """(key, sign): canonical form of a spin-blocked term; None when a tensor vanishes by its own symmetry."""
    sign = 1
    facs = []
    for nm, lab in factors:
        nm, lab, s = _representative(nm, lab)
        sign *= s
        facs.append((nm, lab))
    labs = []
    for _, ix in facs:
        for x in ix:
            if x not in labs:
                labs.append(x)
    dummies = [x for x in labs if x not in free]
    col = {x: 0 if x[0] in OCC_LETTERS else 1 for x in dummies}
    fid = {x: f'~{x}' for x in labs if x in free}
    sym = [_symmetry(nm, len(ix)) for nm, ix in facs]
    for _ in range(3):
        sig = {x: [] for x in dummies}
        for (nm, ix), (_, orbit) in zip(facs, sym):
            nb = tuple(sorted(str(col[y]) if y in col else fid[y] for y in ix))
            for k, x in enumerate(ix):
                if x in sig:
                    sig[x].append((nm, orbit[k], nb))
        new_sig = {x: (col[x], tuple(sorted(sig[x]))) for x in dummies}
        uniq = {v: k for k, v in enumerate(sorted(set(new_sig.values())))}
        col = {x: uniq[new_sig[x]] for x in dummies}
    order = sorted(dummies, key=lambda x: (col[x], labs.index(x)))
    new, n_occ, n_vir = {x: x for x in labs if x in free}, 0, 0
    for x in order:
        if x[0] in OCC_LETTERS:
            new[x], n_occ = f'm{n_occ}', n_occ + 1
        else:
            new[x], n_vir = f'e{n_vir}', n_vir + 1
    out = []
    for (nm, ix), (elems, _) in zip(facs, sym):
        lab = [new[x] for x in ix]
        best = None
        for perm, s in elems:
            form = tuple(lab[perm[k]] for k in range(len(lab)))
            if best is None or form < best[0]:
                best = (form, s)
            elif form == best[0] and s != best[1]:
                return None, 0
        out.append((nm, best[0]))
        sign *= best[1]
    out.sort()
    return tuple(out), sign


def merge_terms(terms, free):
    """Sum the spin-blocked terms [(Fraction coef, [(name, labels)])] that are equal in a closed-shell reference;
    drop zeros. The first term of each key gives the position in the output."""
    acc = {}
    for coef, factors in terms:
        key, sign = _key(factors, free)
        if key is None:
            continue
        acc[key] = acc.get(key, 0) + sign * coef
    return [(c, list(key)) for key, c in acc.items() if c != 0]
