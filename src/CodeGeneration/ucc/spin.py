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
    return float(term[0]), out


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


def integrate(raw_terms, free_spins):
    """Spin-blocked terms for the output block whose free labels have spins free_spins {label: 'a'|'b'}."""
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
                    fs.append(f'<{lab[0]},{lab[1]}||{lab[2]},{lab[3]}>_{nm[2:]}' if name == 'g'
                              else f"{nm}({','.join(lab)})")
                out.append([f'{c:+.17g}'] + fs)
                return
            for s in 'ab':
                assign[labs[k]] = s
                if all(allowed(facs[t][0], [assign[x] for x in facs[t][1]]) for t in last.get(k, [])):
                    rec(k + 1)
            del assign[labs[k]]

        if all(allowed(facs[t][0], [assign[x] for x in facs[t][1]]) for t in last.get(-1, [])):
            rec(0)
    return out
