"""Connected nested commutators of a normal-ordered Hamiltonian with sigma = T - T^dagger, spin orbitals.

Pure Python (fractions and itertools): the UCC generator (generate.py) derives every equation it writes here.

Operators are sums of terms coef * prod(tensors) * {string}, the string normal-ordered with respect to the Fermi vacuum.
A quasi-creator is a virtual creator or an occupied annihilator, a quasi-annihilator the opposite; a contraction pairs a
quasi-annihilator on the left with a quasi-creator of the same space on the right (delta of the two labels). T_n holds
only quasi-creators and T_n^dagger only quasi-annihilators, so

    [O, T_n]          = (O T_n)_c            contractions from O into T_n, at least one,
    [O, -T_n^dagger]  = (T_n^dagger O)_c     contractions from T_n^dagger into O, at least one,

and ad_sigma(O) = sum_n (O T_n)_c + (T_n^dagger O)_c with no disconnected products to cancel. Hbar_M = sum_m ad^m(H)/m!
with H = E_ref + f_N + v_N. A matrix element <bra| Hbar_M |ket> contracts the ket's string into the operator, then the
bra's into the result, keeping only full contractions. Terms whose quasi-creator/annihilator counts cannot reach the
bra and ket with the commutators left are dropped (exact), equivalent terms are merged by a canonical relabelling.

Output terms are pdaggerq-style lists ['coef', 'g(...)'/'<p,q||r,s>', 't2(...)', ...] (free labels as given, summed
occupied labels m<n>, summed virtual labels e<n>), consumed by
assemble_function (pdaggerq_interface) and hoisted_sigma_codegen.emit_sigma.

The canonical relabelling assumes real orbitals: f_pq = f_qp and <pq||rs> = <rs||pq>. With complex orbitals it would
merge terms that differ.
"""
from fractions import Fraction
from itertools import combinations, permutations
from math import factorial

OCC, VIR = 'o', 'v'


class Term:
    """coef * prod(tensors) * {ops}; tensors: tuple of (name, labels); ops: tuple of (label, is_creator)."""
    __slots__ = ('coef', 'tensors', 'ops')

    def __init__(self, coef, tensors, ops):
        self.coef, self.tensors, self.ops = coef, tuple(tensors), tuple(ops)


class Labels:
    """Label factory: ints with a space; free labels carry names."""

    def __init__(self):
        self.space, self.name, self.n = {}, {}, 0

    def new(self, space, name=None):
        self.n += 1
        self.space[self.n] = space
        if name is not None:
            self.name[self.n] = name
        return self.n


def quasi_creator(lab, is_creator, L):
    return is_creator if L.space[lab] == VIR else not is_creator


def groups_of(name, nslots):
    """Antisymmetric slot groups of a tensor by name."""
    if name == 'g':
        return [(0, 1), (2, 3)]
    if name == 'f':
        return [(0,), (1,)]
    kind, n = name[0], int(name[1:])
    if kind == 't':                        # t_n(a.., i..)
        return [tuple(range(n)), tuple(range(n, 2 * n))]
    if kind == 'l':                        # l_n(i.., a..)
        return [tuple(range(n)), tuple(range(n, 2 * n))]
    if kind == 'r':                        # IP r_L(a_1..a_{L-1}, i_1..i_L)
        return [tuple(range(n - 1)), tuple(range(n - 1, 2 * n - 1))]
    if kind == 's':                        # EA s_L(a_1..a_L, i_1..i_{L-1})
        return [tuple(range(n)), tuple(range(n, 2 * n - 1))]
    raise ValueError(name)


def hamiltonian(L):
    """E_ref + f_N + v_N as Terms (E_ref as the traces f(i,i) - 1/2 <ij||ij>)."""
    terms = []
    i = L.new(OCC)
    terms.append(Term(Fraction(1), [('f', (i, i))], []))
    i, j = L.new(OCC), L.new(OCC)
    terms.append(Term(Fraction(-1, 2), [('g', (i, j, i, j))], []))
    for sp in ((OCC, OCC), (OCC, VIR), (VIR, OCC), (VIR, VIR)):
        p, q = L.new(sp[0]), L.new(sp[1])
        terms.append(Term(Fraction(1), [('f', (p, q))], [(p, True), (q, False)]))
    for sp in ((a, b, c, d) for a in (OCC, VIR) for b in (OCC, VIR) for c in (OCC, VIR) for d in (OCC, VIR)):
        p, q, r, s = (L.new(x) for x in sp)
        terms.append(Term(Fraction(1, 4), [('g', (p, q, r, s))], [(p, True), (q, True), (s, False), (r, False)]))
    return terms


def amplitude(kind, n, L):
    """T_n = (1/n!)^2 t(a.., i..) a1+..an+ in..i1 or T_n^dagger = (1/n!)^2 l(i.., a..) i1+..in+ an..a1."""
    a = [L.new(VIR) for _ in range(n)]
    i = [L.new(OCC) for _ in range(n)]
    c = Fraction(1, factorial(n) ** 2)
    if kind == 't':
        return Term(c, [(f't{n}', tuple(a + i))], [(x, True) for x in a] + [(x, False) for x in reversed(i)])
    return Term(c, [(f'l{n}', tuple(i + a))], [(x, True) for x in i] + [(x, False) for x in reversed(a)])


def parity(perm):
    p, s, seen = list(perm), 1, [False] * len(perm)
    for k in range(len(p)):
        if not seen[k]:
            j, cyc = k, 0
            while not seen[j]:
                seen[j] = True
                j = p[j]
                cyc += 1
            if cyc % 2 == 0:
                s = -s
    return s


def _matchings(cands):
    """All sets of disjoint (x, y) pairs from cands (each x and y used once), including the empty set."""
    out = [[]]

    def rec(start, used_x, used_y, cur):
        for k in range(start, len(cands)):
            x, y = cands[k]
            if x in used_x or y in used_y:
                continue
            nxt = cur + [(x, y)]
            out.append(nxt)
            rec(k + 1, used_x | {x}, used_y | {y}, nxt)

    rec(0, frozenset(), frozenset(), [])
    return out


def contract(left, right, L, min_c=0, full=False):
    """{left}{right} = sum over contraction sets (left quasi-annihilator with right quasi-creator, same space)."""
    ops = list(left.ops) + list(right.ops)
    nl = len(left.ops)
    cands = [(x, y) for x in range(nl) for y in range(nl, len(ops))
             if not quasi_creator(*ops[x], L) and quasi_creator(*ops[y], L)
             and L.space[ops[x][0]] == L.space[ops[y][0]]]
    # right-hand lines in one antisymmetric slot group of one tensor, same space and type, are equivalent: keep the
    # contraction onto the group's first k lines (left lines in increasing order) times n!/(n-k)!
    slot_group = {}
    for t, (nm, ix) in enumerate(right.tensors):
        for g, G in enumerate(groups_of(nm, len(ix))):
            for slot in G:
                slot_group.setdefault(ix[slot], (t, g))
    gid = {y: (slot_group.get(ops[y][0]), L.space[ops[y][0]], ops[y][1]) for y in range(nl, len(ops))
           if ops[y][0] not in L.name and ops[y][0] in slot_group}
    members = {}
    for y, g in gid.items():
        members.setdefault(g, []).append(y)
    out = []
    for m in _matchings(cands):
        if len(m) < min_c:
            continue
        weight = 1
        ok = True
        used_by = {}
        for x, y in m:
            if y in gid:
                used_by.setdefault(gid[y], []).append((x, y))
        for g, prs in used_by.items():
            ys = sorted(y for _, y in prs)
            mem = members[g]
            if ys != mem[:len(ys)] or [x for x, _ in sorted(prs, key=lambda p: p[1])] != sorted(x for x, _ in prs):
                ok = False
                break
            for k in range(len(ys)):
                weight *= len(mem) - k
        if not ok:
            continue
        used = {k for pr in m for k in pr}
        rest = [k for k in range(len(ops)) if k not in used]
        if full and rest:
            continue
        order = [k for pr in m for k in pr] + rest
        sign = parity(order)
        ren = {}
        for x, y in m:
            lx, ly = ops[x][0], ops[y][0]
            if ly in L.name and lx not in L.name:
                ren[lx] = ly                   # keep the free label
            else:
                ren[ly] = lx

        def r(lab):
            while lab in ren:
                lab = ren[lab]
            return lab
        tens = [(nm, tuple(r(x) for x in ix)) for nm, ix in left.tensors + right.tensors]
        rops = [(r(ops[k][0]), ops[k][1]) for k in rest]
        out.append(Term(left.coef * right.coef * sign * weight, tens, rops))
    return out


def counts(term, L):
    """(virtual quasi-creators, occupied quasi-creators, virtual quasi-annihilators, occupied quasi-annihilators)."""
    cv = co = av = ao = 0
    for lab, c in term.ops:
        if L.space[lab] == VIR:
            cv, av = (cv + 1, av) if c else (cv, av + 1)
        else:
            co, ao = (co, ao + 1) if c else (co + 1, ao)
    return cv, co, av, ao


def reachable(finals, ranks, steps):
    """States (cv, co, av, ao) from which a final state is reached by at most `steps` further ad_sigma steps: with
    T_n, c_v <= n virtual and c_o <= n occupied lines of the operator's annihilators are contracted (c_v + c_o >= 1);
    with T_n^dagger likewise its creators."""
    good = set(finals)
    for _ in range(steps):
        new = set()
        for (cv, co, av, ao) in good:
            for n in ranks:
                for c_v in range(n + 1):
                    for c_o in range(n + 1):
                        if c_v + c_o == 0:
                            continue
                        # predecessor under T_n:
                        # (cv', co', av', ao') -> (cv' + n - c_v, co' + n - c_o, av' - c_v, ao' - c_o)
                        p = (cv - n + c_v, co - n + c_o, av + c_v, ao + c_o)
                        if min(p) >= 0 and p[2] >= c_v and p[3] >= c_o:
                            new.add(p)
                        # predecessor under T_n^dagger: -> (cv' - c_v, co' - c_o, av' + n - c_v, ao' + n - c_o)
                        q = (cv + c_v, co + c_o, av - n + c_v, ao - n + c_o)
                        if min(q) >= 0:
                            new.add(q)
        good |= new
    return good


def canonical(term, L, free):
    """(key, sign): the term with summed labels renamed canonically, antisymmetric slots sorted, tensors and the
    string ordered; terms with equal keys are equal up to sign."""
    tens, ops = term.tensors, term.ops
    labs = []
    for _, ix in tens:
        for x in ix:
            if x not in labs:
                labs.append(x)
    for x, _ in ops:
        if x not in labs:
            labs.append(x)
    dummies = [x for x in labs if x not in free]
    # Weisfeiler-Lehman colours of the summed labels from (tensor name, slot group) endpoints, compressed to ints
    fid = {x: -1 - k for k, x in enumerate(sorted((x for x in labs if x in free), key=lambda y: L.name[y]))}
    col = {x: 0 if L.space[x] == OCC else 1 for x in dummies}
    for _ in range(3):
        sig = {x: [] for x in dummies}
        for nm, ix in tens:
            grp = groups_of(nm, len(ix))
            gid = {s: g for g, G in enumerate(grp) for s in G}
            nb = tuple(sorted(col[y] if y in col else fid[y] for y in ix))
            for s, x in enumerate(ix):
                if x in sig:
                    sig[x].append((nm, 0 if nm == 'g' else gid[s], nb))
        for x, c in ops:
            if x in sig:
                sig[x].append(('~op', int(c), ()))
        new_sig = {x: (col[x], tuple(sorted(sig[x]))) for x in dummies}
        uniq = {v: k for k, v in enumerate(sorted(set(new_sig.values())))}
        col = {x: uniq[new_sig[x]] for x in dummies}
    order = sorted(dummies, key=lambda x: (col[x], labs.index(x)))
    new = {x: ('d', L.space[x], k) for k, x in enumerate(order)}
    for x in labs:
        if x in free:
            new[x] = ('f', L.name[x])
    sign = 1
    ct = []
    for nm, ix in tens:
        t, s = _canonical_tensor(nm, [new[x] for x in ix])
        ct.append((nm, t))
        sign *= s
    ct.sort()
    co = [(new[x], c) for x, c in ops]
    perm = sorted(range(len(co)), key=lambda k: (not co[k][1], co[k][0]))
    sign *= parity(perm)
    co = tuple(co[k] for k in perm)
    return (tuple(ct), co), sign


def _canonical_tensor(nm, ix):
    """Sort each antisymmetric slot group (sign), and use the pair symmetry of g and the symmetry of f."""
    if nm == 'f':
        return tuple(sorted(ix)), 1
    s = 1
    out = list(ix)
    for g in groups_of(nm, len(ix)):
        vals = [out[k] for k in g]
        perm = sorted(range(len(vals)), key=lambda k: vals[k])
        s *= parity(perm)
        for k, p in zip(g, perm):
            out[k] = vals[p]
    if nm == 'g' and tuple(out[2:]) < tuple(out[:2]):
        out = out[2:] + out[:2]
    return tuple(out), s


def merge(terms, L, free):
    """Sum terms with equal canonical keys; drop zeros."""
    acc, rep = {}, {}
    for t in terms:
        key, s = canonical(t, L, free)
        acc[key] = acc.get(key, 0) + s * t.coef
        if key not in rep:
            rep[key] = (t, s)
    out = []
    for key, c in acc.items():
        if c != 0:
            t, s = rep[key]
            out.append(Term(c * s, t.tensors, t.ops))
    return out


def term_order(term, factor_order):
    """Perturbation order of a term: the sum of factor_order over its tensors (tensors not named there count 0)."""
    return sum(factor_order.get(name, 0) for name, _ in term.tensors)


def hbar_element(bra_ops, ket_term, M, ranks, L, free, log=None, order_cap=None, factor_order=None):
    """<bra| Hbar_M |ket> as a list of fully contracted Terms (bra_ops: string of the bra, free labels).

    order_cap: keep only terms of perturbation order <= order_cap, the order of a term being the sum of factor_order
    {tensor name: order} over its tensors. Every contraction adds tensors of order >= 0, so an operator term above the
    cap is dropped as soon as it appears, with the same result as filtering the finished element."""
    if (order_cap is None) != (factor_order is None):
        raise ValueError('order_cap and factor_order go together')

    def within(terms):
        return terms if order_cap is None else [t for t in terms if term_order(t, factor_order) <= order_cap]
    bra = Term(Fraction(1), [], bra_ops)
    # bra quasi-annihilators and ket quasi-creators per space
    bv = sum(1 for lab, c in bra_ops if L.space[lab] == VIR)
    bo = len(bra_ops) - bv
    kv = sum(1 for lab, c in (ket_term.ops if ket_term else ()) if L.space[lab] == VIR)
    ko = len(ket_term.ops) - kv if ket_term else 0
    # final operator: bra = (cv, co) + direct bra-ket contractions (s_v, s_o), ket = (av, ao) + the same
    finals = {(bv - sv, bo - so, kv - sv, ko - so) for sv in range(min(bv, kv) + 1) for so in range(min(bo, ko) + 1)}
    keep = [reachable(finals, ranks, M - m) for m in range(M + 1)]
    A = within([t for t in hamiltonian(L) if counts(t, L) in keep[0]])
    result = []
    for m in range(M + 1):
        if m:
            nxt = []
            for O in A:
                for n in ranks:
                    nxt += contract(O, amplitude('t', n, L), L, min_c=1)
                    nxt += contract(amplitude('l', n, L), O, L, min_c=1)
            A = merge(within([t for t in nxt if counts(t, L) in keep[m]]), L, free)
        w = Fraction(1, factorial(m))
        for O in A:
            if counts(O, L) not in finals:
                continue
            X = [O] if ket_term is None else contract(O, ket_term, L)
            for x in X:
                for y in contract(bra, x, L, full=True):
                    result.append(Term(y.coef * w, y.tensors, ()))
        result = merge(result, L, free)
        if log:
            log(f'  m={m}: {len(A)} operator terms, {len(result)} element terms')
    return merge(result, L, free)


def ip_ket(Lcls, L):
    """IP trial vector of class Lcls: 1/((L-1)! L!) r(a.., i..) a1+..a_{L-1}+ i_L..i_1."""
    a = [L.new(VIR) for _ in range(Lcls - 1)]
    i = [L.new(OCC) for _ in range(Lcls)]
    c = Fraction(1, factorial(Lcls - 1) * factorial(Lcls))
    return Term(c, [(f'r{Lcls}', tuple(a + i))], [(x, True) for x in a] + [(x, False) for x in reversed(i)])


def free_names(n, space):
    """Names of n free labels of a space: i0, i1, ... (occupied) or a0, a1, ... (virtual); never the summed names
    m<n> / e<n> of to_strings."""
    return [f"{'i' if space == OCC else 'a'}{k}" for k in range(n)]


def ip_bra(K, L):
    """IP bra of class K: <0| i1+..iK+ a_{K-1}..a_1, free labels i0.. / a0..; output axes (a.., i..)."""
    occ = [L.new(OCC, n) for n in free_names(K, OCC)]
    vir = [L.new(VIR, n) for n in free_names(K - 1, VIR)]
    return [(x, True) for x in occ] + [(x, False) for x in reversed(vir)], [L.name[x] for x in vir + occ]


def ground_bra(n, L):
    """<Phi_{i..}^{a..}| = <0| i1+..in+ an..a1, free labels; output axes (a.., i..)."""
    occ = [L.new(OCC, x) for x in free_names(n, OCC)]
    vir = [L.new(VIR, x) for x in free_names(n, VIR)]
    return [(x, True) for x in occ] + [(x, False) for x in reversed(vir)], [L.name[x] for x in vir + occ]


def to_strings(terms, L, exact=False):
    """pdaggerq-style term lists; exact=True writes each coefficient as an exact fraction ('+1/24'), for the spin
    integration (spin.py), which sums terms before it prints them."""
    out = []
    for t in terms:
        loc = {}

        def nm(x):
            if x in L.name:
                return L.name[x]
            if x not in loc:
                if L.space[x] == OCC:
                    loc[x] = f'm{len([1 for v in loc.values() if v[0] == "m"])}'
                else:
                    loc[x] = f'e{len([1 for v in loc.values() if v[0] == "e"])}'
            return loc[x]
        c = Fraction(t.coef)
        fac = [('+' if c >= 0 else '') + str(c) if exact else f'{float(t.coef):+.17g}']
        for name, ix in t.tensors:
            if name == 'g':
                p, q, r, s = (nm(x) for x in ix)
                fac.append(f'<{p},{q}||{r},{s}>')
            else:
                fac.append(f"{name}({','.join(nm(x) for x in ix)})")
        out.append(fac)
    return out
