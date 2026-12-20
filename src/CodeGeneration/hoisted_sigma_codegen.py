"""Emitter for matrix-free sigma vectors whose amplitude-only sub-networks are hoisted into intermediates, with every
stored tensor capped.

A sigma term is a product of fixed tensors (integrals, amplitudes) and exactly one trial vector r. For each term the
contraction tree of least cost per sigma call is found by dynamic programming over operand subsets: a step that does not
touch r is charged HOIST_WEIGHT of its cost (it runs once per ground state, not once per call), and every r-free
subtree with more than one operand becomes an intermediate, built once and capped at a size of max_elements at the
planning dimensions. The emitted sigma function contracts r with the remaining operands (cached opt_einsum paths);
the emitted build function computes the intermediates, deduplicated up to relabeling of summed indices. A merged last
factor larger than max_merged is not stored but contracted term by term in each call.

One emitter for every generator that writes such sigma vectors: the closed-shell IP/EA-EOM-CCSDT sectors
(generate_eom_ccsdt_rhf.py) and the UCC cation blocks (ucc/generate.py, which writes its intermediates as several work
units and its coefficients with 17 significant digits).
"""
import re
from itertools import product

from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS, array_expr, parse_term

# an r-free contraction runs once per ground state: weight of its cost relative to a per-call contraction
HOIST_WEIGHT = 1.0 / 30.0
_OCC_POOL = 'ijklmnopqrstIJKLMNOPQRST'
_VIR_POOL = 'abcdefghuvwxyzABCDEFGH'


def set_literal(blocks):
    """Set literal of block keys; written in sorted order when a key holds a string (string hashing would otherwise
    change the element order from run to run), as Python prints it for integer keys."""
    if all(isinstance(x, int) for b in blocks for x in (b if isinstance(b, tuple) else (b,))):
        return repr(set(blocks))
    return '{' + ', '.join(repr(b) for b in blocks) + '}'


class Intermediates:
    """Hoisted r-free networks, keyed by a canonical form; each gets a name I['h<n>'] and the blocks that use it.

    coef_format: the format spec every coefficient of the emitted source is written with (in the merged intermediates
    and in the sigma functions emitted with these intermediates)."""

    def __init__(self, coef_format='.15g'):
        self.coef_format = coef_format
        self.defs = {}
        self.merged_defs = []
        self.merged_owner = []

    def merged(self, contribs, block, owner=None):
        """Name of the summed effective tensor sum_n coef_n * einsum(sig_n, operands_n) of one contraction pattern;
        owner: the work unit that writes its build lines (ucc/generate.py), None in a single file."""
        name = f'm{len(self.merged_defs)}'
        self.merged_defs.append((name, contribs, block))
        self.merged_owner.append(owner)
        return name

    def get(self, operands, result, block):
        """Name and axis order (in the caller's labels) of the intermediate of operands -> result."""
        ops = sorted(operands)
        ren = {}
        for _, sub in ops:
            for c in sub:
                if c not in ren:
                    ren[c] = _canon_letter(c, ren)
        canon_ops = tuple((e, ''.join(ren[c] for c in s)) for e, s in ops)
        canon_res = ''.join(sorted((ren[c] for c in result), key=lambda x: list(ren.values()).index(x)))
        key = (canon_ops, canon_res)
        if key not in self.defs:
            self.defs[key] = dict(name=f'h{len(self.defs)}', blocks=set())
        self.defs[key]['blocks'].add(block)
        inv = {v: k for k, v in ren.items()}
        return self.defs[key]['name'], ''.join(inv[c] for c in canon_res)

    def build_lines(self, owner=None):
        """Source lines that fill the dict I, each intermediate only when a requested block uses it; with owner only
        those of the intermediates that work unit writes (a part of a packaged module)."""
        lines = []
        for (ops, res), d in self.defs.items():
            if owner is not None and d.get('owner') != owner:
                continue
            sig = ','.join(s for _, s in ops) + '->' + res
            blocks = sorted(d['blocks'])
            lines.append(f"    if blocks & {set_literal(blocks)}:")
            lines.append(f"        I['{d['name']}'] = einsum('{sig}', {', '.join(e for e, _ in ops)}, optimize=True)")
        for (name, contribs, block), who in zip(self.merged_defs, self.merged_owner):
            if owner is not None and who != owner:
                continue
            lines.append(f"    if {block!r} in blocks:")
            for n, (coef, sig, ops) in enumerate(contribs):
                op = '=' if n == 0 else '+='
                lines.append(f"        _m {op} {coef:{self.coef_format}} * einsum('{sig}', {', '.join(ops)}, optimize=True)")
            lines.append(f"        I['{name}'] = _m")
            lines.append("        del _m")
        return lines


def _canon_letter(c, ren):
    """Next unused subscript of c's family (occupied or virtual) for the canonical form."""
    pool = _OCC_POOL if c in OCC_LETTERS else _VIR_POOL
    used = set(ren.values())
    return next(x for x in pool if x not in used)


def plan_term(subs, is_r, out, dims, max_elements, max_r_elements=None):
    """Least per-call-cost contraction tree; returns the chain of r-free subsets (bitmasks) contracted onto r in
    order, and the cost. r-free nodes are capped at max_elements, intermediate r-dependent nodes at max_r_elements."""
    n = len(subs)
    full = (1 << n) - 1
    letters = [set(s) for s in subs]

    def idx(mask):
        inside = set().union(*(letters[i] for i in range(n) if mask >> i & 1))
        outside = set(out).union(*(letters[i] for i in range(n) if not mask >> i & 1))
        return inside & outside

    def size(ix):
        p = 1
        for c in ix:
            p *= dims[c]
        return p

    rmask = sum(1 << i for i in range(n) if is_r[i])
    best = {1 << i: (0.0, None) for i in range(n)}
    for mask in sorted(range(1, full + 1), key=lambda m: bin(m).count('1')):
        if mask in best:
            continue
        has_r = bool(mask & rmask)
        if not has_r and size(idx(mask)) > max_elements:
            continue
        if has_r and mask != full and max_r_elements is not None and size(idx(mask)) > max_r_elements:
            continue
        w = 1.0 if has_r else HOIST_WEIGHT
        cand = None
        sub = (mask - 1) & mask
        while sub:
            other = mask ^ sub
            if sub < other and sub in best and other in best:
                step = size(idx(sub) | idx(other))
                c = best[sub][0] + best[other][0] + w * step
                if cand is None or c < cand[0]:
                    cand = (c, (sub, other))
            sub = (sub - 1) & mask
        if cand is not None:
            best[mask] = cand
    if full not in best:
        if max_r_elements is None:
            raise ValueError(f'no contraction tree within the intermediate cap for {subs}')
        return plan_term(subs, is_r, out, dims, max_elements)
    chain = []

    def walk(mask):
        if mask == rmask:
            return
        a, b = best[mask][1]
        inner, outer = (a, b) if a & rmask else (b, a)
        walk(inner)
        chain.append(outer)

    walk(full)
    return chain, best[full][0]


def _fresh(c, used):
    """Unused subscript of c's family."""
    pool = _OCC_POOL if c in OCC_LETTERS else _VIR_POOL
    x = next(x for x in pool if x not in used)
    used.add(x)
    return x


def emit_sigma(raw_terms, out_var, out_indices, out_shape, func_name, args, block, inters, dims_of, max_elements,
               max_r_elements, shape_source='t1_aa', r_prefix='r', free_dead=False, max_merged=None, tree_order=None):
    """Source of one sigma function. Each term is a chain r -> r A1 -> r A1 A2 -> ... of r-free factors A (a leaf or a
    hoisted intermediate): the whole r-free part when it fits in max_elements, else the least-cost tree. Chains with a
    common prefix share its r-dependent intermediate within a call; terms with the same prefix and the same last
    contraction are merged into one effective last factor, summed once per ground state.

    free_dead: delete each r-dependent prefix right after its last read, so a call holds only the prefixes still to be
    read instead of all of them until it returns; the contractions are unchanged, so the result is bit for bit the same.
    tree_order: emit the contraction groups depth-first over the prefix tree, so the consumers of a prefix are adjacent
    and it dies early (default: with free_dead); False keeps the order of the terms.
    max_merged: a merged last factor with more elements is not stored but contracted term by term in each call (None:
    every merged factor is stored).
    Returns (source, planned cost per call, number of contraction groups)."""
    src = [f"def {func_name}({', '.join(args)}, I):",
           f"    nv, no = {shape_source}.shape"]
    src.append(f"    {out_var} = np.zeros({out_shape})")
    out_c = None
    prefixes, groups = {}, {}
    for term in raw_terms:
        # parse_term maps every label to one einsum subscript of the same space (occupied or virtual), free labels
        # first, so the output letters are the same in every term
        coef, factors, perms, term_out = parse_term(term, out_indices)
        perms = tuple(sorted(tuple(sorted(p)) for p in perms))
        if out_c is None:
            out_c = term_out
        if term_out != out_c:
            raise ValueError(f'{func_name}: output letters {term_out} differ from {out_c}')
        subs = [''.join(ix) for _, ix in factors]
        exprs = [array_expr(name, ix) for name, ix in factors]
        is_r = [name.startswith(r_prefix) for name, _ in factors]
        if sum(is_r) != 1:
            raise ValueError(f'{func_name}: term without exactly one trial vector: {term}')
        ir = is_r.index(True)
        dims = {c: dims_of(c) for c in set(''.join(subs)) | set(term_out)}   # subscripts keep their label's space
        xs = [i for i in range(len(subs)) if i != ir]
        xmask = sum(1 << i for i in xs)
        res_all = [c for c in dict.fromkeys(''.join(subs[i] for i in xs)) if c in set(term_out) | set(subs[ir])]
        if not xs:
            chain = []
        elif _size(res_all, dims) <= max_elements:
            chain = [xmask]
        else:
            chain, _ = plan_term(subs, is_r, term_out, dims, max_elements, max_r_elements)
        # canonical letters: output fixed, then r's, then each chain factor's in order
        used = set(term_out)
        ren = {c: c for c in term_out}

        def canon(sub):
            for c in sub:
                if c not in ren:
                    ren[c] = _fresh(c, used)
            return ''.join(ren[c] for c in sub)

        key = (exprs[ir], canon(subs[ir]))
        axes = subs[ir]
        members_of = [[i for i in range(len(subs)) if m >> i & 1] for m in chain]
        if not chain:
            groups.setdefault((key, ''.join(ren[c] for c in subs[ir]), perms), []).append((coef, None, None))
            continue
        for step, members in enumerate(members_of):
            later = set(term_out).union(*(set(subs[i]) for mem in members_of[step + 1:] for i in mem))
            inside = set().union(*(set(subs[i]) for i in members))
            outside = set(term_out) | set(axes) | later
            a_res = [c for c in dict.fromkeys(''.join(subs[i] for i in members)) if c in outside]
            a_sigs = [canon(subs[i]) for i in members]
            a_res_c = ''.join(sorted(ren[c] for c in a_res))
            if step == len(members_of) - 1:
                gkey = (key, ''.join(ren[c] for c in axes), a_res_c, perms)
                # X-only letters of the last factor are summed when the merged tensor is built
                for c in sorted(inside):
                    canon(c)
                sig = ','.join(''.join(ren[c] for c in subs[i]) for i in members) + '->' + a_res_c
                groups.setdefault(gkey, []).append((coef, sig, [exprs[i] for i in members]))
                break
            if len(members) == 1:
                a_expr, a_c = exprs[members[0]], canon(subs[members[0]])
            else:
                name, ax = inters.get([(exprs[i], subs[i]) for i in members], a_res, block)
                a_expr, a_c = f"I['{name}']", ''.join(ren[c] for c in ax)
            new_axes = [c for c in dict.fromkeys(axes + ''.join(a_res)) if c in later]
            p_axes = ''.join(sorted(ren[c] for c in new_axes))
            key = (key, a_expr, ''.join(ren[c] for c in axes), a_c, p_axes)
            if key not in prefixes:
                prev = key[0]
                prev_var = prefixes[prev][0] if prev in prefixes else key[0][0]
                var = f'_p{len(prefixes)}'
                prefixes[key] = (var, f"    {var} = einsum('{key[2]},{a_c}->{p_axes}', {prev_var}, {a_expr}, "
                                      f"optimize=True)")
            axes = ''.join(sorted(new_axes, key=lambda c: ren[c]))
    total = 0.0
    emitted = set()

    def emit_prefix(k):
        if k in prefixes and k not in emitted:
            emit_prefix(k[0])
            src.append(prefixes[k][1])
            emitted.add(k)

    order = list(groups.items())
    if free_dead if tree_order is None else tree_order:
        # depth-first over the prefix tree, so the consumers of a prefix are adjacent and it dies early
        pos = {k: n for n, k in enumerate(prefixes)}

        def chain(k):
            path = []
            while k in prefixes:
                path.append(pos[k])
                k = k[0]
            return path[::-1]
        order = [g for _, g in sorted(enumerate(order), key=lambda t: (chain(t[1][0][0]), t[0]))]
    for (key, p_axes, m_axes, perms), contribs in order:
        emit_prefix(key)
        pvar = prefixes[key][0] if key in prefixes else key[0]
        if contribs[0][1] is None:
            coef = sum(c for c, _, _ in contribs)
            src.append(f"    _t = einsum('{p_axes}->{''.join(out_c)}', {pvar})")
            src.append(_accumulate(out_var, out_c, perms, coef, inters.coef_format))
            continue
        if len(contribs) == 1 and len(contribs[0][2]) == 1:
            # one plain tensor: contract it directly instead of storing a copy
            coef, sig, (expr,) = contribs[0]
            insub = sig.split('->')[0]
            src.append(f"    _t = einsum('{p_axes},{insub}->{''.join(out_c)}', {pvar}, {expr}, optimize=True)")
            src.append(_accumulate(out_var, out_c, perms, coef, inters.coef_format))
            dims = {c: dims_of(c) for c in insub + p_axes}
            total += _size(set(insub) | set(p_axes), dims)
            continue
        dims = {c: dims_of(c) for c in m_axes + p_axes}
        if max_merged is not None and _size(set(m_axes), dims) > max_merged:
            # too large to store: each contribution contracted with the prefix in every call
            for coef, sig, exprs_ in contribs:
                insub = sig.split('->')[0]
                ops = ', '.join(exprs_)
                src.append(f"    _t = einsum('{p_axes},{insub}->{''.join(out_c)}', {pvar}, {ops}, optimize=True)")
                src.append(_accumulate(out_var, out_c, perms, coef, inters.coef_format))
                dd = {c: dims_of(c) for c in insub.replace(',', '') + p_axes}
                total += _size(set(insub.replace(',', '')) | set(p_axes), dd)
            continue
        name = inters.merged(contribs, block)
        total += _size(set(m_axes) | set(p_axes), dims)
        src.append(f"    _t = einsum('{p_axes},{m_axes}->{''.join(out_c)}', {pvar}, I['{name}'], optimize=True)")
        src.append(_accumulate(out_var, out_c, perms, 1.0, inters.coef_format))
    for k, (var, line) in prefixes.items():
        m = re.match(r"    _p\d+ = einsum\('([^,]+),([^-]+)->([^']*)'", line)
        total += _size(set(m.group(1)) | set(m.group(2)) | set(m.group(3)), {c: dims_of(c) for c in line})
    if free_dead:
        src = _free_dead_prefixes(src)
    src.append(f"    return {out_var}")
    src.append("")
    return "\n".join(src), total, len(groups)


def _free_dead_prefixes(src):
    """Insert `del _pN` after the last line that reads each prefix variable _pN (existing del lines are rebuilt)."""
    src = [line for line in src if not re.match(r'^    del _p\d+', line)]
    last = {}
    for n, line in enumerate(src):
        for var in re.findall(r'\b_p\d+\b', line):
            last[var] = n
    out = []
    for n, line in enumerate(src):
        out.append(line)
        dead = sorted((v for v, k in last.items() if k == n), key=lambda v: int(v[2:]))
        if dead:
            out.append(f"    del {', '.join(dead)}")
    return out


def _size(labels, dims):
    p = 1
    for c in set(labels):
        p *= dims[c]
    return p


def _accumulate(out_var, term_out, perms, coef, coef_format='.15g'):
    """pacc line adding coef * _t with its P(x,y) permutation partners (sign flipped per transposition)."""
    acc = []
    for toggles in product([False, True], repeat=len(perms)):
        sign = coef * (-1) ** sum(toggles)
        order = list(term_out)
        for (a, b), t in zip(perms, toggles):
            if t:
                ia, ib = order.index(a), order.index(b)
                order[ia], order[ib] = order[ib], order[ia]
        pos = tuple(term_out.index(c) for c in order)
        operand = '_t' if pos == tuple(range(len(term_out))) else f'_t.transpose{pos}'
        acc.append(f"({sign:{coef_format}}, {operand})")
    return f"    pacc({out_var}, ({', '.join(acc)},))"
