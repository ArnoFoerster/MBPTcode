"""Singles-doubles one-particle densities of a coupled-cluster state on spin blocks: the terms of the generated
EOM-EE and ground-state densities without triples (generated/spin_orbital/sd_density_terms.py), evaluated on the spin blocks of the amplitudes, so that no
spin-orbital doubles array is formed. The spin-orbital version is the reference in tests/sd_density.py.

The spin-orbital version expands T, Lambda, R and L into spin-orbital doubles, (2o)^2 (2v)^2 numbers each (199 GB per array on
2CzPN cc-pVDZ, 83 occupied and 475 virtual orbitals). Here every index letter of a term carries a spin, and an
operand is the set of its nonzero spin blocks, each a view of a stored block of the amplitudes with a scalar factor
(a permutation sign, the bra metric's 4 on the same-spin doubles):

    doubles (v, v, o, o):  aaaa = c t2aa, bbbb = c t2bb, abab = t2ab, baab = -t2ab^(ba), abba = -t2ab^(ji),
                           baba = t2ab^(ba)(ji)   (c = 1 for a ket, 4 for a bra; the layout of
                                                    tests/sd_density.spin_orbital)
    singles (v, o):        aa = t1a, bb = t1b

A term is the sum over the spin assignments of its letters for which every operand has a block; the generated
terms all return one-particle blocks, so the result is a few (n, n) arrays. spins='closed' (a closed-shell reference
with singlet amplitudes, alpha and beta blocks equal) evaluates only the alpha output blocks and copies them to beta:
the spin-adapted density, at half the work. spins='both' evaluates both and is the check against tests/sd_density.

Memory: the blocks are views, so a term adds only its einsum intermediates and the contiguous copies einsum makes of
its operands. A term whose doubles operands or largest pairwise intermediate exceed SD_DENSITY_TILE_BYTES is cut
into tiles along one letter that every doubles operand of the block product carries (chosen by the contraction
path's largest intermediate), the tiles summed (a contracted letter) or placed (an output letter), so the added
memory stays near the budget whatever the molecule.
"""
import numpy as np
import opt_einsum

from src.Base.numerics.constants import SD_DENSITY_TILE_BYTES
from src.Base.utils.cached_einsum import einsum as _einsum
from src.SingleReference.CC.ccsdt.generated.spin_orbital import sd_density_terms

_OCC, _VIR = 'o', 'v'


class Blocks:
    """The nonzero spin blocks {spins (tuple of 0 alpha / 1 beta per axis): (factor, array)} of a spin-orbital
    tensor whose axes are ordered alpha then beta; `shape` is the spin-orbital shape (what the generated code reads
    for nv, no)."""

    def __init__(self, blocks, shape):
        self.blocks = blocks
        self.shape = tuple(shape)

    def transpose(self, *axes):
        return Blocks({tuple(k[a] for a in axes): (f, x.transpose(axes)) for k, (f, x) in self.blocks.items()},
                      tuple(self.shape[a] for a in axes))


class _Delta:
    """kd of the generated code: kd[o, o] and kd[v, v] as identity blocks of both spins."""

    def __init__(self, no, nv):
        self.n = {_OCC: no, _VIR: nv}

    def __getitem__(self, key):
        a, b = key
        if a != b:
            return Blocks({}, (2 * self.n[a], 2 * self.n[b]))
        eye = np.eye(self.n[a])
        return Blocks({(0, 0): (1.0, eye), (1, 1): (1.0, eye)}, (2 * self.n[a],) * 2)


def singles(x1a, x1b, ket=True):
    """Blocks of singles (v, o) alpha and beta (ket), or of a bra's in the layout (o, v)."""
    nv, no = x1a.shape
    b = Blocks({(0, 0): (1.0, x1a), (1, 1): (1.0, x1b)}, (2 * nv, 2 * no))
    return b if ket else b.transpose(1, 0)


def doubles(x2aa, x2ab, x2bb, ket=True):
    """Blocks of doubles (v, v, o, o) from the same-spin and alpha-beta blocks (module docstring), or of a bra's in
    the layout (o, o, v, v) with the metric's 4 on the same-spin blocks."""
    nv, no = x2ab.shape[0], x2ab.shape[2]
    c = 1.0 if ket else 4.0
    b = Blocks({(0, 0, 0, 0): (c, x2aa), (1, 1, 1, 1): (c, x2bb), (0, 1, 0, 1): (1.0, x2ab),
                (1, 0, 0, 1): (-1.0, x2ab.transpose(1, 0, 2, 3)), (0, 1, 1, 0): (-1.0, x2ab.transpose(0, 1, 3, 2)),
                (1, 0, 1, 0): (1.0, x2ab.transpose(1, 0, 3, 2))}, (2 * nv, 2 * nv, 2 * no, 2 * no))
    return b if ket else b.transpose(2, 3, 0, 1)


def amplitude_blocks(x, ket=True):
    """(singles, doubles) Blocks of an amplitude set with blocks t1a, t1b, t2aa, t2ab, t2bb (a ket's, or ket=False a bra's)."""
    return singles(x.t1a, x.t1b, ket), doubles(x.t2aa, x.t2ab, x.t2bb, ket)


def _tile_plan(spec, arrays, budget):
    """(letter, ntiles) cutting the block product `arrays` of `spec` to the memory budget, or (None, 1)."""
    ins, out = spec.split('->')
    ins = ins.split(',')
    big = [k for k, x in enumerate(arrays) if x.ndim >= 4]
    if not big:
        return None, 1
    size = {c: n for s, x in zip(ins, arrays) for c, n in zip(s, x.shape)}
    need = max(arrays[k].nbytes for k in big)
    _, info = opt_einsum.contract_path(spec, *arrays, optimize='optimal')
    need = max(need, 8 * info.largest_intermediate)
    if need <= budget:
        return None, 1
    shared = set(ins[big[0]]).intersection(*[set(ins[k]) for k in big[1:]])
    best = None
    for c in sorted(shared):
        nt = min(size[c], int(np.ceil(need / budget)))
        while True:
            step = int(np.ceil(size[c] / nt))
            sl = [x[tuple(slice(0, step) if d == c else slice(None) for d in s)] for s, x in zip(ins, arrays)]
            _, inf = opt_einsum.contract_path(spec, *sl, optimize='optimal')
            got = max(8 * inf.largest_intermediate, max(sl[k].nbytes for k in big))
            if got <= budget or step == 1:
                break
            nt = min(size[c], 2 * nt)
        if best is None or (got, nt) < best[0]:
            best = ((got, nt), c)
    return best[1], best[0][1]


def _contract(spec, arrays, budget):
    """einsum of one block product, tiled along one letter when it would exceed the budget."""
    c, nt = _tile_plan(spec, arrays, budget)
    if c is None:
        return _einsum(spec, *arrays, optimize=True)
    ins, out = spec.split('->')
    ins = ins.split(',')
    n = next(x.shape[s.index(c)] for s, x in zip(ins, arrays) if c in s)
    step = int(np.ceil(n / nt))
    res = None
    for lo in range(0, n, step):
        cut = slice(lo, min(n, lo + step))
        sl = [x[tuple(cut if d == c else slice(None) for d in s)] for s, x in zip(ins, arrays)]
        part = _einsum(spec, *sl, optimize=True)
        if c in out:
            if res is None:
                shp = list(part.shape)
                shp[out.index(c)] = n
                res = np.zeros(shp)
            res[tuple(cut if d == c else slice(None) for d in out)] = part
        else:
            res = part if res is None else res + part
    return res


class _Engine:
    """einsum and pacc for the generated terms on Blocks (module docstring)."""

    def __init__(self, out_spins, budget):
        self.out_spins = out_spins
        self.budget = budget

    def einsum(self, spec, *ops, optimize=True):
        ins, out = spec.replace(' ', '').split('->')
        ins = ins.split(',')
        shape = tuple(next(op.shape[s.index(c)] for s, op in zip(ins, ops) if c in s) for c in out)
        res = {}

        def walk(k, spin, factor, arrays):
            if k == len(ops):
                key = tuple(spin[c] for c in out)
                if key not in self.out_spins.get(len(out), (key,)):
                    return
                r = factor * _contract(spec, arrays, self.budget)
                res[key] = (1.0, res[key][1] + r) if key in res else (1.0, r)
                return
            for bk, (f, x) in ops[k].blocks.items():
                s = dict(spin)
                if any(s.setdefault(c, b) != b for c, b in zip(ins[k], bk)):
                    continue
                walk(k + 1, s, factor * f, arrays + [x])
        walk(0, {}, 1.0, [])
        return Blocks(res, shape)

    @staticmethod
    def pacc(rho, terms):
        for coef, t in terms:
            for key, (f, x) in t.blocks.items():
                idx = tuple(slice(s * n, (s + 1) * n) for s, n in zip(key, x.shape))
                rho[idx] += coef * f * x
        return rho


_SPINS = {'both': {}, 'closed': {2: ((0, 0),)}}
_BLOCKS = {'oo': ('o', 'o'), 'vv': ('v', 'v'), 'ov': ('o', 'v'), 'vo': ('v', 'o')}


def _assemble(call, t1, spins):
    """(nso, nso) spin-orbital matrix (occupied alpha, beta; virtual alpha, beta) of the four blocks `call(k)`."""
    nv, no = t1.shape[0] // 2, t1.shape[1] // 2
    n = {'o': no, 'v': nv}
    off = {'o': 0, 'v': 2 * no}
    out = np.zeros((2 * (no + nv),) * 2)
    for k, (a, b) in _BLOCKS.items():
        rho = call(k)
        if spins == 'closed':
            rho[n[a]:, n[b]:] = rho[:n[a], :n[b]]
        out[off[a]:off[a] + 2 * n[a], off[b]:off[b] + 2 * n[b]] = rho
    return out


def _engine(spins, budget):
    if spins not in _SPINS:
        raise ValueError(f"spins is 'closed' or 'both', not {spins!r}")
    return _Engine(_SPINS[spins], SD_DENSITY_TILE_BYTES if budget is None else budget)


def transition_density(lam1, lam2, r1, r2, t1, t2, spins='closed', budget=None):
    """(nso, nso) <(1+Lambda)|e^-T p^+ q e^T|R> (tests/sd_density.transition_density) on Blocks: lam1, lam2 a bra's
    (singles, doubles), r1, r2 and t1, t2 kets' (`amplitude_blocks`)."""
    e = _engine(spins, budget)
    kd = _Delta(t1.shape[1] // 2, t1.shape[0] // 2)
    return _assemble(lambda k: getattr(sd_density_terms, f'rho_{k}')(
        lam1, lam2, r1, r2, t1, t2, kd, _OCC, _VIR, e.einsum, e.pacc), t1, spins)


def ground_density(t1, t2, l1, l2, spins='closed', budget=None):
    """(nso, nso) <(1+Lambda)|e^-T p^+ q e^T|0> (tests/sd_density.ground_density) on Blocks."""
    e = _engine(spins, budget)
    kd = _Delta(t1.shape[1] // 2, t1.shape[0] // 2)
    return _assemble(lambda k: getattr(sd_density_terms, f'd1_{k}')(
        t1, t2, l1, l2, kd, _OCC, _VIR, e.einsum, e.pacc), t1, spins)


def left_transition_density(l1, l2, t1, t2, spins='closed', budget=None):
    """(nso, nso) <L|e^-T p^+ q e^T|0> (tests/sd_density.left_transition_density) on Blocks."""
    e = _engine(spins, budget)
    kd = _Delta(t1.shape[1] // 2, t1.shape[0] // 2)
    return _assemble(lambda k: getattr(sd_density_terms, f'rho_star_{k}')(
        l1, l2, t1, t2, kd, _OCC, _VIR, e.einsum, e.pacc), t1, spins)
