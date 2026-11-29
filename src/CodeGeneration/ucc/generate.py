"""One generator for the UCC self-energy equations: the module of one variant (a UCCSpec), written on demand.

The module of a variant holds

    energy, residual{n}     E_0 = <0| Hbar_M |0> and <Phi_nu| Hbar_M |0> for excitation rank n <= r (axes (a.., i..))
                            of the projective ground state;
    sigma{k}{l}             the cation-matrix block of bra class k and ket class l acting on a trial vector of class
                            l (axes (a.., i..)), for k, l <= K;
    build_intermediates     the amplitude-only intermediates of the sigma blocks, computed once per ground state;
    UCC_KEY                 the key line of the variant, which the runtime cache compares.

The Dyson module of a variant (dyson=True, restricted) holds the attachment satellite blocks sigma_ea{k}{l}, the
orbital-satellite overlap and coupling rows srow/urow, the correlation density dgamma and its build_intermediates
(dyson_functions); its removal block and ground state are the non-Dyson module of the same rank, bch and kmax.

Every equation comes from the commutator engine (commutator_engine.py) at any (r, M, K); the ground-state equations
are emitted by assemble_function, the sigma blocks by hoisted_sigma.emit_sigma. No term goes through pdaggerq.

    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.CodeGeneration.ucc.generate import GenerateUCC
    GenerateUCC(UCCSpec(rank=2, bch=3, kmax=3))

IP-UCC3 (truncation='ucc3') keeps every term of UCCSDT[M=4] (no singles amplitude) only through the perturbation
order a fourth-order principal IP needs, counting UCC3_FACTOR_ORDER per factor: the ground state through
UCC3_GROUND_CAPS (energy0/2/4, the energy through orders 0, 2 and 4, which the diagonal cation blocks subtract through
their own order; residual1 is the singles condition of the orbital rotation), the cation blocks through
UCC3_BLOCK_CAP. The engine drops a term as soon as its order passes the cap, so the M = 4 expansion stays small.

GenerateUCC writes into src/SingleReference/CC/ucc/generated/ (gitignored) every module that is missing or carries
another key, and skips the current ones.
"""
import os
import time

from src.CodeGeneration.codegen_common import EINSUM_IMPORTS, generated_header
from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS, assemble_function
from src.CodeGeneration.ucc import commutator_engine as engine
from src.CodeGeneration.ucc import dyson
from src.CodeGeneration.ucc import spin as spin_integration
from src.CodeGeneration.ucc.hoisted_sigma import Intermediates, emit_sigma
from src.SingleReference.CC.ucc.cache import GENERATED_DIR, UCCSpec, attachment_blocks, is_current, spin_blocks

#: Planning sizes (occupied, virtual spin orbitals) of the hoisting: amplitude-only intermediates up to v^4, trial-
#: vector intermediates up to o^4 v^2 at these sizes.
PLAN_SPIN_ORBITAL = (16, 256)
#: The same for the restricted spin blocks (spatial orbitals).
PLAN_RESTRICTED = (8, 128)

#: IP-UCC3: perturbation order of each factor (t1 and l1 are absent: the singles are an orbital rotation)
UCC3_FACTOR_ORDER = {'g': 1, 'f': 0, 't2': 1, 'l2': 1, 't3': 2, 'l3': 2}
#: IP-UCC3 ground-state functions: (name, excitation rank, order cap)
UCC3_GROUND_CAPS = (('energy0', 0, 0), ('energy2', 0, 2), ('energy4', 0, 4), ('residual1', 1, 3), ('residual2', 2, 3),
                    ('residual3', 3, 2))
#: IP-UCC3 order cap of each cation block (bra class, ket class)
UCC3_BLOCK_CAP = {(1, 1): 4, (1, 2): 3, (2, 1): 3, (2, 2): 2, (1, 3): 2, (3, 1): 2, (2, 3): 1, (3, 2): 1, (3, 3): 0}

IMPORTS = EINSUM_IMPORTS + "from src.SingleReference.CC.parallel_accum import pacc\n"


def _shape(n_vir, n_occ):
    """'(nv,...,no,...)' of an array with these axes ('()' for a scalar)."""
    dims = ['nv'] * n_vir + ['no'] * n_occ
    if not dims:
        return '()'
    return '(' + ','.join(dims) + (',)' if len(dims) == 1 else ')')


def ground_elements(spec):
    """(function name, excitation rank, order cap or None) of every ground-state function of spec."""
    if spec.truncation == 'ucc3':
        return UCC3_GROUND_CAPS
    return (('energy', 0, None),) + tuple((f'residual{n}', n, None) for n in spec.ranks)


def shape_source(spec):
    """A (nv, no)-shaped expression of the arguments, read by every function for its sizes."""
    t2 = spec.truncation == 'ucc3'
    if spec.spin == 'restricted':
        return 't2_aaaa[:, 0, :, 0]' if t2 else 't1_aa'
    return 't2[:, 0, :, 0]' if t2 else 't1'


def block_cap(spec, k, l):
    """Order cap of the cation block (k, l): None keeps every term."""
    return UCC3_BLOCK_CAP[(k, l)] if spec.truncation == 'ucc3' else None


def element_terms(kind, bra_class, ket_class, spec, cap=None):
    """Engine terms and output labels of a ground-state element ('ground', excitation rank n, None) or a cation
    block ('ion', bra class k, ket class l); cap keeps the terms through that perturbation order (UCC3_FACTOR_ORDER)."""
    ranks = spec.ranks
    labels = engine.Labels()
    if kind == 'ground':
        bra, out = engine.ground_bra(bra_class, labels) if bra_class else ([], [])
        ket = None
    else:
        bra, out = engine.ip_bra(bra_class, labels)
        ket = engine.ip_ket(ket_class, labels)
    order = {} if cap is None else dict(order_cap=cap, factor_order=UCC3_FACTOR_ORDER)
    terms = engine.hbar_element(bra, ket, spec.bch, ranks, labels, set(labels.name), **order)
    return out, engine.to_strings(terms, labels, exact=spec.spin == 'restricted' and _merges(spec))


def amplitude_arguments(spec):
    """Argument names of every generated function after the trial vector: t_1..t_r, l_1..l_r (l_n = t_n^dagger in
    (occ.., vir..) order), f, g, and the occupied and virtual slices o, v."""
    ranks = spec.ranks
    return [f't{n}' for n in ranks] + [f'l{n}' for n in ranks] + ['f', 'g', 'o', 'v']


def restricted_arguments(spec):
    """Argument names of the restricted functions after the trial-vector blocks: every stored t_n block, its l_n
    block (occ.., vir..), f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v."""
    ranks = spec.ranks
    t = [f't{n}_{p}' for n in ranks for p in spin_blocks(n, n, False)]
    l = [f'l{n}_{p[n:]}{p[:n]}' for n in ranks for p in spin_blocks(n, n, False)]
    return t + l + ['f_aa', 'f_bb', 'g_aaaa', 'g_abab', 'g_bbbb', 'o', 'v']


def _shape_of(labels):
    """'(no,nv,...)' of an array with these whole labels as axes (occupied by the leading letter)."""
    dims = ['no' if x in OCC_LETTERS else 'nv' for x in labels]
    return '(' + ','.join(dims) + (',)' if len(dims) == 1 else ')')


def _merges(spec):
    """Whether the spin-integrated terms of spec are merged (spin.merge_terms) and its coefficients kept exact."""
    return spec.bch >= spin_integration.MERGE_FROM_BCH


def functions(spec, log=None):
    """Source of every function of the module of spec (build_intermediates first)."""
    if spec.dyson:
        return dyson_functions(spec, log)
    if spec.spin == 'restricted':
        return restricted_functions(spec, log)
    t0 = time.time()

    def note(msg):
        if log:
            log(f'{msg} [{time.time() - t0:.0f} s]')

    amp = amplitude_arguments(spec)
    funcs = []
    for name, n, cap in ground_elements(spec):
        out, terms = element_terms('ground', n, None, spec, cap)
        funcs.append(assemble_function(name, amp, 'res', _shape(n, n), terms, out, shape_source=shape_source(spec),
                                       accumulator='pacc'))
        note(f'{name}: {len(terms)} terms')
    inters = Intermediates()
    no, nv = PLAN_SPIN_ORBITAL

    def dims(c):
        return no if c in OCC_LETTERS else nv
    for k in range(1, spec.kmax + 1):
        for l in range(1, spec.kmax + 1):
            out, terms = element_terms('ion', k, l, spec, block_cap(spec, k, l))
            src, cost, ngroups = emit_sigma(terms, 'sigma', out, _shape(k - 1, k), f'sigma{k}{l}', [f'r{l}'] + amp,
                                            (k, l), inters, dims, nv ** 4, no ** 4 * nv ** 2,
                                            shape_source=shape_source(spec), free_dead=True)
            funcs.append(src)
            note(f'sigma{k}{l}: {len(terms)} terms, {ngroups} contraction groups, planned cost {cost:.2e}')
    build = ['def build_intermediates(blocks, ' + ', '.join(amp) + '):',
             '    """Amplitude-only intermediates of the sigma blocks (k, l) in `blocks`."""',
             '    I = {}'] + inters.build_lines() + ['    return I', '']
    return ['\n'.join(build)] + funcs


def restricted_functions(spec, log=None):
    """The restricted module: energy, residual{n}_{block} and sigma{k}{l}_{block}(r_l blocks..., I), every term spin
    integrated (spin.py) from the spin-orbital engine terms."""
    t0 = time.time()

    def note(msg):
        if log:
            log(f'{msg} [{time.time() - t0:.0f} s]')

    amp = restricted_arguments(spec)
    funcs = []
    for base, n, cap in ground_elements(spec):
        out, terms = element_terms('ground', n, None, spec, cap)
        for pat in (spin_blocks(n, n, False) if n else ['']):
            st = spin_integration.integrate(terms, dict(zip(out, pat)), merge=_merges(spec))
            name = f'{base}_{pat}' if n else base
            funcs.append(assemble_function(name, amp, 'res', _shape(n, n), st, out, shape_source=shape_source(spec),
                                           accumulator='pacc'))
            note(f'{name}: {len(st)} terms')
    inters = Intermediates()
    no, nv = PLAN_RESTRICTED

    def dims(c):
        return no if c in OCC_LETTERS else nv
    for k in range(1, spec.kmax + 1):
        for l in range(1, spec.kmax + 1):
            out, terms = element_terms('ion', k, l, spec, block_cap(spec, k, l))
            rargs = [f'r{l}_{p}' for p in spin_blocks(l - 1, l, True)]
            for pat in spin_blocks(k - 1, k, True):
                st = spin_integration.integrate(terms, dict(zip(out, pat)), merge=_merges(spec))
                name = f'sigma{k}{l}_{pat}'
                src, cost, ngroups = emit_sigma(st, 'sigma', out, _shape(k - 1, k), name, rargs + amp, (k, l), inters,
                                                dims, nv ** 4, no ** 4 * nv ** 2, shape_source=shape_source(spec),
                                                free_dead=True)
                funcs.append(src)
                note(f'{name}: {len(st)} terms, {ngroups} contraction groups, planned cost {cost:.2e}')
    build = ['def build_intermediates(blocks, ' + ', '.join(amp) + '):',
             '    """Amplitude-only intermediates of the sigma blocks (k, l) in `blocks`."""',
             '    I = {}'] + inters.build_lines() + ['    return I', '']
    return ['\n'.join(build)] + funcs


def dyson_functions(spec, log=None):
    """The Dyson module (restricted, satellite classes 2..K of both sectors, dyson.py):

        sigma_ea{k}{l}_{block}(s_l blocks..., amplitudes..., I)    C+ without E_0, bra class k, ket class l (a.., i..)
        srow_{ea,ip}{k}_{o,v}_{block}(amplitudes...)               overlap rows S, axes (p, satellite axes)
        urow_{ea,ip}{k}_{o,v}_{block}(amplitudes...)               coupling rows U, axes (p, satellite axes)
        dgamma_{oo,ov,vo,vv}(amplitudes...)                        alpha block of gamma - gamma_HF
        build_intermediates(blocks, amplitudes...)                 the hoisted intermediates of the C+ blocks

    The orbital p is alpha: the anion satellites are those of the alpha-particle anion (attachment_blocks), the cation
    ones those of the alpha-hole cation (spin_blocks). The cation satellite block and the ground state are the
    non-Dyson restricted module of the same rank, bch and kmax."""
    t0 = time.time()

    def note(msg):
        if log:
            log(f'{msg} [{time.time() - t0:.0f} s]')

    ranks = tuple(range(1, spec.rank + 1))
    classes = range(2, spec.kmax + 1)
    amp = restricted_arguments(spec)
    funcs = []
    inters = Intermediates()
    no, nv = PLAN_RESTRICTED

    def dims(c):
        return no if c in OCC_LETTERS else nv
    for k in classes:
        for l in classes:
            out, terms = dyson.attachment_block(k, l, spec.bch, ranks)
            sargs = [f's{l}_{p}' for p in attachment_blocks(l)]
            for pat in attachment_blocks(k):
                st = spin_integration.integrate(terms, dict(zip(out, pat)), merge=_merges(spec))
                name = f'sigma_ea{k}{l}_{pat}'
                src, cost, ngroups = emit_sigma(st, 'sigma', out, _shape_of(out), name, sargs + amp, ('ea', k, l),
                                                inters, dims, nv ** 4, no ** 4 * nv ** 2, shape_source='t1_aa',
                                                r_prefix='s', free_dead=True)
                funcs.append(src)
                note(f'{name}: {len(st)} terms, {ngroups} contraction groups, planned cost {cost:.2e}')
    for kind in ('srow', 'urow'):
        for sector in ('ea', 'ip'):
            for k in classes:
                pats = attachment_blocks(k) if sector == 'ea' else spin_blocks(k - 1, k, True)
                for space in (engine.OCC, engine.VIR):
                    out, terms = dyson.orbital_row(kind, sector, space, k, spec.bch, ranks)
                    for pat in pats:
                        spins = dict(zip(out[1:], pat))
                        spins[out[0]] = 'a'
                        st = spin_integration.integrate(terms, spins, merge=_merges(spec))
                        name = f"{kind}_{sector}{k}_{'o' if space == engine.OCC else 'v'}_{pat}"
                        funcs.append(assemble_function(name, amp, 'res', _shape_of(out), st, out,
                                                       shape_source='t1_aa', accumulator='pacc'))
                        note(f'{name}: {len(st)} terms')
    for sp in (engine.OCC, engine.VIR):
        for sq in (engine.OCC, engine.VIR):
            out, terms = dyson.density_block(sp, sq, spec.bch, ranks)
            st = spin_integration.integrate(terms, {out[0]: 'a', out[1]: 'a'}, merge=_merges(spec))
            name = f"dgamma_{'o' if sp == engine.OCC else 'v'}{'o' if sq == engine.OCC else 'v'}"
            funcs.append(assemble_function(name, amp, 'res', _shape_of(out), st, out, shape_source='t1_aa',
                                           accumulator='pacc'))
            note(f'{name}: {len(st)} terms')
    build = ['def build_intermediates(blocks, ' + ', '.join(amp) + '):',
             '    """Amplitude-only intermediates of the attachment blocks (\'ea\', k, l) in `blocks`."""',
             '    I = {}'] + inters.build_lines() + ['    return I', '']
    return ['\n'.join(build)] + funcs


def module_source(spec, log=None):
    """The complete module of spec: header with the key line, imports, UCC_KEY, functions."""
    header = generated_header('ucc/generate.py', f'UCC self-energy equations, variant {spec.module_name()}.',
                              spec.key_line()[2:])
    return (header + IMPORTS + f'\nUCC_KEY = {spec.key_line()!r}\n\n\n' + '\n\n'.join(functions(spec, log)) + '\n')


def GenerateUCC(*specs, log=print):
    """Write the module of every spec that is missing or stale (another key); skip the current ones. Each module is
    written to a temporary name and renamed, so a reader never sees half a file. Returns the paths written."""
    os.makedirs(GENERATED_DIR, exist_ok=True)
    init = os.path.join(GENERATED_DIR, '__init__.py')
    if not os.path.exists(init):
        with open(init, 'w') as fh:
            fh.write('"""Generated UCC equations (written on each machine, never committed)."""\n')
    written = []
    for spec in specs:
        if not isinstance(spec, UCCSpec):
            raise TypeError(f'GenerateUCC takes UCCSpec objects, not {type(spec).__name__}')
        if is_current(spec):
            continue
        if log:
            log(f'GenerateUCC: {spec.module_name()}')
        text = module_source(spec, log)
        path = spec.module_path()
        tmp = f'{path}.{os.getpid()}.tmp'
        with open(tmp, 'w') as fh:
            fh.write(text)
        os.replace(tmp, path)
        written.append(path)
    return written
