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

IMPORTS = EINSUM_IMPORTS + "from src.SingleReference.CC.parallel_accum import pacc\n"


def _shape(n_vir, n_occ):
    """'(nv,...,no,...)' of an array with these axes ('()' for a scalar)."""
    dims = ['nv'] * n_vir + ['no'] * n_occ
    if not dims:
        return '()'
    return '(' + ','.join(dims) + (',)' if len(dims) == 1 else ')')


def element_terms(kind, bra_class, ket_class, spec):
    """Engine terms and output labels of a ground-state element ('ground', excitation rank n, None) or a cation
    block ('ion', bra class k, ket class l)."""
    ranks = tuple(range(1, spec.rank + 1))
    labels = engine.Labels()
    if kind == 'ground':
        bra, out = engine.ground_bra(bra_class, labels) if bra_class else ([], [])
        ket = None
    else:
        bra, out = engine.ip_bra(bra_class, labels)
        ket = engine.ip_ket(ket_class, labels)
    terms = engine.hbar_element(bra, ket, spec.bch, ranks, labels, set(labels.name))
    return out, engine.to_strings(terms, labels)


def amplitude_arguments(spec):
    """Argument names of every generated function after the trial vector: t_1..t_r, l_1..l_r (l_n = t_n^dagger in
    (occ.., vir..) order), f, g, and the occupied and virtual slices o, v."""
    ranks = range(1, spec.rank + 1)
    return [f't{n}' for n in ranks] + [f'l{n}' for n in ranks] + ['f', 'g', 'o', 'v']


def restricted_arguments(spec):
    """Argument names of the restricted functions after the trial-vector blocks: every stored t_n block, its l_n
    block (occ.., vir..), f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v."""
    ranks = range(1, spec.rank + 1)
    t = [f't{n}_{p}' for n in ranks for p in spin_blocks(n, n, False)]
    l = [f'l{n}_{p[n:]}{p[:n]}' for n in ranks for p in spin_blocks(n, n, False)]
    return t + l + ['f_aa', 'f_bb', 'g_aaaa', 'g_abab', 'g_bbbb', 'o', 'v']


def _shape_of(labels):
    """'(no,nv,...)' of an array with these whole labels as axes (occupied by the leading letter)."""
    dims = ['no' if x in OCC_LETTERS else 'nv' for x in labels]
    return '(' + ','.join(dims) + (',)' if len(dims) == 1 else ')')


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
    for n in range(spec.rank + 1):
        out, terms = element_terms('ground', n, None, spec)
        name = 'energy' if n == 0 else f'residual{n}'
        funcs.append(assemble_function(name, amp, 'res', _shape(n, n), terms, out, accumulator='pacc'))
        note(f'{name}: {len(terms)} terms')
    inters = Intermediates()
    no, nv = PLAN_SPIN_ORBITAL

    def dims(c):
        return no if c in OCC_LETTERS else nv
    for k in range(1, spec.kmax + 1):
        for l in range(1, spec.kmax + 1):
            out, terms = element_terms('ion', k, l, spec)
            src, cost, ngroups = emit_sigma(terms, 'sigma', out, _shape(k - 1, k), f'sigma{k}{l}', [f'r{l}'] + amp,
                                            (k, l), inters, dims, nv ** 4, no ** 4 * nv ** 2, shape_source='t1',
                                            free_dead=True)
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
    for n in range(spec.rank + 1):
        out, terms = element_terms('ground', n, None, spec)
        for pat in (spin_blocks(n, n, False) if n else ['']):
            st = spin_integration.integrate(terms, dict(zip(out, pat)))
            name = 'energy' if n == 0 else f'residual{n}_{pat}'
            funcs.append(assemble_function(name, amp, 'res', _shape(n, n), st, out, shape_source='t1_aa',
                                           accumulator='pacc'))
            note(f'{name}: {len(st)} terms')
    inters = Intermediates()
    no, nv = PLAN_RESTRICTED

    def dims(c):
        return no if c in OCC_LETTERS else nv
    for k in range(1, spec.kmax + 1):
        for l in range(1, spec.kmax + 1):
            out, terms = element_terms('ion', k, l, spec)
            rargs = [f'r{l}_{p}' for p in spin_blocks(l - 1, l, True)]
            for pat in spin_blocks(k - 1, k, True):
                st = spin_integration.integrate(terms, dict(zip(out, pat)))
                name = f'sigma{k}{l}_{pat}'
                src, cost, ngroups = emit_sigma(st, 'sigma', out, _shape(k - 1, k), name, rargs + amp, (k, l), inters,
                                                dims, nv ** 4, no ** 4 * nv ** 2, shape_source='t1_aa', free_dead=True)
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
                st = spin_integration.integrate(terms, dict(zip(out, pat)))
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
                        st = spin_integration.integrate(terms, spins)
                        name = f"{kind}_{sector}{k}_{'o' if space == engine.OCC else 'v'}_{pat}"
                        funcs.append(assemble_function(name, amp, 'res', _shape_of(out), st, out,
                                                       shape_source='t1_aa', accumulator='pacc'))
                        note(f'{name}: {len(st)} terms')
    for sp in (engine.OCC, engine.VIR):
        for sq in (engine.OCC, engine.VIR):
            out, terms = dyson.density_block(sp, sq, spec.bch, ranks)
            st = spin_integration.integrate(terms, {out[0]: 'a', out[1]: 'a'})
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
