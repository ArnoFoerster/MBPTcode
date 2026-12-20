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
are emitted by assemble_function, the sigma blocks by hoisted_sigma_codegen.emit_sigma. No term goes through pdaggerq.

    from src.SingleReference.CC.ucc.cache import UCCSpec
    from src.CodeGeneration.ucc.generate import GenerateUCC
    GenerateUCC(UCCSpec(rank=2, bch=3, kmax=3))

The bare variant (truncation='bare33') holds only sigma33_<pattern>, the 3h2p-3h2p block of the untransformed
Hamiltonian (the cheap first stage of IPUCC's two-step root search), with the same arguments as the full module.

IP-UCC3 (truncation='ucc3') keeps every term of UCCSDT[M=4] (no singles amplitude) only through the perturbation
order a fourth-order principal IP needs, counting UCC3_FACTOR_ORDER per factor: the ground state through
UCC3_GROUND_CAPS (energy0/2/4, the energy through orders 0, 2 and 4, which the diagonal cation blocks subtract through
their own order; residual1 is the singles condition of the orbital rotation), the cation blocks through
UCC3_BLOCK_CAP. The engine drops a term as soon as its order passes the cap, so the M = 4 expansion stays small.

GenerateUCC writes into src/SingleReference/CC/ucc/generated/ (gitignored) every module that is missing or carries
another key, and skips the current ones.

Every function comes from one work unit (a ground function set, one spin pattern of a sigma block, an orbital row set,
a density block), each with its own intermediates; the assembler numbers the intermediates of all units in the serial
order, so GenerateUCC(spec, workers=n) runs the units in a process pool and writes the same text for any n. On
platforms that start workers by spawning (macOS), call it under `if __name__ == '__main__':`. The variants with a
3h2p block at four or more nested commutators (packaged) are written as a package: one part file per unit and a top
file with the key, which imports a part when one of its functions or intermediates is first needed, so the compile
peak is that of the largest part instead of the whole module.
"""
import glob
import os
import re
import sys
import time

from src.CodeGeneration.codegen_common import EINSUM_IMPORTS, generated_header
from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS, assemble_function
from src.CodeGeneration.ucc import commutator_engine as engine
from src.CodeGeneration.ucc import dyson
from src.CodeGeneration.ucc import spin as spin_integration
from src.CodeGeneration.hoisted_sigma_codegen import Intermediates, emit_sigma, set_literal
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

#: Coefficients of the emitted sigma blocks and merged intermediates: 17 significant digits, every float64 exactly
UCC_COEF_FORMAT = '.17g'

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
    # the bare 3h2p block: H itself, no nested commutator
    bch = 0 if spec.truncation == 'bare33' else spec.bch
    terms = engine.hbar_element(bra, ket, bch, ranks, labels, set(labels.name), **order)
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


# ---------------------------------------------------------------------------------------------------------------------
# Work units. Every function of a module comes from one unit; the units run one after another or in a process pool, and
# the assembler numbers the intermediates of every unit in the serial order, so the module text does not depend on the
# number of workers.

def units(spec):
    """(engine jobs, units) of spec in the serial order of the module. An engine job ('ion' or 'ea', k, l) computes the
    terms of one block once for all its spin patterns; a unit is one ground function set, one sigma block (one spin
    pattern when restricted), one orbital row set or one density block."""
    if spec.dyson:
        classes = range(2, spec.kmax + 1)
        jobs = [('ea', k, l) for k in classes for l in classes]
        out = [('sigma_ea', k, l, pat) for k in classes for l in classes for pat in attachment_blocks(k)]
        out += [('row', kind, sector, k, space) for kind in ('srow', 'urow') for sector in ('ea', 'ip')
                for k in classes for space in (engine.OCC, engine.VIR)]
        out += [('dgamma', sp, sq) for sp in (engine.OCC, engine.VIR) for sq in (engine.OCC, engine.VIR)]
        return jobs, out
    if spec.truncation == 'bare33':
        return [('ion', 3, 3)], [('sigma', 3, 3, pat) for pat in spin_blocks(2, 3, True)]
    out = [('ground', name, n, cap) for name, n, cap in ground_elements(spec)]
    pairs = [(k, l) for k in range(1, spec.kmax + 1) for l in range(1, spec.kmax + 1)]
    if spec.spin != 'restricted':
        return [], out + [('sigma', k, l, None) for k, l in pairs]
    return ([('ion', k, l) for k, l in pairs],
            out + [('sigma', k, l, pat) for k, l in pairs for pat in spin_blocks(k - 1, k, True)])


def engine_job(spec, job):
    """(output labels, terms) of an engine job."""
    kind, k, l = job
    if kind == 'ea':
        return dyson.attachment_block(k, l, spec.bch, tuple(range(1, spec.rank + 1)))
    return element_terms('ion', k, l, spec, block_cap(spec, k, l))


def _dims(plan):
    no, nv = plan

    def dims(c):
        return no if c in OCC_LETTERS else nv
    return dims


def run_unit(spec, unit, block_terms=None):
    """Sources of one unit, with its own Intermediates: dict(sources, notes, defs [(key, name, blocks)], merged
    [(name, contribs, block)], seconds). block_terms: the engine job's (output labels, terms) of a sigma unit of a
    restricted or Dyson spec."""
    t0 = time.time()
    kind = unit[0]
    sources, notes = [], []
    inters = Intermediates(coef_format=UCC_COEF_FORMAT)
    if kind == 'ground':
        _, base, n, cap = unit
        out, terms = element_terms('ground', n, None, spec, cap)
        if spec.spin == 'restricted':
            amp = restricted_arguments(spec)
            for pat in (spin_blocks(n, n, False) if n else ['']):
                st = spin_integration.integrate(terms, dict(zip(out, pat)), merge=_merges(spec))
                name = f'{base}_{pat}' if n else base
                sources.append(assemble_function(name, amp, 'res', _shape(n, n), st, out,
                                                 shape_source=shape_source(spec), accumulator='pacc'))
                notes.append(f'{name}: {len(st)} terms')
        else:
            sources.append(assemble_function(base, amplitude_arguments(spec), 'res', _shape(n, n), terms, out,
                                             shape_source=shape_source(spec), accumulator='pacc'))
            notes.append(f'{base}: {len(terms)} terms')
    elif kind == 'sigma' and spec.spin != 'restricted':
        _, k, l, _ = unit
        no, nv = PLAN_SPIN_ORBITAL
        out, terms = element_terms('ion', k, l, spec, block_cap(spec, k, l))
        src, cost, ngroups = emit_sigma(terms, 'sigma', out, _shape(k - 1, k), f'sigma{k}{l}',
                                        [f'r{l}'] + amplitude_arguments(spec), (k, l), inters,
                                        _dims(PLAN_SPIN_ORBITAL), nv ** 4, no ** 4 * nv ** 2,
                                        shape_source=shape_source(spec), free_dead=True, tree_order=False)
        sources.append(src)
        notes.append(f'sigma{k}{l}: {len(terms)} terms, {ngroups} contraction groups, planned cost {cost:.2e}')
    elif kind in ('sigma', 'sigma_ea'):
        _, k, l, pat = unit
        no, nv = PLAN_RESTRICTED
        out, terms = block_terms
        st = spin_integration.integrate(terms, dict(zip(out, pat)), merge=_merges(spec))
        amp = restricted_arguments(spec)
        if kind == 'sigma':
            name = f'sigma{k}{l}_{pat}'
            args = [f'r{l}_{p}' for p in spin_blocks(l - 1, l, True)] + amp
            src, cost, ngroups = emit_sigma(st, 'sigma', out, _shape(k - 1, k), name, args, (k, l), inters,
                                            _dims(PLAN_RESTRICTED), nv ** 4, no ** 4 * nv ** 2,
                                            shape_source=shape_source(spec), free_dead=True, tree_order=False)
        else:
            name = f'sigma_ea{k}{l}_{pat}'
            args = [f's{l}_{p}' for p in attachment_blocks(l)] + amp
            src, cost, ngroups = emit_sigma(st, 'sigma', out, _shape_of(out), name, args, ('ea', k, l), inters,
                                            _dims(PLAN_RESTRICTED), nv ** 4, no ** 4 * nv ** 2,
                                            shape_source='t1_aa', r_prefix='s', free_dead=True, tree_order=False)
        sources.append(src)
        notes.append(f'{name}: {len(st)} terms, {ngroups} contraction groups, planned cost {cost:.2e}')
    elif kind == 'row':
        _, rkind, sector, k, space = unit
        ranks = tuple(range(1, spec.rank + 1))
        amp = restricted_arguments(spec)
        pats = attachment_blocks(k) if sector == 'ea' else spin_blocks(k - 1, k, True)
        out, terms = dyson.orbital_row(rkind, sector, space, k, spec.bch, ranks)
        for pat in pats:
            spins = dict(zip(out[1:], pat))
            spins[out[0]] = 'a'
            st = spin_integration.integrate(terms, spins, merge=_merges(spec))
            name = f"{rkind}_{sector}{k}_{'o' if space == engine.OCC else 'v'}_{pat}"
            sources.append(assemble_function(name, amp, 'res', _shape_of(out), st, out, shape_source='t1_aa',
                                             accumulator='pacc'))
            notes.append(f'{name}: {len(st)} terms')
    elif kind == 'dgamma':
        _, sp, sq = unit
        out, terms = dyson.density_block(sp, sq, spec.bch, tuple(range(1, spec.rank + 1)))
        st = spin_integration.integrate(terms, {out[0]: 'a', out[1]: 'a'}, merge=_merges(spec))
        name = f"dgamma_{'o' if sp == engine.OCC else 'v'}{'o' if sq == engine.OCC else 'v'}"
        sources.append(assemble_function(name, restricted_arguments(spec), 'res', _shape_of(out), st, out,
                                         shape_source='t1_aa', accumulator='pacc'))
        notes.append(f'{name}: {len(st)} terms')
    else:
        raise ValueError(f'unknown unit {unit}')
    return dict(sources=sources, notes=notes, defs=[(key, d['name'], d['blocks']) for key, d in inters.defs.items()],
                merged=list(inters.merged_defs), seconds=time.time() - t0)


def _unit_weight(unit):
    """Larger first in a pool: the classes of a sigma block (the 3h2p/3p2h blocks are by far the largest)."""
    return unit[1] + unit[2] if unit[0] in ('sigma', 'sigma_ea', 'ea', 'ion') else 0


def _call(args):
    fn, spec, item, extra = args
    return fn(spec, item, extra) if extra is not None else fn(spec, item)


def _map(fn, spec, items, extras, workers):
    """[fn(spec, item[, extra])] in the order of items; with workers > 1 in a process pool, the largest items first."""
    tasks = [(fn, spec, it, ex) for it, ex in zip(items, extras)]
    if workers <= 1 or len(tasks) <= 1:
        return [_call(t) for t in tasks]
    import multiprocessing as mp
    ctx = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn')
    order = sorted(range(len(tasks)), key=lambda n: -_unit_weight(items[n]))
    with ctx.Pool(min(workers, len(tasks)), maxtasksperchild=1) as pool:
        pending = {n: pool.apply_async(_call, (tasks[n],)) for n in order}
        return [pending[n].get() for n in range(len(tasks))]


def _renumber(source, hmap, mmap):
    """Rename I['h<n>'] / I['m<n>'] of a unit's source to the module-wide names."""
    def sub(m):
        name = m.group(1)
        return f"I['{(hmap if name[0] == 'h' else mmap)[name]}']"
    return re.sub(r"I\['([hm]\d+)'\]", sub, source)


def generate_units(spec, log=None, workers=1):
    """(build docstring line, module-wide Intermediates, [(unit, sources)]) of spec. The intermediates of every unit
    are numbered by first appearance in the serial order of the units, so the text is the same for any workers."""
    t0 = time.time()
    jobs, unit_list = units(spec)
    job_terms = dict(zip(jobs, _map(engine_job, spec, jobs, [None] * len(jobs), workers)))
    if log and jobs:
        log(f'engine terms of {len(jobs)} blocks [{time.time() - t0:.0f} s]')
    extras = [job_terms[('ea' if u[0] == 'sigma_ea' else 'ion',) + tuple(u[1:3])]
              if u[0] in ('sigma', 'sigma_ea') and (spec.dyson or spec.spin == 'restricted') else None
              for u in unit_list]
    results = _map(run_unit, spec, unit_list, extras, workers)
    inters = Intermediates(coef_format=UCC_COEF_FORMAT)
    out = []
    for n, (unit, res) in enumerate(zip(unit_list, results)):
        hmap = {}
        for key, name, blocks in res['defs']:
            if key not in inters.defs:
                inters.defs[key] = dict(name=f'h{len(inters.defs)}', blocks=set(), owner=n)
            inters.defs[key]['blocks'] |= blocks
            hmap[name] = inters.defs[key]['name']
        mmap = {}
        for name, contribs, block in res['merged']:
            mmap[name] = inters.merged(contribs, block, owner=n)
        out.append((unit, [_renumber(s, hmap, mmap) for s in res['sources']]))
        if log:
            for note in res['notes']:
                log(f"{note} [unit {res['seconds']:.0f} s]")
    if log:
        log(f'{spec.module_name()}: {len(unit_list)} units [{time.time() - t0:.0f} s]')
    ea_doc = "    \"\"\"Amplitude-only intermediates of the attachment blocks ('ea', k, l) in `blocks`.\"\"\""
    doc = ea_doc if spec.dyson else '    """Amplitude-only intermediates of the sigma blocks (k, l) in `blocks`."""'
    return doc, inters, out


def functions(spec, log=None, workers=1):
    """Source of every function of the module of spec (build_intermediates first)."""
    doc, inters, out = generate_units(spec, log, workers)
    amp = restricted_arguments(spec) if (spec.dyson or spec.spin == 'restricted') else amplitude_arguments(spec)
    build = (['def build_intermediates(blocks, ' + ', '.join(amp) + '):', doc, '    I = {}'] + inters.build_lines()
             + ['    return I', ''])
    return ['\n'.join(build)] + [s for _, sources in out for s in sources]


def _header(spec):
    return generated_header('ucc/generate.py', f'UCC self-energy equations, variant {spec.module_name()}.',
                            spec.key_line()[2:])


def module_source(spec, log=None, workers=1):
    """The complete module of spec: header with the key line, imports, UCC_KEY, functions."""
    body = '\n\n'.join(functions(spec, log, workers))
    return _header(spec) + IMPORTS + f'\nUCC_KEY = {spec.key_line()!r}\n\n\n' + body + '\n'


def packaged(spec):
    """Whether the module of spec is written as a package of part files (one per unit), imported on first use: the
    variants with a 3h2p block at four or more nested commutators, whose single file would not compile in memory."""
    return spec.bch >= 4 and spec.kmax >= 3 and spec.truncation == 'full'


PACKAGE_LOADER = '''
_DIR = os.path.dirname(os.path.abspath(__file__))


def _part(suffix):
    """The part module of this variant (loaded once, its key checked)."""
    name = f'{__name__}__{suffix}'
    module = sys.modules.get(name)
    if module is None or getattr(module, 'UCC_KEY', None) != UCC_KEY:
        path = os.path.join(_DIR, f'{_BASE}__{suffix}.py')
        loader_spec = importlib.util.spec_from_file_location(name, path)
        if loader_spec is None or not os.path.exists(path):
            raise ImportError(f'{_BASE}: part {suffix} is missing; rewrite the module')
        module = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(module)
        if getattr(module, 'UCC_KEY', None) != UCC_KEY:
            raise ImportError(f'{_BASE}: part {suffix} does not carry the key of this module; rewrite the module')
        sys.modules[name] = module
    return module


def __getattr__(name):
    if name in _PARTS:
        fn = getattr(_part(_PARTS[name]), name)
        globals()[name] = fn
        return fn
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
'''


def package_sources(spec, log=None, workers=1):
    """{file suffix ('' for the top file, 'p<nnn>' for a part): text} of a packaged module. The top file holds the
    key, the function -> part map and build_intermediates, which runs the build of every part whose blocks are
    requested; each part holds its unit's functions and the intermediates first used by that unit."""
    doc, inters, out = generate_units(spec, log, workers)
    amp = restricted_arguments(spec)
    head = _header(spec) + IMPORTS + f'\nUCC_KEY = {spec.key_line()!r}\n'
    files, parts, builds = {}, {}, []
    for n, (unit, sources) in enumerate(out):
        suffix = f'p{n:03d}'
        lines = inters.build_lines(owner=n)
        guards = set(b for (key, d) in inters.defs.items() if d['owner'] == n for b in d['blocks'])
        guards |= set(block for (name, _, block), owner in zip(inters.merged_defs, inters.merged_owner) if owner == n)
        build = ['def build_into(I, blocks, ' + ', '.join(amp) + '):',
                 '    """Add the intermediates of this part used by the blocks in `blocks` to I."""'] + lines + ['']
        files[suffix] = head + '\n\n' + '\n\n'.join(['\n'.join(build)] + sources) + '\n'
        for src in sources:
            parts[re.match(r'def (\w+)\(', src).group(1)] = suffix
        if guards:
            builds.append((suffix, guards))
    top = [_header(spec) + 'import importlib.util\nimport os\nimport sys\n',
           f'UCC_KEY = {spec.key_line()!r}',
           f'_BASE = {spec.module_name()!r}',
           '#: function name -> part file suffix',
           '_PARTS = {' + ', '.join(f'{k!r}: {v!r}' for k, v in parts.items()) + '}',
           '#: (part, blocks whose intermediates it builds)',
           '_BUILDS = (' + ''.join(f'({s!r}, {set_literal(sorted(g))}), ' for s, g in builds) + ')',
           PACKAGE_LOADER,
           '',
           'def build_intermediates(blocks, ' + ', '.join(amp) + '):',
           doc,
           '    I = {}',
           '    for suffix, guards in _BUILDS:',
           '        if blocks & guards:',
           '            _part(suffix).build_into(I, blocks, ' + ', '.join(amp) + ')',
           '    return I',
           '']
    files[''] = '\n'.join(top)
    return files


def _write(path, text):
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as fh:
        fh.write(text)
    os.replace(tmp, path)


def GenerateUCC(*specs, log=print, workers=1):
    """Write the module of every spec that is missing or stale (another key); skip the current ones. Each file is
    written to a temporary name and renamed, so a reader never sees half a file; a packaged module (packaged) writes
    its parts first and its top file, which carries the key, last. workers > 1 runs the work units in a process
    pool (same text). Returns the paths written."""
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
        path = spec.module_path()
        if packaged(spec):
            files = package_sources(spec, log, workers)
            stem = path[:-len('.py')]
            for old in glob.glob(f'{stem}__p*.py'):
                if os.path.basename(old)[len(os.path.basename(stem)) + 2:-3] not in files:
                    os.remove(old)
            for suffix, text in files.items():
                if suffix:
                    _write(f'{stem}__{suffix}.py', text)
                    written.append(f'{stem}__{suffix}.py')
            _write(path, files[''])
        else:
            _write(path, module_source(spec, log, workers))
        written.append(path)
    return written
