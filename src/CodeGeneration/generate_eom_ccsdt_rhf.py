"""Codegen script (run once, output committed): the closed-shell IP- and EA-EOM-CCSDT sigma vectors, spin-blocked, in
the factorization the device code runs.

The equations are those of generate_eom_ccsdt (the same IP_BRA / EA_BRA projectors, pdaggerq, spin integration), taken
with the full similarity transform e^{-T} H e^{T}, T = T1 + T2 + T3: the matrix <I| Hbar |J> on 1h + 2h1p + 3h2p (IP)
or 1p + 2p1h + 3p2h (EA), right eigenvectors. With the converged CCSDT amplitudes this is IP-/EA-EOM-CCSDT; with
T3 = 0 it is the (2, 3h-2p) / (2, 3p-2h) truncation. One function per (bra block k, ket block l, spin block).

Spin blocks (closed shell: the beta blocks of the ground state equal the alpha ones and are passed in by the caller).
The ion carries one alpha electron removed (IP, Ms = -1/2) or added (EA, Ms = +1/2); the states with the beta electron
are degenerate partners. Axis order as in IP_BRA / EA_BRA, spins per label:
    IP   1h    r1_a      (i: a)
         2h1p  r2_aaa    (a, i, j: a a a)                 antisymmetric in i, j
               r2_bab    (a: b, i: a, j: b)
         3h2p  r3_aaaaa                                   antisymmetric in a, b and in i, j, k
               r3_abaab  (a: a, b: b, i: a, j: a, k: b)   antisymmetric in i, j
               r3_bbabb  (a: b, b: b, i: a, j: b, k: b)   antisymmetric in a, b and in j, k
    EA   1p    r1_a      (a: a)
         2p1h  r2_aaa    (a, b, i: a a a)                 antisymmetric in a, b
               r2_abb    (a: a, b: b, i: b)
         3p2h  r3_aaaaa                                   antisymmetric in a, b, c and in i, j
               r3_aabab  (a: a, b: a, c: b, i: a, j: b)   antisymmetric in a, b
               r3_abbbb  (a: a, b: b, c: b, i: b, j: b)   antisymmetric in b, c and in i, j
Every stored element with its antisymmetry resolved is one determinant.

Factorization (hoisted_sigma_codegen). The contractions are planned at NO_PLAN occupied and NV_PLAN virtual spatial
orbitals, a molecule of acceptor size on a GPU: every amplitude-only tensor and every merged last factor is capped at
MAX_STORED = nv^3 no elements (no nv^4 intermediate: the <vv|vv> terms contract r3 with the stored integrals), every
r-dependent intermediate at MAX_R_INTERMEDIATE, one 3h2p (3p2h) block. T3 is never copied: it enters each term as a
full operand, which the runtime reads block by block from packed storage. The EA functions are passed through
sigma_dedupe, which computes contractions equal up to operand symmetry and relabelling once (the <vv||vv> ladders);
the IP terms are written without that pass, as committed (it would merge one pair of the 3h2p block and move a
sum's rounding).

Run: python -m src.CodeGeneration.generate_eom_ccsdt_rhf [ip] [ea]      (both when none is named)
"""
import os
import re
import sys
import time

from src.CodeGeneration.codegen_common import CC_OUT_DIR, write_source
from src.CodeGeneration.generate_eom_ccsdt import EA_BRA, IP_BRA
from src.CodeGeneration.hoisted_sigma_codegen import Intermediates, emit_sigma
from src.CodeGeneration.pdaggerq_interface import OCC_LETTERS, pq_helper
from src.CodeGeneration.sigma_dedupe import dedupe_function

OUT_DIR = os.path.join(CC_OUT_DIR, 'ccsdt', 'generated', 'ip_ea_rhf')
NO_PLAN, NV_PLAN = 20, 184
MAX_STORED = NV_PLAN ** 3 * NO_PLAN

AMP_ARGS = ['t1_aa', 't1_bb', 't2_aaaa', 't2_abab', 't2_bbbb', 't3_aaaaaa', 't3_aabaab', 't3_abbabb', 't3_bbbbbb',
            'f_aa', 'f_bb', 'g_aaaa', 'g_abab', 'g_bbbb', 'o', 'v']

# bra class k -> {spin: (spin label of each letter, output letters, shape)}
IP_BLOCKS = {
    1: {'a': ({'i': 'a'}, ['i'], '(no,)')},
    2: {'aaa': ({'a': 'a', 'i': 'a', 'j': 'a'}, ['a', 'i', 'j'], '(nv,no,no)'),
        'bab': ({'a': 'b', 'i': 'a', 'j': 'b'}, ['a', 'i', 'j'], '(nv,no,no)')},
    3: {'aaaaa': ({'a': 'a', 'b': 'a', 'i': 'a', 'j': 'a', 'k': 'a'}, ['a', 'b', 'i', 'j', 'k'], '(nv,nv,no,no,no)'),
        'abaab': ({'a': 'a', 'b': 'b', 'i': 'a', 'j': 'a', 'k': 'b'}, ['a', 'b', 'i', 'j', 'k'], '(nv,nv,no,no,no)'),
        'bbabb': ({'a': 'b', 'b': 'b', 'i': 'a', 'j': 'b', 'k': 'b'}, ['a', 'b', 'i', 'j', 'k'], '(nv,nv,no,no,no)')},
}
EA_BLOCKS = {
    1: {'a': ({'a': 'a'}, ['a'], '(nv,)')},
    2: {'aaa': ({'a': 'a', 'b': 'a', 'i': 'a'}, ['a', 'b', 'i'], '(nv,nv,no)'),
        'abb': ({'a': 'a', 'b': 'b', 'i': 'b'}, ['a', 'b', 'i'], '(nv,nv,no)')},
    3: {'aaaaa': ({'a': 'a', 'b': 'a', 'c': 'a', 'i': 'a', 'j': 'a'}, ['a', 'b', 'c', 'i', 'j'], '(nv,nv,nv,no,no)'),
        'aabab': ({'a': 'a', 'b': 'a', 'c': 'b', 'i': 'a', 'j': 'b'}, ['a', 'b', 'c', 'i', 'j'], '(nv,nv,nv,no,no)'),
        'abbbb': ({'a': 'a', 'b': 'b', 'c': 'b', 'i': 'b', 'j': 'b'}, ['a', 'b', 'c', 'i', 'j'], '(nv,nv,nv,no,no)')},
}

_HEADER = ("# GENERATED CODE -- do not edit by hand.\n"
           "# Closed-shell {sector}-EOM-CCSDT sigma vector on the spin-blocked {manifold} manifold, right eigenvectors "
           "of\n"
           "# e^{{-T}} H e^{{T}} with T = T1 + T2 + T3. Amplitude-only intermediates are built once per ground state\n"
           "# (build_intermediates); each sigma block (k, l) reads the trial block l. Contractions equal up to the\n"
           "# antisymmetry of their operands are evaluated once and accumulated with signed permutations (pacc).\n"
           "# Spin blocks and conventions: src/SingleReference/CC/ccsdt/eom/ip_ea_restricted.py.\n")
_IMPORTS = ("import numpy as np\n\n"
            "from src.Base.utils.cached_einsum import einsum\n"
            "from src.SingleReference.CC.parallel_accum import pacc\n\n\n")

# sector -> bra projectors, spin blocks, operator type, name stem, r-dependent intermediate cap (one 3-block), the
# sigma_dedupe pass, the manifold in the header, the module written
SECTORS = {
    'ip': dict(bra=IP_BRA, blocks=IP_BLOCKS, stem='ipeom_ccsdt_sigma', dedupe=False, manifold='1h + 2h1p + 3h2p',
               max_r=NV_PLAN ** 2 * NO_PLAN ** 3, module='ip_eom_ccsdt_terms.py'),
    'ea': dict(bra=EA_BRA, blocks=EA_BLOCKS, stem='eaeom_ccsdt_sigma', dedupe=True, manifold='1p + 2p1h + 3p2h',
               max_r=NV_PLAN ** 3 * NO_PLAN ** 2, module='ea_eom_ccsdt_terms.py'),
}


def r_args(blocks):
    """Trial-vector arguments per ket class l: r{l}_{spin} of every spin block of that class."""
    return {l: [f'r{l}_{s}' for s in blocks[l]] for l in blocks}


def _dims(c):
    return NO_PLAN if c in OCC_LETTERS else NV_PLAN


def _hbar_pq(bra, right, op_type):
    """<bra| e^{-T} (F + V) e^{T} |right> with T = T1 + T2 + T3, the right operators of type IP or EA."""
    pq = pq_helper('fermi')
    pq.set_right_operators_type(op_type)
    pq.set_left_operators([bra])
    pq.set_right_operators([right])
    for h in ('f', 'v'):
        pq.add_st_operator(1.0, [h], ['t1', 't2', 't3'])
    pq.simplify()
    return pq


def generate_sector(sector, log=print):
    """Function sources of one sector: build_intermediates, then every sigma block (k, l, spin)."""
    spec = SECTORS[sector]
    blocks, rargs = spec['blocks'], r_args(spec['blocks'])
    funcs, inters, cost = [], Intermediates(), {}
    t0 = time.time()
    for k in (1, 2, 3):
        for l in (1, 2, 3):
            pq = _hbar_pq(spec['bra'][k], [f'r{l}'], sector.upper())
            for spin, (labels, out_idx, shape) in blocks[k].items():
                terms = pq.strings(spin_labels=labels)
                used = {m.group(0) for t in terms for f in t[1:] for m in [re.match(r'r\d_[ab]+', f)] if m}
                if not used <= set(rargs[l]):
                    raise ValueError(f'block {k}{l} {spin}: trial-vector blocks {used - set(rargs[l])} not stored')
                name = f"{spec['stem']}{k}{l}_{spin}"
                src, c, ngroups = emit_sigma(terms, 'sigma', out_idx, shape, name, rargs[l] + AMP_ARGS, (k, l),
                                             inters, _dims, MAX_STORED, spec['max_r'], max_merged=MAX_STORED,
                                             free_dead=True)
                nmerged = 0
                if spec['dedupe']:
                    src, nmerged = dedupe_function(src)
                funcs.append(src)
                cost[(k, l, spin)] = c
                log(f'{name}: {len(terms)} terms, {ngroups} patterns, {nmerged} merged by symmetry, planned cost '
                    f'{c:.2e} [{time.time() - t0:.0f} s]')
            pq.clear()
    build = ["def build_intermediates(blocks, " + ', '.join(AMP_ARGS) + "):",
             '    """Amplitude-only intermediates of the sigma blocks (k, l) in `blocks`."""',
             "    I = {}"] + inters.build_lines() + ["    return I", ""]
    log(f'{len(inters.defs)} hoisted and {len(inters.merged_defs)} merged intermediates; planned cost per call '
        f'{sum(cost.values()):.2e}')
    return ["\n".join(build)] + funcs


def write_sector(sector, out_dir=None, log=print):
    """Generate one sector and write its module (committed name, header and imports) into out_dir."""
    spec = SECTORS[sector]
    path = os.path.join(OUT_DIR if out_dir is None else out_dir, spec['module'])
    text = (_HEADER.format(sector=sector.upper(), manifold=spec['manifold']) + _IMPORTS
            + "\n\n".join(generate_sector(sector, log)) + "\n")
    return write_source(path, text, package_init=True)


if __name__ == '__main__':
    for s in sys.argv[1:] or list(SECTORS):
        write_sector(s)
