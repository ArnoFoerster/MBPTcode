# GENERATED CODE -- do not edit by hand.
# Closed-shell EA-EOM-CCSDT sigma vector on the spin-blocked 1p + 2p1h + 3p2h manifold, right eigenvectors of
# e^{-T} H e^{T} with T = T1 + T2 + T3. Amplitude-only intermediates are built once per ground state
# (build_intermediates); each sigma block (k, l) reads the trial block l. Contractions equal up to the
# antisymmetry of their operands are evaluated once and accumulated with signed permutations (pacc).
# Spin blocks and conventions: src/SingleReference/CC/ccsdt/eom/ip_ea_restricted.py.
import numpy as np

from src.Base.utils.cached_einsum import einsum
from src.SingleReference.CC.parallel_accum import pacc


def build_intermediates(blocks, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v):
    """Amplitude-only intermediates of the sigma blocks (k, l) in `blocks`."""
    I = {}
    if blocks & {(3, 1)}:
        I['h0'] = einsum('iabc,bj->iacj', g_aaaa[o, v, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h1'] = einsum('ijab,aj->ib', g_aaaa[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h2'] = einsum('ijab,bj->ia', g_abab[o, o, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1), (3, 2)}:
        I['h3'] = einsum('ijab,ak->ijbk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h4'] = einsum('aibc,cj->aibj', g_abab[v, o, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1)}:
        I['h5'] = einsum('iabc,cj->iabj', g_abab[o, v, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1), (3, 2)}:
        I['h6'] = einsum('ijab,bk->ijak', g_abab[o, o, v, v], t1_bb, optimize=True)
    if blocks & {(3, 2)}:
        I['h7'] = einsum('ijab,ak->ijbk', g_abab[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 2)}:
        I['h8'] = einsum('ijab,ak->ijbk', g_bbbb[o, o, v, v], t1_bb, optimize=True)
    if (1, 1) in blocks:
        _m = 1 * einsum('ii->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('ii->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('ib,bi->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('ib,bi->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('ijij->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('ijij->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('ijij->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('ijij->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('ijbc,bcij->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('ijbc,bj,ci->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('ijbc,bi,cj->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('ijbc,cj,bi->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('ijbc,bj,ci->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m0'] = _m
        del _m
    if (1, 1) in blocks:
        _m = 1 * einsum('ab->ab', f_aa[v, v], optimize=True)
        _m += -1 * einsum('ib,ai->ab', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('iacb,ci->ab', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('aibc,ci->ab', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('ijcb,caij->ab', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('ijbc,acij->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('ijbc,acij->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('ijcb,ai,cj->ab', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('ijbc,ai,cj->ab', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m1'] = _m
        del _m
    if (1, 2) in blocks:
        _m = -1 * einsum('ib->bi', f_aa[o, v], optimize=True)
        _m += 1 * einsum('ijcb,cj->bi', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('ijbc,cj->bi', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m2'] = _m
        del _m
    if (1, 2) in blocks:
        _m = 1 * einsum('ib->bi', f_bb[o, v], optimize=True)
        _m += 1 * einsum('jicb,cj->bi', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('ijcb,cj->bi', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m3'] = _m
        del _m
    if (1, 2) in blocks:
        _m = -0.5 * einsum('iabc->abci', g_aaaa[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('ijbc,aj->abci', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m4'] = _m
        del _m
    if (1, 2) in blocks:
        _m = 0.5 * einsum('aibc->abci', g_abab[v, o, v, v], optimize=True)
        _m += 0.5 * einsum('aibc->abci', g_abab[v, o, v, v], optimize=True)
        _m += -0.5 * einsum('jibc,aj->abci', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('jibc,aj->abci', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m5'] = _m
        del _m
    if (1, 3) in blocks:
        _m = -0.25 * einsum('ijbc->bcij', g_abab[o, o, v, v], optimize=True)
        _m += -0.25 * einsum('ijbc->bcij', g_abab[o, o, v, v], optimize=True)
        I['m6'] = _m
        del _m
    if (1, 3) in blocks:
        _m = 0.25 * einsum('ijbc->bcij', g_abab[o, o, v, v], optimize=True)
        _m += 0.25 * einsum('ijbc->bcij', g_abab[o, o, v, v], optimize=True)
        I['m7'] = _m
        del _m
    if (2, 1) in blocks:
        _m = -1 * einsum('ai->ai', f_aa[v, o], optimize=True)
        _m += 1 * einsum('ji,aj->ai', f_aa[o, o], t1_aa, optimize=True)
        _m += -1 * einsum('ac,ci->ai', f_aa[v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jc,caij->ai', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('jc,acij->ai', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('jc,aj,ci->ai', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('jaci,cj->ai', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ajic,cj->ai', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('jkci,cajk->ai', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('jkic,acjk->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('jkic,acjk->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('jacd,cdij->ai', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('ajcd,cdij->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('ajcd,cdij->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('jkcd,cdaijk->ai', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.25 * einsum('jkcd,cadijk->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('jkcd,cadijk->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('jkcd,acdijk->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('jkcd,acdijk->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('jkcd,adcijk->ai', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('jkcd,daij,ck->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,caij,dk->ai', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('jkcd,adik,cj->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,adij,ck->ai', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('jkcd,dajk,ci->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('jkcd,adjk,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('jkcd,adjk,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('jkcd,ak,cdij->ai', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('jkcd,aj,cdik->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('jkcd,aj,cdik->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('jkci,aj,ck->ai', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('jkic,aj,ck->ai', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('jacd,cj,di->ai', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('ajcd,dj,ci->ai', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,aj,ck,di->ai', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,aj,dk,ci->ai', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m8'] = _m
        del _m
    if (2, 1) in blocks:
        _m = 1 * einsum('jc,abij->abci', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('abci->abci', g_aaaa[v, v, v, o], optimize=True)
        _m += -1 * einsum('abdc,di->abci', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('jkci,abjk->abci', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('jkdc,dabijk->abci', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('jkcd,badijk->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('jkcd,badijk->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('jkdc,abij,dk->abci', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,abij,dk->abci', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('jkdc,abjk,di->abci', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('jkci,ak,bj->abci', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('jkdc,ak,bj,di->abci', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m9'] = _m
        del _m
    if (2, 1) in blocks:
        _m = 1 * einsum('jaci,bj->abci', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('jadc,dbij->abci', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('ajcd,bdij->abci', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkdc,ak,dbij->abci', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('jkcd,aj,bdik->abci', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('jadc,bj,di->abci', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m10'] = _m
        del _m
    if (2, 1) in blocks:
        _m = 1 * einsum('bi->bi', f_bb[v, o], optimize=True)
        _m += -1 * einsum('ji,bj->bi', f_bb[o, o], t1_bb, optimize=True)
        _m += 1 * einsum('bc,ci->bi', f_bb[v, v], t1_bb, optimize=True)
        _m += 1 * einsum('jc,cbji->bi', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('jc,cbij->bi', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('jc,bj,ci->bi', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('jbci,cj->bi', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('jbci,cj->bi', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkci,cbjk->bi', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkci,cbjk->bi', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkci,cbjk->bi', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('jbcd,cdji->bi', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('jbcd,cdji->bi', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jbcd,cdij->bi', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.25 * einsum('jkcd,cdbkji->bi', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('jkcd,cdbjik->bi', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('jkcd,cdbjki->bi', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('jkcd,cdbjik->bi', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('jkcd,cdbjki->bi', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('jkcd,cdbijk->bi', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('jkcd,dbji,ck->bi', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,cbji,dk->bi', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('jkcd,dbik,cj->bi', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,dbij,ck->bi', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('jkcd,cbjk,di->bi', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('jkcd,cbjk,di->bi', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,dbjk,ci->bi', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('jkcd,bk,cdji->bi', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('jkcd,bk,cdji->bi', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('jkcd,bk,cdij->bi', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('jkci,bk,cj->bi', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('jkci,bj,ck->bi', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('jbcd,cj,di->bi', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('jbcd,cj,di->bi', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('jkcd,bk,cj,di->bi', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('jkcd,bj,ck,di->bi', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m11'] = _m
        del _m
    if (2, 1) in blocks:
        _m = -1 * einsum('jc,abji->abci', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('abci->abci', g_abab[v, v, v, o], optimize=True)
        _m += -1 * einsum('ajci,bj->abci', g_abab[v, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('jbci,aj->abci', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('abcd,di->abci', g_abab[v, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('jkci,abjk->abci', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('jkci,abjk->abci', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('jadc,dbji->abci', g_aaaa[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('ajcd,dbij->abci', g_abab[v, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('jbcd,adji->abci', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('jkdc,dabkji->abci', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('jkcd,adbjik->abci', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('jkcd,adbjki->abci', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('jkdc,abji,dk->abci', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,abji,dk->abci', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,abjk,di->abci', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,abjk,di->abci', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('jkdc,ak,dbji->abci', g_aaaa[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('jkcd,aj,dbik->abci', g_abab[o, o, v, v], t1_aa, t2_bbbb, optimize=True)
        _m += 1 * einsum('jkcd,adji,bk->abci', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('jkci,aj,bk->abci', g_abab[o, o, v, o], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('ajcd,bj,di->abci', g_abab[v, o, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('jbcd,aj,di->abci', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('jkcd,aj,bk,di->abci', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m12'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('jj->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('jj->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('jc,cj->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jc,cj->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkjk->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('jkcd,ck,dj->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('jkcd,cj,dk->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,dk,cj->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('jkcd,ck,dj->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m13'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('ji->ij', f_aa[o, o], optimize=True)
        _m += -1 * einsum('jc,ci->ij', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkci,ck->ij', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('jkic,ck->ij', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkcd,cdik->ij', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('jkcd,cdik->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkcd,cdik->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkcd,ck,di->ij', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,dk,ci->ij', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m14'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('ac->ac', f_aa[v, v], optimize=True)
        _m += -1 * einsum('jc,aj->ac', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jadc,dj->ac', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('ajcd,dj->ac', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkdc,dajk->ac', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('jkcd,adjk->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkcd,adjk->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkdc,aj,dk->ac', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,aj,dk->ac', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m15'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('jaci->acij', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('jkci,ak->acij', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('jadc,di->acij', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkdc,daik->acij', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('jkcd,adik->acij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkdc,ak,di->acij', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m16'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('ajic->acij', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('kjic,ak->acij', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('ajdc,di->acij', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kjdc,daik->acij', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('jkdc,adik->acij', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kjdc,ak,di->acij', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m17'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        I['m18'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('jj->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('jj->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('jc,cj->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jc,cj->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkjk->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkcd,cdjk->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('jkcd,ck,dj->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('jkcd,cj,dk->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,dk,cj->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('jkcd,ck,dj->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m19'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('ji->ij', f_bb[o, o], optimize=True)
        _m += -1 * einsum('jc,ci->ij', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('kjci,ck->ij', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('jkci,ck->ij', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('kjcd,cdki->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kjcd,cdki->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkcd,cdik->ij', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kjcd,ck,di->ij', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('jkcd,ck,di->ij', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m20'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('ac->ac', f_aa[v, v], optimize=True)
        _m += -1 * einsum('jc,aj->ac', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jadc,dj->ac', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('ajcd,dj->ac', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkdc,dajk->ac', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('jkcd,adjk->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkcd,adjk->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkdc,aj,dk->ac', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,aj,dk->ac', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m21'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('bc->bc', f_bb[v, v], optimize=True)
        _m += -1 * einsum('jc,bj->bc', f_bb[o, v], t1_bb, optimize=True)
        _m += 1 * einsum('jbdc,dj->bc', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jbdc,dj->bc', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkdc,dbjk->bc', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkdc,dbjk->bc', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkdc,dbjk->bc', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('jkdc,bk,dj->bc', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('jkdc,bj,dk->bc', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m22'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('ajci->acij', g_abab[v, o, v, o], optimize=True)
        _m += 1 * einsum('kjci,ak->acij', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ajcd,di->acij', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kjcd,adki->acij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kjcd,ak,di->acij', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m23'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('jbci->bcij', g_abab[o, v, v, o], optimize=True)
        _m += 1 * einsum('jkci,bk->bcij', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('jbcd,di->bcij', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('jkdc,dbki->bcij', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkcd,dbik->bcij', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('jkcd,bk,di->bcij', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m24'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('jbci->bcij', g_bbbb[o, v, v, o], optimize=True)
        _m += -1 * einsum('jkci,bk->bcij', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('jbdc,di->bcij', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kjdc,dbki->bcij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkdc,dbik->bcij', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('jkdc,bk,di->bcij', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m25'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -0.5 * einsum('bj->bj', t1_bb, optimize=True)
        _m += -0.5 * einsum('bj->bj', t1_bb, optimize=True)
        I['m26'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -0.5 * einsum('aj->aj', t1_aa, optimize=True)
        _m += -0.5 * einsum('aj->aj', t1_aa, optimize=True)
        I['m27'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.25 * einsum('abjk->abjk', t2_abab, optimize=True)
        _m += 0.25 * einsum('abjk->abjk', t2_abab, optimize=True)
        _m += 0.25 * einsum('abjk->abjk', t2_abab, optimize=True)
        _m += 0.25 * einsum('abjk->abjk', t2_abab, optimize=True)
        I['m28'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.5 * einsum('bk->bk', t1_bb, optimize=True)
        _m += 0.5 * einsum('bk->bk', t1_bb, optimize=True)
        I['m29'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -0.5 * einsum('abki->abik', t2_abab, optimize=True)
        _m += -0.5 * einsum('abki->abik', t2_abab, optimize=True)
        I['m30'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 1 * einsum('jc->cj', f_aa[o, v], optimize=True)
        _m += -1 * einsum('jkdc,dk->cj', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkcd,dk->cj', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m31'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -1 * einsum('jc->cj', f_bb[o, v], optimize=True)
        _m += -1 * einsum('kjdc,dk->cj', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkdc,dk->cj', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m32'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jkci->cijk', g_aaaa[o, o, v, o], optimize=True)
        _m += -0.5 * einsum('jkdc,di->cijk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m33'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jkic->cijk', g_abab[o, o, o, v], optimize=True)
        _m += 0.5 * einsum('jkic->cijk', g_abab[o, o, o, v], optimize=True)
        _m += 0.5 * einsum('jkdc,di->cijk', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('jkdc,di->cijk', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m34'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jacd->acdj', g_aaaa[o, v, v, v], optimize=True)
        _m += -0.5 * einsum('jkcd,ak->acdj', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m35'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('ajcd->acdj', g_abab[v, o, v, v], optimize=True)
        _m += -0.5 * einsum('kjcd,ak->acdj', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m36'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('ajcd->acdj', g_abab[v, o, v, v], optimize=True)
        _m += 0.5 * einsum('kjcd,ak->acdj', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m37'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -1 * einsum('jc->cj', f_aa[o, v], optimize=True)
        _m += 1 * einsum('jkdc,dk->cj', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('jkcd,dk->cj', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m38'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -1 * einsum('jc->cj', f_bb[o, v], optimize=True)
        _m += -1 * einsum('kjdc,dk->cj', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkdc,dk->cj', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m39'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jkci->cijk', g_abab[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('jkci->cijk', g_abab[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('jkcd,di->cijk', g_abab[o, o, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('jkcd,di->cijk', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m40'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('jkci->cijk', g_bbbb[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('jkdc,di->cijk', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m41'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('jacd->acdj', g_aaaa[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('jkcd,ak->acdj', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m42'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('ajcd->acdj', g_abab[v, o, v, v], optimize=True)
        _m += -0.5 * einsum('ajcd->acdj', g_abab[v, o, v, v], optimize=True)
        _m += 0.5 * einsum('kjcd,ak->acdj', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('kjcd,ak->acdj', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m43'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('jbcd->bcdj', g_abab[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('jkcd,bk->bcdj', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m44'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jbcd->bcdj', g_abab[o, v, v, v], optimize=True)
        _m += -0.5 * einsum('jkcd,bk->bcdj', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m45'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('jbdc->bcdj', g_bbbb[o, v, v, v], optimize=True)
        _m += -0.5 * einsum('jkdc,bk->bcdj', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m46'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('kj,abik->abij', f_aa[o, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('kd,abik,dj->abij', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('abdj,di->abij', g_aaaa[v, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kadj,dbik->abij', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('akjd,bdik->abij', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kldj,dabikl->abij', g_aaaa[o, o, v, o], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('kljd,badikl->abij', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kljd,badikl->abij', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kldj,abik,dl->abij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kljd,abik,dl->abij', g_abab[o, o, o, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,abkl,di->abij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kldj,al,dbik->abij', g_aaaa[o, o, v, o], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('kljd,ak,bdil->abij', g_abab[o, o, o, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('kade,ebik,dj->abij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('akde,beik,dj->abij', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,eabikl,dj->abij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,baeikl,dj->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,baeikl,dj->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('kadj,bk,di->abij', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,abik,dejl->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,abik,dejl->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,abik,dejl->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dajl,ebik->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,dajk,beil->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,aejl,dbik->abij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,adjl,beik->abij', g_bbbb[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,abik,dl,ej->abij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,abik,el,dj->abij', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,al,ebik,dj->abij', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ak,beil,dj->abij', g_abab[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kldj,al,bk,di->abij', g_aaaa[o, o, v, o], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m47'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('kj,bcik->bcij', f_aa[o, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('kd,bcik,dj->bcij', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('bcdj,di->bcij', g_aaaa[v, v, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('kldj,dbcikl->bcij', g_aaaa[o, o, v, o], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('kljd,cbdikl->bcij', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kljd,cbdikl->bcij', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kldj,bcik,dl->bcij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kljd,bcik,dl->bcij', g_abab[o, o, o, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,bckl,di->bcij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,ebcikl,dj->bcij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,cbeikl,dj->bcij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,cbeikl,dj->bcij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,bcik,dejl->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,bcik,dejl->bcij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bcik,dejl->bcij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dbjl,ecik->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,dbjk,ceil->bcij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,bejl,dcik->bcij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,bdjl,ceik->bcij', g_bbbb[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,bcik,dl,ej->bcij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,bcik,el,dj->bcij', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('kldj,bl,ck,di->bcij', g_aaaa[o, o, v, o], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m48'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('ad,dbij->abij', f_aa[v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kd,dabijk->abij', f_aa[o, v], t3_aaaaaa, optimize=True)
        _m += -1 * einsum('kd,badijk->abij', f_bb[o, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('kd,ak,dbij->abij', f_aa[o, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('abij->abij', g_aaaa[v, v, o, o], optimize=True)
        _m += 1 * einsum('kaij,bk->abij', g_aaaa[o, v, o, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('klij,abkl->abij', g_aaaa[o, o, o, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abde,deij->abij', g_aaaa[v, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('kade,debijk->abij', g_aaaa[o, v, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('akde,dbeijk->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('akde,bdeijk->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kade,ebij,dk->abij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('akde,dbij,ek->abij', g_abab[v, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kade,bk,deij->abij', g_aaaa[o, v, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('klde,eabijk,dl->abij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,dabijk,el->abij', g_abab[o, o, v, v], t3_aaaaaa, t1_bb, optimize=True)
        _m += -1 * einsum('klde,baeijl,dk->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,baeijk,dl->abij', g_bbbb[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,al,debijk->abij', g_aaaa[o, o, v, v], t1_aa, t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('klde,ak,dbeijl->abij', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,ak,bdeijl->abij', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += -1 * einsum('klij,al,bk->abij', g_aaaa[o, o, o, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('abde,dj,ei->abij', g_aaaa[v, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.25 * einsum('klde,abkl,deij->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,dakl,ebij->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,aekl,dbij->abij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,aekl,dbij->abij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,daij,ebkl->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,daij,bekl->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,daij,bekl->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,ak,ebij,dl->abij', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,dbij,el->abij', g_abab[o, o, v, v], t1_aa, t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,abkl,dj,ei->abij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,al,bk,deij->abij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('kade,bk,dj,ei->abij', g_aaaa[o, v, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,al,bk,dj,ei->abij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, t1_aa, optimize=True)
        I['m49'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('bd,daij->abij', f_aa[v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kd,daij,bk->abij', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kbij,ak->abij', g_aaaa[o, v, o, o], t1_aa, optimize=True)
        _m += -0.5 * einsum('kbde,deaijk->abij', g_aaaa[o, v, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('bkde,daeijk->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('bkde,adeijk->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('kbde,eaij,dk->abij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('bkde,daij,ek->abij', g_abab[v, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('kbde,ak,deij->abij', g_aaaa[o, v, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,deaijk,bl->abij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,daeijl,bk->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,adeijl,bk->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,eaij,bk,dl->abij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,daij,bk,el->abij', g_abab[o, o, v, v], t2_aaaa, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kbde,ak,dj,ei->abij', g_aaaa[o, v, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m50'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('cd,daij->acij', f_aa[v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kd,daij,ck->acij', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('kcij,ak->acij', g_aaaa[o, v, o, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('kcde,deaijk->acij', g_aaaa[o, v, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('ckde,daeijk->acij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('ckde,adeijk->acij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kcde,eaij,dk->acij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('ckde,daij,ek->acij', g_abab[v, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kcde,ak,deij->acij', g_aaaa[o, v, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,deaijk,cl->acij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,daeijl,ck->acij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,adeijl,ck->acij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,eaij,ck,dl->acij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,daij,ck,el->acij', g_abab[o, o, v, v], t2_aaaa, t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('kcde,ak,dj,ei->acij', g_aaaa[o, v, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m51'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('kd,dbcijk->bcij', f_aa[o, v], t3_aaaaaa, optimize=True)
        _m += -1 * einsum('kd,cbdijk->bcij', f_bb[o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('bcij->bcij', g_aaaa[v, v, o, o], optimize=True)
        _m += 0.5 * einsum('klij,bckl->bcij', g_aaaa[o, o, o, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('bcde,deij->bcij', g_aaaa[v, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('klde,ebcijk,dl->bcij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,dbcijk,el->bcij', g_abab[o, o, v, v], t3_aaaaaa, t1_bb, optimize=True)
        _m += -1 * einsum('klde,cbeijl,dk->bcij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,cbeijk,dl->bcij', g_bbbb[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -1 * einsum('klij,bl,ck->bcij', g_aaaa[o, o, o, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('bcde,dj,ei->bcij', g_aaaa[v, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,dbkl,ecij->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,bekl,dcij->bcij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,bekl,dcij->bcij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,dbij,eckl->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,dbij,cekl->bcij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,dbij,cekl->bcij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bckl,dj,ei->bcij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,bl,ck,deij->bcij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,bl,ck,dj,ei->bcij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, t1_aa, optimize=True)
        I['m52'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('kbdj,daik->abij', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('bkjd,adik->abij', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('kldj,daik,bl->abij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kljd,adil,bk->abij', g_abab[o, o, o, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kbde,eaik,dj->abij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('bkde,aeik,dj->abij', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kbdj,ak,di->abij', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,eaik,bl,dj->abij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aeil,bk,dj->abij', g_abab[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        I['m53'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('kcdj,daik->acij', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('ckjd,adik->acij', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kldj,daik,cl->acij', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('kljd,adil,ck->acij', g_abab[o, o, o, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kcde,eaik,dj->acij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('ckde,aeik,dj->acij', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kcdj,ak,di->acij', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,eaik,cl,dj->acij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,aeil,ck,dj->acij', g_abab[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        I['m54'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('kj,acik->acij', f_bb[o, o], t2_abab, optimize=True)
        _m += 1 * einsum('ki,ackj->acij', f_aa[o, o], t2_abab, optimize=True)
        _m += -1 * einsum('ad,dcij->acij', f_aa[v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kd,dacikj->acij', f_aa[o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kd,adcijk->acij', f_bb[o, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('kd,acik,dj->acij', f_bb[o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kd,ackj,di->acij', f_aa[o, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kd,ak,dcij->acij', f_aa[o, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('acij->acij', g_abab[v, v, o, o], optimize=True)
        _m += 1 * einsum('akij,ck->acij', g_abab[v, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('acdj,di->acij', g_abab[v, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('acid,dj->acij', g_abab[v, v, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klij,ackl->acij', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('klij,ackl->acij', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += 1 * einsum('akdj,dcik->acij', g_abab[v, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('kadi,dckj->acij', g_aaaa[o, v, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('akid,dcjk->acij', g_abab[v, o, o, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('acde,deij->acij', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('acde,deij->acij', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,dacikl->acij', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kldj,dacikl->acij', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kldj,adcikl->acij', g_bbbb[o, o, v, o], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kldi,daclkj->acij', g_aaaa[o, o, v, o], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klid,adckjl->acij', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klid,adcklj->acij', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kade,decikj->acij', g_aaaa[o, v, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('akde,decijk->acij', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('akde,decijk->acij', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('kldj,acil,dk->acij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kldj,acik,dl->acij', g_bbbb[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kldi,ackj,dl->acij', g_aaaa[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klid,ackj,dl->acij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,ackl,di->acij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('kldj,ackl,di->acij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klid,ackl,dj->acij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klid,ackl,dj->acij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kldj,ak,dcil->acij', g_abab[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('kldi,al,dckj->acij', g_aaaa[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('klid,ak,dcjl->acij', g_abab[o, o, o, v], t1_aa, t2_bbbb, optimize=True)
        _m += -1 * einsum('kade,ecij,dk->acij', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('akde,dcij,ek->acij', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('akde,dcik,ej->acij', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kade,eckj,di->acij', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('akde,ecjk,di->acij', g_abab[v, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 0.5 * einsum('akde,ck,deij->acij', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('akde,ck,deij->acij', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -1 * einsum('klde,eacikj,dl->acij', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,dacikj,el->acij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,aecijl,dk->acij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aecijk,dl->acij', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dacikl,ej->acij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dacikl,ej->acij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,aecikl,dj->acij', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,eaclkj,di->acij', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,aeckjl,di->acij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,aecklj,di->acij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,al,decikj->acij', g_aaaa[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klde,ak,decijl->acij', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += -0.5 * einsum('klde,ak,decijl->acij', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += -1 * einsum('klij,ak,cl->acij', g_abab[o, o, o, o], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('akdj,ck,di->acij', g_abab[v, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('akid,ck,dj->acij', g_abab[v, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('acde,ej,di->acij', g_abab[v, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,acil,dekj->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,acil,dekj->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,acik,dejl->acij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('klde,ackj,deil->acij', g_aaaa[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,ackj,deil->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,ackj,deil->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.25 * einsum('klde,ackl,deij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.25 * einsum('klde,ackl,deij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.25 * einsum('klde,ackl,deij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.25 * einsum('klde,ackl,deij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,dakl,ecij->acij', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,aekl,dcij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,aekl,dcij->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('klde,aekj,dcil->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('klde,dail,eckj->acij', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -1 * einsum('klde,daik,ecjl->acij', g_abab[o, o, v, v], t2_aaaa, t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,aeil,dckj->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('klde,adil,ecjk->acij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('klde,aeij,dckl->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,aeij,dckl->acij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,adij,eckl->acij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,acil,dk,ej->acij', g_abab[o, o, v, v], t2_abab, t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('klde,acik,dl,ej->acij', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ackj,dl,ei->acij', g_aaaa[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ackj,el,di->acij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,ecij,dl->acij', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ak,dcij,el->acij', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,ackl,ej,di->acij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,ackl,ej,di->acij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,dcil,ej->acij', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,al,eckj,di->acij', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,ecjl,di->acij', g_abab[o, o, v, v], t1_aa, t2_bbbb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,ak,cl,deij->acij', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,ak,cl,deij->acij', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += -1 * einsum('kldj,ak,cl,di->acij', g_abab[o, o, v, o], t1_aa, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klid,ak,cl,dj->acij', g_abab[o, o, o, v], t1_aa, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('akde,ck,ej,di->acij', g_abab[v, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,cl,ej,di->acij', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, t1_aa, optimize=True)
        I['m55'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('kj,bcik->bcij', f_bb[o, o], t2_abab, optimize=True)
        _m += -1 * einsum('ki,bckj->bcij', f_aa[o, o], t2_abab, optimize=True)
        _m += 1 * einsum('bd,dcij->bcij', f_aa[v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kd,dbcikj->bcij', f_aa[o, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('kd,bdcijk->bcij', f_bb[o, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kd,bcik,dj->bcij', f_bb[o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kd,bckj,di->bcij', f_aa[o, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kd,bk,dcij->bcij', f_aa[o, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('bcij->bcij', g_abab[v, v, o, o], optimize=True)
        _m += -1 * einsum('bkij,ck->bcij', g_abab[v, o, o, o], t1_bb, optimize=True)
        _m += 1 * einsum('bcdj,di->bcij', g_abab[v, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('bcid,dj->bcij', g_abab[v, v, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('klij,bckl->bcij', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('klij,bckl->bcij', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += -1 * einsum('bkdj,dcik->bcij', g_abab[v, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kbdi,dckj->bcij', g_aaaa[o, v, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('bkid,dcjk->bcij', g_abab[v, o, o, v], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('bcde,deij->bcij', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('bcde,deij->bcij', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kldj,dbcikl->bcij', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kldj,dbcikl->bcij', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kldj,bdcikl->bcij', g_bbbb[o, o, v, o], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kldi,dbclkj->bcij', g_aaaa[o, o, v, o], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klid,bdckjl->bcij', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('klid,bdcklj->bcij', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kbde,decikj->bcij', g_aaaa[o, v, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('bkde,decijk->bcij', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('bkde,decijk->bcij', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kldj,bcil,dk->bcij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,bcik,dl->bcij', g_bbbb[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kldi,bckj,dl->bcij', g_aaaa[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klid,bckj,dl->bcij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,bckl,di->bcij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('kldj,bckl,di->bcij', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klid,bckl,dj->bcij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klid,bckl,dj->bcij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kldj,bk,dcil->bcij', g_abab[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('kldi,bl,dckj->bcij', g_aaaa[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('klid,bk,dcjl->bcij', g_abab[o, o, o, v], t1_aa, t2_bbbb, optimize=True)
        _m += 1 * einsum('kbde,ecij,dk->bcij', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('bkde,dcij,ek->bcij', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('bkde,dcik,ej->bcij', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kbde,eckj,di->bcij', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('bkde,ecjk,di->bcij', g_abab[v, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -0.5 * einsum('bkde,ck,deij->bcij', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('bkde,ck,deij->bcij', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('klde,ebcikj,dl->bcij', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dbcikj,el->bcij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,becijl,dk->bcij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,becijk,dl->bcij', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,dbcikl,ej->bcij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,dbcikl,ej->bcij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,becikl,dj->bcij', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,ebclkj,di->bcij', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,beckjl,di->bcij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,becklj,di->bcij', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,bl,decikj->bcij', g_aaaa[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,bk,decijl->bcij', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,bk,decijl->bcij', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += 1 * einsum('klij,bk,cl->bcij', g_abab[o, o, o, o], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('bkdj,ck,di->bcij', g_abab[v, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('bkid,ck,dj->bcij', g_abab[v, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('bcde,ej,di->bcij', g_abab[v, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,bcil,dekj->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bcil,dekj->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bcik,dejl->bcij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,bckj,deil->bcij', g_aaaa[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,bckj,deil->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bckj,deil->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,dbkl,ecij->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bekl,dcij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bekl,dcij->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,bekj,dcil->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dbil,eckj->bcij', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dbik,ecjl->bcij', g_abab[o, o, v, v], t2_aaaa, t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,beil,dckj->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,bdil,ecjk->bcij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,beij,dckl->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,beij,dckl->bcij', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,bdij,eckl->bcij', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,bcil,dk,ej->bcij', g_abab[o, o, v, v], t2_abab, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bcik,dl,ej->bcij', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bckj,dl,ei->bcij', g_aaaa[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,bckj,el,di->bcij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bk,ecij,dl->bcij', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,bk,dcij,el->bcij', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,bckl,ej,di->bcij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,bckl,ej,di->bcij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bk,dcil,ej->bcij', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,eckj,di->bcij', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bk,ecjl,di->bcij', g_abab[o, o, v, v], t1_aa, t2_bbbb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,bk,cl,deij->bcij', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,bk,cl,deij->bcij', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('kldj,bk,cl,di->bcij', g_abab[o, o, v, o], t1_aa, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klid,bk,cl,dj->bcij', g_abab[o, o, o, v], t1_aa, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('bkde,ck,ej,di->bcij', g_abab[v, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bk,cl,ej,di->bcij', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, t1_aa, optimize=True)
        I['m56'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('cd,adij->acij', f_bb[v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kd,adij,ck->acij', f_bb[o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kcij,ak->acij', g_abab[o, v, o, o], t1_aa, optimize=True)
        _m += 1 * einsum('kcdj,daik->acij', g_abab[o, v, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('kcdj,adik->acij', g_bbbb[o, v, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kcid,adkj->acij', g_abab[o, v, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kcde,daeikj->acij', g_abab[o, v, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kcde,adeikj->acij', g_abab[o, v, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kcde,aedijk->acij', g_bbbb[o, v, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kldj,daik,cl->acij', g_abab[o, o, v, o], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('kldj,adik,cl->acij', g_bbbb[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klid,adkj,cl->acij', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kcde,aeij,dk->acij', g_abab[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kcde,aeij,dk->acij', g_bbbb[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,daik,ej->acij', g_abab[o, v, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,aeik,dj->acij', g_bbbb[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,aekj,di->acij', g_abab[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('kcde,ak,deij->acij', g_abab[o, v, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('kcde,ak,deij->acij', g_abab[o, v, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,daeikj,cl->acij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,adeikj,cl->acij', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,aedijk,cl->acij', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 1 * einsum('kcdj,ak,di->acij', g_abab[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kcid,ak,dj->acij', g_abab[o, v, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,aeij,cl,dk->acij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aeij,ck,dl->acij', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,daik,cl,ej->acij', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,aeik,cl,dj->acij', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,aekj,cl,di->acij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('kcde,ak,ej,di->acij', g_abab[o, v, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m57'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -0.5 * einsum('aeij->aeij', t2_abab, optimize=True)
        _m += -0.5 * einsum('aeij->aeij', t2_abab, optimize=True)
        I['m58'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('kj,bcik->bcij', f_bb[o, o], t2_bbbb, optimize=True)
        _m += -1 * einsum('kd,bcik,dj->bcij', f_bb[o, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('bcdj,di->bcij', g_bbbb[v, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('kbdj,dcki->bcij', g_abab[o, v, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kbdj,dcik->bcij', g_bbbb[o, v, v, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('kcdj,dbki->bcij', g_abab[o, v, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('kcdj,dbik->bcij', g_bbbb[o, v, v, o], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kldj,dbckil->bcij', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kldj,dbckli->bcij', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kldj,dbcikl->bcij', g_bbbb[o, o, v, o], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('kldj,bcil,dk->bcij', g_abab[o, o, v, o], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,bcik,dl->bcij', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,bckl,di->bcij', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('kldj,bl,dcki->bcij', g_abab[o, o, v, o], t1_bb, t2_abab, optimize=True)
        _m += -1 * einsum('kldj,bl,dcik->bcij', g_bbbb[o, o, v, o], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kldj,dbki,cl->bcij', g_abab[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kldj,dbik,cl->bcij', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('kbde,dcki,ej->bcij', g_abab[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kbde,ecik,dj->bcij', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dbki,ej->bcij', g_abab[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,ebik,dj->bcij', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dbckil,ej->bcij', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,dbckli,ej->bcij', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,ebcikl,dj->bcij', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += 1 * einsum('kbdj,ck,di->bcij', g_bbbb[o, v, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kcdj,bk,di->bcij', g_bbbb[o, v, v, o], t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bcil,dekj->bcij', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bcil,dekj->bcij', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bcik,dejl->bcij', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,dblj,ecki->bcij', g_aaaa[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dbkj,ecil->bcij', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,ebjl,dcki->bcij', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 1 * einsum('klde,dbjl,ecik->bcij', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,bcil,dk,ej->bcij', g_abab[o, o, v, v], t2_bbbb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bcik,dl,ej->bcij', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,dcki,ej->bcij', g_abab[o, o, v, v], t1_bb, t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,ecik,dj->bcij', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,dbki,cl,ej->bcij', g_abab[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ebik,cl,dj->bcij', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kldj,bl,ck,di->bcij', g_bbbb[o, o, v, o], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m59'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('bd,dcij->bcij', f_bb[v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('cd,dbij->bcij', f_bb[v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kd,dbckji->bcij', f_aa[o, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('kd,dbcijk->bcij', f_bb[o, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('kd,bk,dcij->bcij', f_bb[o, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('kd,dbij,ck->bcij', f_bb[o, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('bcij->bcij', g_bbbb[v, v, o, o], optimize=True)
        _m += 1 * einsum('kbij,ck->bcij', g_bbbb[o, v, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('kcij,bk->bcij', g_bbbb[o, v, o, o], t1_bb, optimize=True)
        _m += 0.5 * einsum('klij,bckl->bcij', g_bbbb[o, o, o, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('bcde,deij->bcij', g_bbbb[v, v, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kbde,deckji->bcij', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kbde,deckji->bcij', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kbde,decijk->bcij', g_bbbb[o, v, v, v], t3_bbbbbb, optimize=True)
        _m += 0.5 * einsum('kcde,debkji->bcij', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('kcde,debkji->bcij', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kcde,debijk->bcij', g_bbbb[o, v, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('kbde,ecij,dk->bcij', g_abab[o, v, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('kbde,ecij,dk->bcij', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('kbde,ck,deij->bcij', g_bbbb[o, v, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kcde,ebij,dk->bcij', g_abab[o, v, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('kcde,ebij,dk->bcij', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('kcde,bk,deij->bcij', g_bbbb[o, v, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,ebckji,dl->bcij', g_aaaa[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dbckji,el->bcij', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ebcijl,dk->bcij', g_abab[o, o, v, v], t3_bbbbbb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ebcijk,dl->bcij', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,bl,deckji->bcij', g_abab[o, o, v, v], t1_bb, t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,bl,deckji->bcij', g_abab[o, o, v, v], t1_bb, t3_abbabb, optimize=True)
        _m += -0.5 * einsum('klde,bl,decijk->bcij', g_bbbb[o, o, v, v], t1_bb, t3_bbbbbb, optimize=True)
        _m += -0.5 * einsum('klde,debkji,cl->bcij', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,debkji,cl->bcij', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,debijk,cl->bcij', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += -1 * einsum('klij,bl,ck->bcij', g_bbbb[o, o, o, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('bcde,dj,ei->bcij', g_bbbb[v, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 0.25 * einsum('klde,bckl,deij->bcij', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dbkl,ecij->bcij', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dbkl,ecij->bcij', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dbkl,ecij->bcij', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('klde,ebij,dckl->bcij', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,ebij,dckl->bcij', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,dbij,eckl->bcij', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,bl,ecij,dk->bcij', g_abab[o, o, v, v], t1_bb, t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bk,ecij,dl->bcij', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ebij,cl,dk->bcij', g_abab[o, o, v, v], t2_bbbb, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ebij,ck,dl->bcij', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bckl,dj,ei->bcij', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bl,ck,deij->bcij', g_bbbb[o, o, v, v], t1_bb, t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kbde,ck,dj,ei->bcij', g_bbbb[o, v, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,bk,dj,ei->bcij', g_bbbb[o, v, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,ck,dj,ei->bcij', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, t1_bb, optimize=True)
        I['m60'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -0.5 * einsum('ebij->beij', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('ebij->beij', t2_bbbb, optimize=True)
        I['m61'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 0.5 * einsum('ecij->ceij', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('ecij->ceij', t2_bbbb, optimize=True)
        I['m62'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('aj->aj', f_aa[v, o], optimize=True)
        _m += -1 * einsum('kj,ak->aj', f_aa[o, o], t1_aa, optimize=True)
        _m += 1 * einsum('ad,dj->aj', f_aa[v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kd,dajk->aj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kd,adjk->aj', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kd,ak,dj->aj', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kadj,dk->aj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('akjd,dk->aj', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,dakl->aj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('kljd,adkl->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kljd,adkl->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kade,dejk->aj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('akde,dejk->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('akde,dejk->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,deajkl->aj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.25 * einsum('klde,daejkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,daejkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,adejkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,adejkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,aedjkl->aj', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('klde,eajk,dl->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dajk,el->aj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,aejl,dk->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aejk,dl->aj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,eakl,dj->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,aekl,dj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,aekl,dj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,al,dejk->aj', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,ak,dejl->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,ak,dejl->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('kldj,ak,dl->aj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kljd,ak,dl->aj', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kade,dk,ej->aj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('akde,ek,dj->aj', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ak,dl,ej->aj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,el,dj->aj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m63'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('cj->cj', f_aa[v, o], optimize=True)
        _m += -1 * einsum('kj,ck->cj', f_aa[o, o], t1_aa, optimize=True)
        _m += 1 * einsum('cd,dj->cj', f_aa[v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kd,dcjk->cj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kd,cdjk->cj', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kd,ck,dj->cj', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kcdj,dk->cj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('ckjd,dk->cj', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('kljd,cdkl->cj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kljd,cdkl->cj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kcde,dejk->cj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('ckde,dejk->cj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('ckde,dejk->cj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,decjkl->cj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.25 * einsum('klde,dcejkl->cj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,dcejkl->cj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,cdejkl->cj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,cdejkl->cj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,cedjkl->cj', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('klde,ecjk,dl->cj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dcjk,el->cj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,cejl,dk->cj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,cejk,dl->cj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,eckl,dj->cj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,cekl,dj->cj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,cekl,dj->cj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,cl,dejk->cj', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,ck,dejl->cj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,ck,dejl->cj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('kldj,ck,dl->cj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kljd,ck,dl->cj', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dk,ej->cj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('ckde,ek,dj->cj', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ck,dl,ej->cj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ck,el,dj->cj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m64'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,daij->aijk', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kaij->aijk', g_aaaa[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,al->aijk', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += -0.5 * einsum('kade,deij->aijk', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,deaijl->aijk', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('klde,daeijl->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,adeijl->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('klde,eaij,dl->aijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,daij,el->aijk', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,al,deij->aijk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('kade,dj,ei->aijk', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,al,dj,ei->aijk', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m65'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,dcij->cijk', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kcij->cijk', g_aaaa[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,cl->cijk', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += -0.5 * einsum('kcde,deij->cijk', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,decijl->cijk', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('klde,dceijl->cijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,cdeijl->cijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('klde,ecij,dl->cijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dcij,el->cijk', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,cl,deij->cijk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('kcde,dj,ei->cijk', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,cl,dj,ei->cijk', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m66'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,abjk->abdj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('abdj->abdj', g_aaaa[v, v, v, o], optimize=True)
        _m += -1 * einsum('kadj,bk->abdj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('abed,ej->abdj', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('kldj,abkl->abdj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('kaed,ebjk->abdj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('akde,bejk->abdj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,eabjkl->abdj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('klde,baejkl->abdj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,baejkl->abdj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kled,abjk,el->abdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,abjk,el->abdj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kled,abkl,ej->abdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('kled,al,ebjk->abdj', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,ak,bejl->abdj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('kldj,al,bk->abdj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kaed,bk,ej->abdj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kled,al,bk,ej->abdj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m67'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,bcjk->bcdj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('bcdj->bcdj', g_aaaa[v, v, v, o], optimize=True)
        _m += 1 * einsum('bced,ej->bcdj', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('kldj,bckl->bcdj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('kled,ebcjkl->bcdj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('klde,cbejkl->bcdj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,cbejkl->bcdj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('kled,bcjk,el->bcdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,bcjk,el->bcdj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('kled,bckl,ej->bcdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,bl,ck->bcdj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kled,bl,ck,ej->bcdj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m68'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kadj,di->aijk', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kldj,dail->aijk', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('kljd,adil->aijk', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('klde,eail,dj->aijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,aeil,dj->aijk', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,al,di->aijk', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        I['m69'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kbdj,ak->abdj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kbed,eajk->abdj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('bkde,aejk->abdj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,eajk,bl->abdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aejl,bk->abdj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kbed,ak,ej->abdj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m70'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kcdj,di->cijk', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kldj,dcil->cijk', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('kljd,cdil->cijk', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('klde,ecil,dj->cijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ceil,dj->cijk', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,cl,di->cijk', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        I['m71'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kcdj,ak->acdj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kced,eajk->acdj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('ckde,aejk->acdj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kled,eajk,cl->acdj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,aejl,ck->acdj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kced,ak,ej->acdj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m72'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('ai->ai', f_aa[v, o], optimize=True)
        _m += 1 * einsum('ki,ak->ai', f_aa[o, o], t1_aa, optimize=True)
        _m += -1 * einsum('ad,di->ai', f_aa[v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kd,daik->ai', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kd,adik->ai', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('kd,ak,di->ai', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kadi,dk->ai', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('akid,dk->ai', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('kldi,dakl->ai', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klid,adkl->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('klid,adkl->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kade,deik->ai', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('akde,deik->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('akde,deik->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('klde,deaikl->ai', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.25 * einsum('klde,daeikl->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,daeikl->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,adeikl->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,adeikl->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,aedikl->ai', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('klde,eaik,dl->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,daik,el->ai', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('klde,aeil,dk->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,aeik,dl->ai', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,eakl,di->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,aekl,di->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,aekl,di->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,al,deik->ai', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klde,ak,deil->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,ak,deil->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('kldi,ak,dl->ai', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klid,ak,dl->ai', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('kade,dk,ei->ai', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('akde,ek,di->ai', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,dl,ei->ai', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ak,el,di->ai', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m73'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('cj->cj', f_bb[v, o], optimize=True)
        _m += -1 * einsum('kj,ck->cj', f_bb[o, o], t1_bb, optimize=True)
        _m += 1 * einsum('cd,dj->cj', f_bb[v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kd,dckj->cj', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kd,dcjk->cj', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kd,ck,dj->cj', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kcdj,dk->cj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kcdj,dk->cj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('kcde,dekj->cj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kcde,dekj->cj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kcde,dejk->cj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.25 * einsum('klde,declkj->cj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,deckjl->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decklj->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klde,deckjl->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decklj->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decjkl->cj', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('klde,eckj,dl->cj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,dckj,el->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ecjl,dk->cj', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ecjk,dl->cj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dckl,ej->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dckl,ej->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,eckl,dj->cj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,cl,dekj->cj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,cl,dekj->cj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,cl,dejk->cj', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kldj,cl,dk->cj', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,ck,dl->cj', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dk,ej->cj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dk,ej->cj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,cl,dk,ej->cj', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ck,dl,ej->cj', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m74'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,adij->aijk', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('akij->aijk', g_abab[v, o, o, o], optimize=True)
        _m += -1 * einsum('lkij,al->aijk', g_abab[o, o, o, o], t1_aa, optimize=True)
        _m += 1 * einsum('akdj,di->aijk', g_abab[v, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('akid,dj->aijk', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lkdj,dail->aijk', g_abab[o, o, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('kldj,adil->aijk', g_bbbb[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lkid,adlj->aijk', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('akde,deij->aijk', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('akde,deij->aijk', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lkde,daeilj->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lkde,adeilj->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klde,aedijl->aijk', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lkde,aeij,dl->aijk', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,aeij,dl->aijk', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lkde,dail,ej->aijk', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,aeil,dj->aijk', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lkde,aelj,di->aijk', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lkde,al,deij->aijk', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lkde,al,deij->aijk', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lkdj,al,di->aijk', g_abab[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lkid,al,dj->aijk', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('akde,ej,di->aijk', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lkde,al,ej,di->aijk', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m75'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,dcij->cijk', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kcij->cijk', g_abab[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,cl->cijk', g_abab[o, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('kcdj,di->cijk', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kcid,dj->cijk', g_abab[o, v, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('kldj,dcil->cijk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kldi,dclj->cijk', g_aaaa[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('klid,dcjl->cijk', g_abab[o, o, o, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kcde,deij->cijk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kcde,deij->cijk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,decilj->cijk', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,decijl->cijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,decijl->cijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('klde,ecij,dl->cijk', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dcij,el->cijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,dcil,ej->cijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,eclj,di->cijk', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ecjl,di->cijk', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,cl,deij->cijk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,cl,deij->cijk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('kldj,cl,di->cijk', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klid,cl,dj->cijk', g_abab[o, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kcde,ej,di->cijk', g_abab[o, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,cl,ej,di->cijk', g_abab[o, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        I['m76'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,ackj->acdj', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('acdj->acdj', g_abab[v, v, v, o], optimize=True)
        _m += -1 * einsum('akdj,ck->acdj', g_abab[v, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('acde,ej->acdj', g_abab[v, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,ackl->acdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('kldj,ackl->acdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kaed,eckj->acdj', g_aaaa[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('akde,ecjk->acdj', g_abab[v, o, v, v], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('kled,eaclkj->acdj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klde,aeckjl->acdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('klde,aecklj->acdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('kled,ackj,el->acdj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ackj,el->acdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,ackl,ej->acdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,ackl,ej->acdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kled,al,eckj->acdj', g_aaaa[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('klde,ak,ecjl->acdj', g_abab[o, o, v, v], t1_aa, t2_bbbb, optimize=True)
        _m += 1 * einsum('kldj,ak,cl->acdj', g_abab[o, o, v, o], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('akde,ck,ej->acdj', g_abab[v, o, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ak,cl,ej->acdj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m77'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,abik->abdi', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('abdi->abdi', g_aaaa[v, v, v, o], optimize=True)
        _m += 1 * einsum('kadi,bk->abdi', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kbdi,ak->abdi', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('abed,ei->abdi', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('kldi,abkl->abdi', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('kaed,ebik->abdi', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('akde,beik->abdi', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kbed,eaik->abdi', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('bkde,aeik->abdi', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kled,eabikl->abdi', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('klde,baeikl->abdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klde,baeikl->abdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('kled,abik,el->abdi', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,abik,el->abdi', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,abkl,ei->abdi', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('kled,al,ebik->abdi', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('klde,ak,beil->abdi', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('kled,eaik,bl->abdi', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klde,aeil,bk->abdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kldi,al,bk->abdi', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kaed,bk,ei->abdi', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kbed,ak,ei->abdi', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kled,al,bk,ei->abdi', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m78'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,acik->acdi', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('acid->acdi', g_abab[v, v, o, v], optimize=True)
        _m += 1 * einsum('akid,ck->acdi', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('aced,ei->acdi', g_abab[v, v, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('klid,ackl->acdi', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klid,ackl->acdi', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('aked,ecik->acdi', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kled,eacikl->acdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kled,eacikl->acdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kled,aecikl->acdi', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('kled,acil,ek->acdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kled,acik,el->acdi', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,ackl,ei->acdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('kled,ackl,ei->acdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('kled,ak,ecil->acdi', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('klid,ak,cl->acdi', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('aked,ck,ei->acdi', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('kled,ak,cl,ei->acdi', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m79'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,bckj->bcdj', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('bcdj->bcdj', g_abab[v, v, v, o], optimize=True)
        _m += 1 * einsum('bkdj,ck->bcdj', g_abab[v, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('bcde,ej->bcdj', g_abab[v, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,bckl->bcdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,bckl->bcdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('kbed,eckj->bcdj', g_aaaa[o, v, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('bkde,ecjk->bcdj', g_abab[v, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kled,ebclkj->bcdj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klde,beckjl->bcdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,becklj->bcdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kled,bckj,el->bcdj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,bckj,el->bcdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bckl,ej->bcdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bckl,ej->bcdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kled,bl,eckj->bcdj', g_aaaa[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('klde,bk,ecjl->bcdj', g_abab[o, o, v, v], t1_aa, t2_bbbb, optimize=True)
        _m += -1 * einsum('kldj,bk,cl->bcdj', g_abab[o, o, v, o], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('bkde,ck,ej->bcdj', g_abab[v, o, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,bk,cl,ej->bcdj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m80'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,bcik->bcdi', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('bcid->bcdi', g_abab[v, v, o, v], optimize=True)
        _m += -1 * einsum('bkid,ck->bcdi', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('bced,ei->bcdi', g_abab[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('klid,bckl->bcdi', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('klid,bckl->bcdi', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('bked,ecik->bcdi', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,ebcikl->bcdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('kled,ebcikl->bcdi', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('kled,becikl->bcdi', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kled,bcil,ek->bcdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kled,bcik,el->bcdi', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('kled,bckl,ei->bcdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('kled,bckl,ei->bcdi', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('kled,bk,ecil->bcdi', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('klid,bk,cl->bcdi', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('bked,ck,ei->bcdi', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('kled,bk,cl,ei->bcdi', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m81'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kcdj,ak->acdj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kcde,aekj->acdj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klde,aekj,cl->acdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kcde,ak,ej->acdj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        I['m82'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kcid,ak->acdi', g_abab[o, v, o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kced,eaik->acdi', g_abab[o, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kced,aeik->acdi', g_bbbb[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kled,eaik,cl->acdi', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('kled,aeik,cl->acdi', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kced,ak,ei->acdi', g_abab[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m83'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('bcik->bcik', t2_abab, optimize=True)
        _m += -0.5 * einsum('bcik->bcik', t2_abab, optimize=True)
        I['m84'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        I['m85'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('bcil->bcil', t2_abab, optimize=True)
        _m += 0.5 * einsum('bcil->bcil', t2_abab, optimize=True)
        I['m86'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        _m += -0.5 * einsum('abik->abik', t2_aaaa, optimize=True)
        I['m87'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('bj->bj', f_bb[v, o], optimize=True)
        _m += 1 * einsum('kj,bk->bj', f_bb[o, o], t1_bb, optimize=True)
        _m += -1 * einsum('bd,dj->bj', f_bb[v, v], t1_bb, optimize=True)
        _m += -1 * einsum('kd,dbkj->bj', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('kd,dbjk->bj', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('kd,bk,dj->bj', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kbdj,dk->bj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kbdj,dk->bj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,dbkl->bj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('kldj,dbkl->bj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('kldj,dbkl->bj', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kbde,dekj->bj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kbde,dekj->bj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kbde,dejk->bj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += 0.25 * einsum('klde,deblkj->bj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klde,debkjl->bj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klde,debklj->bj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,debkjl->bj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klde,debklj->bj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klde,debjkl->bj', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('klde,ebkj,dl->bj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klde,dbkj,el->bj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ebjl,dk->bj', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ebjk,dl->bj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,dbkl,ej->bj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,dbkl,ej->bj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,ebkl,dj->bj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,bl,dekj->bj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,bl,dekj->bj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,bl,dejk->bj', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('kldj,bl,dk->bj', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('kldj,bk,dl->bj', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kbde,dk,ej->bj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('kbde,dk,ej->bj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,dk,ej->bj', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('klde,bk,dl,ej->bj', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m88'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('cj->cj', f_bb[v, o], optimize=True)
        _m += -1 * einsum('kj,ck->cj', f_bb[o, o], t1_bb, optimize=True)
        _m += 1 * einsum('cd,dj->cj', f_bb[v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kd,dckj->cj', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kd,dcjk->cj', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kd,ck,dj->cj', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kcdj,dk->cj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kcdj,dk->cj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,dckl->cj', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('kcde,dekj->cj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kcde,dekj->cj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kcde,dejk->cj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.25 * einsum('klde,declkj->cj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klde,deckjl->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decklj->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klde,deckjl->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decklj->cj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klde,decjkl->cj', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('klde,eckj,dl->cj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,dckj,el->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ecjl,dk->cj', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ecjk,dl->cj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dckl,ej->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dckl,ej->cj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,eckl,dj->cj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,cl,dekj->cj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,cl,dekj->cj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,cl,dejk->cj', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kldj,cl,dk->cj', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('kldj,ck,dl->cj', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dk,ej->cj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kcde,dk,ej->cj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,cl,dk,ej->cj', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ck,dl,ej->cj', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m89'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,dbij->bijk', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('kbij->bijk', g_bbbb[o, v, o, o], optimize=True)
        _m += -1 * einsum('klij,bl->bijk', g_bbbb[o, o, o, o], t1_bb, optimize=True)
        _m += 0.5 * einsum('kbde,deij->bijk', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lkde,deblji->bijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lkde,deblji->bijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('klde,debijl->bijk', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('lkde,ebij,dl->bijk', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ebij,dl->bijk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,bl,deij->bijk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('kbde,dj,ei->bijk', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('klde,bl,dj,ei->bijk', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m90'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kd,dcij->cijk', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kcij->cijk', g_bbbb[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,cl->cijk', g_bbbb[o, o, o, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('kcde,deij->cijk', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lkde,declji->cijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lkde,declji->cijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,decijl->cijk', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('lkde,ecij,dl->cijk', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('klde,ecij,dl->cijk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,cl,deij->cijk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('kcde,dj,ei->cijk', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,cl,dj,ei->cijk', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m91'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,abkj->abdj', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('abdj->abdj', g_abab[v, v, v, o], optimize=True)
        _m += 1 * einsum('akdj,bk->abdj', g_abab[v, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('abde,ej->abdj', g_abab[v, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kldj,abkl->abdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('kldj,abkl->abdj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('kaed,ebkj->abdj', g_aaaa[o, v, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('akde,ebjk->abdj', g_abab[v, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kled,eablkj->abdj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('klde,aebkjl->abdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klde,aebklj->abdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('kled,abkj,el->abdj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klde,abkj,el->abdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,abkl,ej->abdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,abkl,ej->abdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kled,al,ebkj->abdj', g_aaaa[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('klde,ak,ebjl->abdj', g_abab[o, o, v, v], t1_aa, t2_bbbb, optimize=True)
        _m += -1 * einsum('kldj,ak,bl->abdj', g_abab[o, o, v, o], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('akde,bk,ej->abdj', g_abab[v, o, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ak,bl,ej->abdj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m92'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kd,bcjk->bcdj', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('bcdj->bcdj', g_bbbb[v, v, v, o], optimize=True)
        _m += 1 * einsum('kbdj,ck->bcdj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('kcdj,bk->bcdj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('bced,ej->bcdj', g_bbbb[v, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('kldj,bckl->bcdj', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('kbed,eckj->bcdj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kbed,ecjk->bcdj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kced,ebkj->bcdj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kced,ebjk->bcdj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('kled,ebckjl->bcdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kled,ebcklj->bcdj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('kled,ebcjkl->bcdj', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('kled,bcjl,ek->bcdj', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('kled,bcjk,el->bcdj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,bckl,ej->bcdj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('kled,bl,eckj->bcdj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('kled,bl,ecjk->bcdj', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('kled,ebkj,cl->bcdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kled,ebjk,cl->bcdj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('kldj,bl,ck->bcdj', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kbed,ck,ej->bcdj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kced,bk,ej->bcdj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kled,bl,ck,ej->bcdj', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m93'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kbdj,di->bijk', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lkdj,dbli->bijk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('kldj,dbil->bijk', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += -1 * einsum('lkde,dbli,ej->bijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klde,ebil,dj->bijk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('kldj,bl,di->bijk', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        I['m94'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('kbdj,ak->abdj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kbde,aekj->abdj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('klde,aekj,bl->abdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('kbde,ak,ej->abdj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        I['m95'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kcdj,di->cijk', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('lkdj,dcli->cijk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('kldj,dcil->cijk', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('lkde,dcli,ej->cijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klde,ecil,dj->cijk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('kldj,cl,di->cijk', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        I['m96'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('kcdj,ak->acdj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kcde,aekj->acdj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klde,aekj,cl->acdj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('kcde,ak,ej->acdj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        I['m97'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('bcjk->bcjk', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('bcjk->bcjk', t2_bbbb, optimize=True)
        I['m98'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('ackj->acjk', t2_abab, optimize=True)
        _m += -0.5 * einsum('ackj->acjk', t2_abab, optimize=True)
        I['m99'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('abkj->abjk', t2_abab, optimize=True)
        _m += 0.5 * einsum('abkj->abjk', t2_abab, optimize=True)
        I['m100'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('bcjl->bcjl', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('bcjl->bcjl', t2_bbbb, optimize=True)
        I['m101'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('ackj->acjk', t2_abab, optimize=True)
        _m += 0.5 * einsum('ackj->acjk', t2_abab, optimize=True)
        I['m102'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('abkj->abjk', t2_abab, optimize=True)
        _m += -0.5 * einsum('abkj->abjk', t2_abab, optimize=True)
        I['m103'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kk->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('kk->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('kd,dk->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kd,dk->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klkl->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,dk,el->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,el,dk->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m104'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kj->jk', f_aa[o, o], optimize=True)
        _m += -1 * einsum('kd,dj->jk', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kldj,dl->jk', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kljd,dl->jk', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,dejl->jk', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,dejl->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,dejl->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klde,dl,ej->jk', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,el,dj->jk', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m105'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ad->ad', f_aa[v, v], optimize=True)
        _m += -1 * einsum('kd,ak->ad', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kaed,ek->ad', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('akde,ek->ad', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,eakl->ad', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,ak,el->ad', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,el->ad', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m106'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('cd->cd', f_aa[v, v], optimize=True)
        _m += -1 * einsum('kd,ck->cd', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kced,ek->cd', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('ckde,ek->cd', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,eckl->cd', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,cekl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,cekl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,ck,el->cd', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ck,el->cd', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m107'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('klij->ijkl', g_aaaa[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,dj,ei->ijkl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m108'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kadj->adjk', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldj,al->adjk', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kaed,ej->adjk', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kled,eajl->adjk', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,aejl->adjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,al,ej->adjk', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m109'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('akjd->adjk', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('lkjd,al->adjk', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('aked,ej->adjk', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lked,eajl->adjk', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kled,aejl->adjk', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lked,al,ej->adjk', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m110'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kcdj->cdjk', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldj,cl->cdjk', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kced,ej->cdjk', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kled,ecjl->cdjk', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,cejl->cdjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,cl,ej->cdjk', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m111'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('ckjd->cdjk', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('lkjd,cl->cdjk', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('cked,ej->cdjk', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lked,ecjl->cdjk', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kled,cejl->cdjk', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lked,cl,ej->cdjk', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m112'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('kldj,di->ijkl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        I['m113'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('eaij->aeij', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('eaij->aeij', t2_aaaa, optimize=True)
        I['m114'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('ecij->ceij', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('ecij->ceij', t2_aaaa, optimize=True)
        I['m115'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kk->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('kk->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('kd,dk->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kd,dk->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klkl->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,dk,el->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,el,dk->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m116'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kj->jk', f_bb[o, o], optimize=True)
        _m += -1 * einsum('kd,dj->jk', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lkdj,dl->jk', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kldj,dl->jk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('lkde,delj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lkde,delj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,dejl->jk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lkde,dl,ej->jk', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,dl,ej->jk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m117'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('ki->ik', f_aa[o, o], optimize=True)
        _m += -1 * einsum('kd,di->ik', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kldi,dl->ik', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('klid,dl->ik', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klde,deil->ik', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,deil->ik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,deil->ik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klde,dl,ei->ik', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,el,di->ik', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m118'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ad->ad', f_aa[v, v], optimize=True)
        _m += -1 * einsum('kd,ak->ad', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kaed,ek->ad', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('akde,ek->ad', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,eakl->ad', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,ak,el->ad', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,el->ad', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m119'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('cd->cd', f_bb[v, v], optimize=True)
        _m += 1 * einsum('kd,ck->cd', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('kced,ek->cd', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kced,ek->cd', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('kled,cl,ek->cd', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('kled,ck,el->cd', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m120'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('klij->ijkl', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('klij->ijkl', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('kldj,di->ijkl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('kldj,di->ijkl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('klid,dj->ijkl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('klid,dj->ijkl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('klde,ej,di->ijkl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,ej,di->ijkl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m121'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('akdj->adjk', g_abab[v, o, v, o], optimize=True)
        _m += 1 * einsum('lkdj,al->adjk', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('akde,ej->adjk', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lkde,aelj->adjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lkde,al,ej->adjk', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m122'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kadi->adik', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldi,al->adik', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kaed,ei->adik', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kled,eail->adik', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('klde,aeil->adik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,al,ei->adik', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m123'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('akid->adik', g_abab[v, o, o, v], optimize=True)
        _m += -1 * einsum('lkid,al->adik', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += 1 * einsum('aked,ei->adik', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lked,eail->adik', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kled,aeil->adik', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lked,al,ei->adik', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m124'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kcdj->cdjk', g_abab[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldj,cl->cdjk', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('kcde,ej->cdjk', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += -1 * einsum('kled,eclj->cdjk', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('klde,ecjl->cdjk', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,cl,ej->cdjk', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m125'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kcdj->cdjk', g_bbbb[o, v, v, o], optimize=True)
        _m += 1 * einsum('kldj,cl->cdjk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('kced,ej->cdjk', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -1 * einsum('lked,eclj->cdjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kled,ecjl->cdjk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kled,cl,ej->cdjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m126'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kcid->cdik', g_abab[o, v, o, v], optimize=True)
        _m += -1 * einsum('klid,cl->cdik', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('kced,ei->cdik', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kled,ecil->cdik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kled,cl,ei->cdik', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m127'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('aeij->aeij', t2_abab, optimize=True)
        _m += -0.5 * einsum('aeij->aeij', t2_abab, optimize=True)
        I['m128'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('ecij->ceij', t2_abab, optimize=True)
        _m += 0.5 * einsum('ecij->ceij', t2_abab, optimize=True)
        I['m129'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.25 * einsum('ackl->ackl', t2_abab, optimize=True)
        _m += 0.25 * einsum('ackl->ackl', t2_abab, optimize=True)
        I['m130'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.25 * einsum('ackl->ackl', t2_abab, optimize=True)
        _m += -0.25 * einsum('ackl->ackl', t2_abab, optimize=True)
        I['m131'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('abil->abil', t2_aaaa, optimize=True)
        _m += -0.5 * einsum('abil->abil', t2_aaaa, optimize=True)
        I['m132'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.25 * einsum('bckl->bckl', t2_abab, optimize=True)
        _m += -0.25 * einsum('bckl->bckl', t2_abab, optimize=True)
        I['m133'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.25 * einsum('bckl->bckl', t2_abab, optimize=True)
        _m += 0.25 * einsum('bckl->bckl', t2_abab, optimize=True)
        I['m134'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kk->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('kk->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('kd,dk->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kd,dk->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klkl->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klde,dekl->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klde,dk,el->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klde,el,dk->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klde,dl,ek->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m135'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kj->jk', f_bb[o, o], optimize=True)
        _m += -1 * einsum('kd,dj->jk', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lkdj,dl->jk', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kldj,dl->jk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('lkde,delj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lkde,delj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,dejl->jk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lkde,dl,ej->jk', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klde,dl,ej->jk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m136'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ad->ad', f_aa[v, v], optimize=True)
        _m += -1 * einsum('kd,ak->ad', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kaed,ek->ad', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('akde,ek->ad', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,eakl->ad', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klde,aekl->ad', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,ak,el->ad', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klde,ak,el->ad', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m137'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('bd->bd', f_bb[v, v], optimize=True)
        _m += -1 * einsum('kd,bk->bd', f_bb[o, v], t1_bb, optimize=True)
        _m += 1 * einsum('kbed,ek->bd', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kbed,ek->bd', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('kled,ebkl->bd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kled,ebkl->bd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kled,ebkl->bd', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kled,bl,ek->bd', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('kled,bk,el->bd', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m138'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('cd->cd', f_bb[v, v], optimize=True)
        _m += 1 * einsum('kd,ck->cd', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('kced,ek->cd', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kced,ek->cd', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kled,eckl->cd', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('kled,cl,ek->cd', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('kled,ck,el->cd', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m139'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('klij->ijkl', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klde,deij->ijkl', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klde,dj,ei->ijkl', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m140'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('akdj->adjk', g_abab[v, o, v, o], optimize=True)
        _m += 1 * einsum('lkdj,al->adjk', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('akde,ej->adjk', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lkde,aelj->adjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lkde,al,ej->adjk', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m141'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kbdj->bdjk', g_abab[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldj,bl->bdjk', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('kbde,ej->bdjk', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += -1 * einsum('kled,eblj->bdjk', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('klde,ebjl->bdjk', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('klde,bl,ej->bdjk', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m142'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('kbdj->bdjk', g_bbbb[o, v, v, o], optimize=True)
        _m += -1 * einsum('kldj,bl->bdjk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('kbed,ej->bdjk', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lked,eblj->bdjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('kled,ebjl->bdjk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('kled,bl,ej->bdjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m143'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kcdj->cdjk', g_abab[o, v, v, o], optimize=True)
        _m += 1 * einsum('kldj,cl->cdjk', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('kcde,ej->cdjk', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kled,eclj->cdjk', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klde,ecjl->cdjk', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('klde,cl,ej->cdjk', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m144'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('kcdj->cdjk', g_bbbb[o, v, v, o], optimize=True)
        _m += 1 * einsum('kldj,cl->cdjk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('kced,ej->cdjk', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -1 * einsum('lked,eclj->cdjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('kled,ecjl->cdjk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kled,cl,ej->cdjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m145'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('kldj,di->ijkl', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        I['m146'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('bk->bk', t1_bb, optimize=True)
        _m += -0.5 * einsum('bk->bk', t1_bb, optimize=True)
        I['m147'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('ak->ak', t1_aa, optimize=True)
        _m += -0.5 * einsum('ak->ak', t1_aa, optimize=True)
        I['m148'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('ak->ak', t1_aa, optimize=True)
        _m += 0.5 * einsum('ak->ak', t1_aa, optimize=True)
        I['m149'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('ebij->beij', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('ebij->beij', t2_bbbb, optimize=True)
        I['m150'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('ecij->ceij', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('ecij->ceij', t2_bbbb, optimize=True)
        I['m151'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.25 * einsum('abkl->abkl', t2_abab, optimize=True)
        _m += 0.25 * einsum('abkl->abkl', t2_abab, optimize=True)
        _m += 0.25 * einsum('abkl->abkl', t2_abab, optimize=True)
        _m += 0.25 * einsum('abkl->abkl', t2_abab, optimize=True)
        I['m152'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('bl->bl', t1_bb, optimize=True)
        _m += 0.5 * einsum('bl->bl', t1_bb, optimize=True)
        I['m153'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('ablj->abjl', t2_abab, optimize=True)
        _m += -0.5 * einsum('ablj->abjl', t2_abab, optimize=True)
        I['m154'] = _m
        del _m
    return I


def eaeom_ccsdt_sigma11_a(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,))
    _t = einsum('a,->a', r1_a, I['m0'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('b,ab->a', r1_a, I['m1'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma12_a(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,))
    _t = einsum('bai,bi->a', r2_aaa, I['m2'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abi,bi->a', r2_abb, I['m3'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bci,abci->a', r2_aaa, I['m4'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bci,abci->a', r2_abb, I['m5'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma13_a(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,))
    _t = einsum('bcaij,ijbc->a', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    pacc(sigma, ((0.25, _t),))
    _t = einsum('bacij,bcij->a', r3_aabab, I['m6'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abcij,bcij->a', r3_aabab, I['m7'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abcij,ijcb->a', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    pacc(sigma, ((-0.25, _t),))
    return sigma


def eaeom_ccsdt_sigma21_aaa(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('b,ai->abi', r1_a, I['m8'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('c,abci->abi', r1_a, I['m9'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('c,abci->abi', r1_a, I['m10'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    return sigma


def eaeom_ccsdt_sigma21_abb(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('a,bi->abi', r1_a, I['m11'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('c,abci->abi', r1_a, I['m12'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma22_aaa(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('abi,->abi', r2_aaa, I['m13'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abj,ij->abi', r2_aaa, I['m14'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbi,ac->abi', r2_aaa, I['m15'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('cbj,acij->abi', r2_aaa, I['m16'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('bcj,acij->abi', r2_abb, I['m17'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('cdi,abcd->abi', r2_aaa, g_aaaa[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _p0 = einsum('cdi,jacd->aij', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aij,bj->abi', _p0, t1_aa, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2)),))
    _p1 = einsum('cdi,jkcd->ijk', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ijk,abjk->abi', _p1, t2_aaaa, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _p4 = einsum('ijk,ak->aij', _p1, t1_aa, optimize=True)
    del _p1
    _t = einsum('aij,bj->abi', _p4, t1_aa, optimize=True)
    del _p4
    pacc(sigma, ((-0.5, _t),))
    _p2 = einsum('cdj,jkcd->k', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('k,abik->abi', _p2, t2_aaaa, optimize=True)
    del _p2
    pacc(sigma, ((-0.5, _t),))
    _p3 = einsum('cdj,kjcd->k', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('k,abik->abi', _p3, I['m18'], optimize=True)
    del _p3
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma22_abb(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('abi,->abi', r2_abb, I['m19'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abj,ij->abi', r2_abb, I['m20'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbi,ac->abi', r2_abb, I['m21'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('aci,bc->abi', r2_abb, I['m22'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbj,acij->abi', r2_abb, I['m23'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('caj,bcij->abi', r2_aaa, I['m24'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acj,bcij->abi', r2_abb, I['m25'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cdi,cdab->abi', r2_abb, g_abab[v, v, v, v], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('cdi,ajcd->aij', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aij,bj->abi', _p0, I['m26'], optimize=True)
    del _p0
    pacc(sigma, ((1, _t),))
    _p1 = einsum('cdi,jbcd->bij', r2_abb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bij,aj->abi', _p1, I['m27'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    _p2 = einsum('cdi,jkcd->ijk', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ijk,abjk->abi', _p2, I['m28'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p5 = einsum('ijk,aj->aik', _p2, t1_aa, optimize=True)
    del _p2
    _t = einsum('aik,bk->abi', _p5, I['m29'], optimize=True)
    del _p5
    pacc(sigma, ((1, _t),))
    _p3 = einsum('cdj,jkcd->k', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('k,abki->abi', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((0.5, _t),))
    _p4 = einsum('cdj,kjcd->k', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('k,abik->abi', _p4, I['m30'], optimize=True)
    del _p4
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma23_aaa(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('cabij,cj->abi', r3_aaaaa, I['m31'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bacij,cj->abi', r3_aabab, I['m32'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cabjk,cijk->abi', r3_aaaaa, I['m33'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bacjk,cijk->abi', r3_aabab, I['m34'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cdbij,acdj->abi', r3_aaaaa, I['m35'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('cbdij,acdj->abi', r3_aabab, I['m36'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    _t = einsum('bcdij,acdj->abi', r3_aabab, I['m37'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2)),))
    return sigma


def eaeom_ccsdt_sigma23_abb(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no))
    _t = einsum('cabji,cj->abi', r3_aabab, I['m38'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acbij,cj->abi', r3_abbbb, I['m39'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cabjk,cijk->abi', r3_aabab, I['m40'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acbjk,cijk->abi', r3_abbbb, I['m41'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cdbji,acdj->abi', r3_aabab, I['m42'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cdbij,acdj->abi', r3_abbbb, I['m43'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cadji,bcdj->abi', r3_aabab, I['m44'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acdji,bcdj->abi', r3_aabab, I['m45'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acdij,bcdj->abi', r3_abbbb, I['m46'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def eaeom_ccsdt_sigma31_aaaaa(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('c,abij->abcij', r1_a, I['m47'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _t = einsum('a,bcij->abcij', r1_a, I['m48'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('c,abij->abcij', r1_a, I['m49'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _t = einsum('c,abij->abcij', r1_a, I['m50'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(2, 1, 0, 3, 4)),))
    _t = einsum('b,acij->abcij', r1_a, I['m51'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('a,bcij->abcij', r1_a, I['m52'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('c,abij->abcij', r1_a, I['m53'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(2, 1, 0, 3, 4)), (1, _t.transpose(2, 1, 0, 4, 3)),))
    _t = einsum('b,acij->abcij', r1_a, I['m54'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p0 = einsum('d,kd->k', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('k,abcijk->abcij', _p0, t3_aaaaaa, optimize=True)
    del _p0
    pacc(sigma, ((-1, _t),))
    _p1 = einsum('d,kadj->ajk', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p1, t2_aaaa, optimize=True)
    del _p1
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p2 = einsum('d,kcdj->cjk', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('cjk,abik->abcij', _p2, t2_aaaa, optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p3 = einsum('d,abed->abe', r1_a, g_aaaa[v, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p4 = einsum('d,bced->bce', r1_a, g_aaaa[v, v, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p4, t2_aaaa, optimize=True)
    del _p4
    pacc(sigma, ((-1, _t),))
    _p5 = einsum('d,kldj->jkl', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('jkl,abcikl->abcij', _p5, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p10 = einsum('jkl,al->ajk', _p5, t1_aa, optimize=True)
    _t = einsum('ajk,bcik->abcij', _p10, t2_aaaa, optimize=True)
    del _p10
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p11 = einsum('jkl,cl->cjk', _p5, t1_aa, optimize=True)
    del _p5
    _t = einsum('cjk,abik->abcij', _p11, t2_aaaa, optimize=True)
    del _p11
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p6 = einsum('d,kaed->aek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aek,ebcijk->abcij', _p6, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p13 = einsum('aek,ecij->acijk', _p6, t2_aaaa, optimize=True)
    del _p6
    _t = einsum('acijk,bk->abcij', _p13, t1_aa, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p7 = einsum('d,akde->aek', r1_a, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aek,cbeijk->abcij', _p7, t3_aabaab, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('d,kced->cek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('cek,eabijk->abcij', _p8, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t),))
    _p17 = einsum('cek,ebij->bcijk', _p8, t2_aaaa, optimize=True)
    del _p8
    _t = einsum('bcijk,ak->abcij', _p17, t1_aa, optimize=True)
    del _p17
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('d,ckde->cek', r1_a, g_abab[v, o, v, v], optimize=True)
    _t = einsum('cek,baeijk->abcij', _p9, t3_aabaab, optimize=True)
    del _p9
    pacc(sigma, ((-1, _t),))
    _p12 = einsum('d,kadj->ajk', r1_a, I['h0'], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p12, t2_aaaa, optimize=True)
    del _p12
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p14 = einsum('d,kbed->bek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _p15 = einsum('bek,ecij->bcijk', _p14, t2_aaaa, optimize=True)
    del _p14
    _t = einsum('bcijk,ak->abcij', _p15, t1_aa, optimize=True)
    del _p15
    pacc(sigma, ((1, _t), (-1, _t.transpose(2, 1, 0, 3, 4)),))
    _p16 = einsum('d,kcdj->cjk', r1_a, I['h0'], optimize=True)
    _t = einsum('cjk,abik->abcij', _p16, t2_aaaa, optimize=True)
    del _p16
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p18 = einsum('d,kd->k', r1_a, I['h1'], optimize=True)
    _t = einsum('k,abcijk->abcij', _p18, t3_aaaaaa, optimize=True)
    del _p18
    pacc(sigma, ((1, _t),))
    _p19 = einsum('d,kd->k', r1_a, I['h2'], optimize=True)
    _t = einsum('k,abcijk->abcij', _p19, t3_aaaaaa, optimize=True)
    del _p19
    pacc(sigma, ((-1, _t),))
    _p20 = einsum('d,kldj->jkl', r1_a, I['h3'], optimize=True)
    _t = einsum('jkl,abcikl->abcij', _p20, t3_aaaaaa, optimize=True)
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p33 = einsum('jkl,al->ajk', _p20, t1_aa, optimize=True)
    _t = einsum('ajk,bcik->abcij', _p33, t2_aaaa, optimize=True)
    del _p33
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p34 = einsum('jkl,cl->cjk', _p20, t1_aa, optimize=True)
    del _p20
    _t = einsum('cjk,abik->abcij', _p34, t2_aaaa, optimize=True)
    del _p34
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p21 = einsum('d,kled->ekl', r1_a, g_aaaa[o, o, v, v], optimize=True)
    _p22 = einsum('ekl,ebcijk->bcijl', _p21, t3_aaaaaa, optimize=True)
    _t = einsum('bcijl,al->abcij', _p22, t1_aa, optimize=True)
    del _p22
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p25 = einsum('ekl,eabijk->abijl', _p21, t3_aaaaaa, optimize=True)
    _t = einsum('abijl,cl->abcij', _p25, t1_aa, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t),))
    _p27 = einsum('ekl,eajl->ajk', _p21, t2_aaaa, optimize=True)
    _t = einsum('ajk,bcik->abcij', _p27, t2_aaaa, optimize=True)
    del _p27
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p29 = einsum('ekl,bckl->bce', _p21, t2_aaaa, optimize=True)
    _t = einsum('bce,eaij->abcij', _p29, t2_aaaa, optimize=True)
    del _p29
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p30 = einsum('ekl,ecjl->cjk', _p21, t2_aaaa, optimize=True)
    _t = einsum('cjk,abik->abcij', _p30, t2_aaaa, optimize=True)
    del _p30
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p32 = einsum('ekl,abkl->abe', _p21, t2_aaaa, optimize=True)
    _t = einsum('abe,ecij->abcij', _p32, t2_aaaa, optimize=True)
    del _p32
    pacc(sigma, ((-0.5, _t),))
    _p35 = einsum('ekl,ecij->cijkl', _p21, t2_aaaa, optimize=True)
    _p36 = einsum('cijkl,al->acijk', _p35, t1_aa, optimize=True)
    del _p35
    _t = einsum('acijk,bk->abcij', _p36, t1_aa, optimize=True)
    del _p36
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p37 = einsum('ekl,eaij->aijkl', _p21, t2_aaaa, optimize=True)
    del _p21
    _p38 = einsum('aijkl,bl->abijk', _p37, t1_aa, optimize=True)
    del _p37
    _t = einsum('abijk,ck->abcij', _p38, t1_aa, optimize=True)
    del _p38
    pacc(sigma, ((1, _t),))
    _p23 = einsum('d,klde->ekl', r1_a, g_abab[o, o, v, v], optimize=True)
    _p24 = einsum('ekl,cbeijl->bcijk', _p23, t3_aabaab, optimize=True)
    _t = einsum('bcijk,ak->abcij', _p24, t1_aa, optimize=True)
    del _p24
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p26 = einsum('ekl,baeijl->abijk', _p23, t3_aabaab, optimize=True)
    _t = einsum('abijk,ck->abcij', _p26, t1_aa, optimize=True)
    del _p26
    pacc(sigma, ((1, _t),))
    _p28 = einsum('ekl,aejl->ajk', _p23, t2_abab, optimize=True)
    _t = einsum('ajk,bcik->abcij', _p28, t2_aaaa, optimize=True)
    del _p28
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p31 = einsum('ekl,cejl->cjk', _p23, t2_abab, optimize=True)
    del _p23
    _t = einsum('cjk,abik->abcij', _p31, t2_aaaa, optimize=True)
    del _p31
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma


def eaeom_ccsdt_sigma31_aabab(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('b,acij->abcij', r1_a, I['m55'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('a,bcij->abcij', r1_a, I['m56'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('b,acij->abcij', r1_a, I['m57'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p0 = einsum('d,kd->k', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('k,abcikj->abcij', _p0, t3_aabaab, optimize=True)
    del _p0
    pacc(sigma, ((1, _t),))
    _p1 = einsum('d,akdj->ajk', r1_a, g_abab[v, o, v, o], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p1, t2_abab, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p2 = einsum('d,kadi->aik', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('aik,bckj->abcij', _p2, t2_abab, optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p3 = einsum('d,kcdj->cjk', r1_a, g_abab[o, v, v, o], optimize=True)
    _t = einsum('cjk,abik->abcij', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((1, _t),))
    _p4 = einsum('d,abed->abe', r1_a, g_aaaa[v, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((-1, _t),))
    _p5 = einsum('d,acde->ace', r1_a, g_abab[v, v, v, v], optimize=True)
    _t = einsum('ace,beij->abcij', _p5, t2_abab, optimize=True)
    del _p5
    pacc(sigma, ((1, _t),))
    _p6 = einsum('d,bcde->bce', r1_a, g_abab[v, v, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p6, t2_abab, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('d,kldj->jkl', r1_a, g_abab[o, o, v, o], optimize=True)
    _t = einsum('jkl,abcikl->abcij', _p7, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('jkl,abcikl->abcij', _p7, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _p12 = einsum('jkl,ak->ajl', _p7, t1_aa, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p12, t2_abab, optimize=True)
    del _p12
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p14 = einsum('jkl,cl->cjk', _p7, t1_bb, optimize=True)
    del _p7
    _t = einsum('cjk,abik->abcij', _p14, t2_aaaa, optimize=True)
    del _p14
    pacc(sigma, ((-1, _t),))
    _p8 = einsum('d,kldi->ikl', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ikl,abclkj->abcij', _p8, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _p13 = einsum('ikl,al->aik', _p8, t1_aa, optimize=True)
    del _p8
    _t = einsum('aik,bckj->abcij', _p13, t2_abab, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('d,kaed->aek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aek,ebcikj->abcij', _p9, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p17 = einsum('aek,ecij->acijk', _p9, t2_abab, optimize=True)
    del _p9
    _t = einsum('acijk,bk->abcij', _p17, t1_aa, optimize=True)
    del _p17
    pacc(sigma, ((-1, _t),))
    _p10 = einsum('d,akde->aek', r1_a, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aek,becijk->abcij', _p10, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p18 = einsum('aek,beij->abijk', _p10, t2_abab, optimize=True)
    del _p10
    _t = einsum('abijk,ck->abcij', _p18, t1_bb, optimize=True)
    del _p18
    pacc(sigma, ((-1, _t),))
    _p11 = einsum('d,kcde->cek', r1_a, g_abab[o, v, v, v], optimize=True)
    _t = einsum('cek,baeikj->abcij', _p11, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p24 = einsum('cek,beij->bcijk', _p11, t2_abab, optimize=True)
    del _p11
    _t = einsum('bcijk,ak->abcij', _p24, t1_aa, optimize=True)
    del _p24
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p15 = einsum('d,akdj->ajk', r1_a, I['h4'], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p16 = einsum('d,kadi->aik', r1_a, I['h0'], optimize=True)
    _t = einsum('aik,bckj->abcij', _p16, t2_abab, optimize=True)
    del _p16
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p19 = einsum('d,kbed->bek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _p20 = einsum('bek,ecij->bcijk', _p19, t2_abab, optimize=True)
    del _p19
    _t = einsum('bcijk,ak->abcij', _p20, t1_aa, optimize=True)
    del _p20
    pacc(sigma, ((1, _t),))
    _p21 = einsum('d,bkde->bek', r1_a, g_abab[v, o, v, v], optimize=True)
    _p22 = einsum('bek,aeij->abijk', _p21, t2_abab, optimize=True)
    del _p21
    _t = einsum('abijk,ck->abcij', _p22, t1_bb, optimize=True)
    del _p22
    pacc(sigma, ((1, _t),))
    _p23 = einsum('d,kcdj->cjk', r1_a, I['h5'], optimize=True)
    _t = einsum('cjk,abik->abcij', _p23, t2_aaaa, optimize=True)
    del _p23
    pacc(sigma, ((1, _t),))
    _p25 = einsum('d,kd->k', r1_a, I['h1'], optimize=True)
    _t = einsum('k,abcikj->abcij', _p25, t3_aabaab, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t),))
    _p26 = einsum('d,kd->k', r1_a, I['h2'], optimize=True)
    _t = einsum('k,abcikj->abcij', _p26, t3_aabaab, optimize=True)
    del _p26
    pacc(sigma, ((1, _t),))
    _p27 = einsum('d,kldj->jkl', r1_a, I['h6'], optimize=True)
    _t = einsum('jkl,abcikl->abcij', _p27, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('jkl,abcikl->abcij', _p27, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _p41 = einsum('jkl,ak->ajl', _p27, t1_aa, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p41, t2_abab, optimize=True)
    del _p41
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p43 = einsum('jkl,cl->cjk', _p27, t1_bb, optimize=True)
    del _p27
    _t = einsum('cjk,abik->abcij', _p43, t2_aaaa, optimize=True)
    del _p43
    pacc(sigma, ((-1, _t),))
    _p28 = einsum('d,kldi->ikl', r1_a, I['h3'], optimize=True)
    _t = einsum('ikl,abclkj->abcij', _p28, t3_aabaab, optimize=True)
    pacc(sigma, ((0.5, _t),))
    _p42 = einsum('ikl,al->aik', _p28, t1_aa, optimize=True)
    del _p28
    _t = einsum('aik,bckj->abcij', _p42, t2_abab, optimize=True)
    del _p42
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p29 = einsum('d,kled->ekl', r1_a, g_aaaa[o, o, v, v], optimize=True)
    _p30 = einsum('ekl,ebcikj->bcijl', _p29, t3_aabaab, optimize=True)
    _t = einsum('bcijl,al->abcij', _p30, t1_aa, optimize=True)
    del _p30
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p35 = einsum('ekl,eail->aik', _p29, t2_aaaa, optimize=True)
    _t = einsum('aik,bckj->abcij', _p35, t2_abab, optimize=True)
    del _p35
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p38 = einsum('ekl,eclj->cjk', _p29, t2_abab, optimize=True)
    _t = einsum('cjk,abik->abcij', _p38, t2_aaaa, optimize=True)
    del _p38
    pacc(sigma, ((-1, _t),))
    _p40 = einsum('ekl,abkl->abe', _p29, t2_aaaa, optimize=True)
    _t = einsum('abe,ecij->abcij', _p40, t2_abab, optimize=True)
    del _p40
    pacc(sigma, ((-0.5, _t),))
    _p44 = einsum('ekl,ecij->cijkl', _p29, t2_abab, optimize=True)
    del _p29
    _p45 = einsum('cijkl,al->acijk', _p44, t1_aa, optimize=True)
    del _p44
    _t = einsum('acijk,bk->abcij', _p45, t1_aa, optimize=True)
    del _p45
    pacc(sigma, ((1, _t),))
    _p31 = einsum('d,klde->ekl', r1_a, g_abab[o, o, v, v], optimize=True)
    _p32 = einsum('ekl,becijl->bcijk', _p31, t3_abbabb, optimize=True)
    _t = einsum('bcijk,ak->abcij', _p32, t1_aa, optimize=True)
    del _p32
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p33 = einsum('ekl,baeikj->abijl', _p31, t3_aabaab, optimize=True)
    _t = einsum('abijl,cl->abcij', _p33, t1_bb, optimize=True)
    del _p33
    pacc(sigma, ((1, _t),))
    _p34 = einsum('ekl,aekj->ajl', _p31, t2_abab, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p34, t2_abab, optimize=True)
    del _p34
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p36 = einsum('ekl,aeil->aik', _p31, t2_abab, optimize=True)
    _t = einsum('aik,bckj->abcij', _p36, t2_abab, optimize=True)
    del _p36
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p37 = einsum('ekl,bckl->bce', _p31, t2_abab, optimize=True)
    _t = einsum('bce,aeij->abcij', _p37, I['m58'], optimize=True)
    del _p37
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p39 = einsum('ekl,ecjl->cjk', _p31, t2_bbbb, optimize=True)
    _t = einsum('cjk,abik->abcij', _p39, t2_aaaa, optimize=True)
    del _p39
    pacc(sigma, ((-1, _t),))
    _p46 = einsum('ekl,beij->bijkl', _p31, t2_abab, optimize=True)
    _p47 = einsum('bijkl,ak->abijl', _p46, t1_aa, optimize=True)
    del _p46
    _t = einsum('abijl,cl->abcij', _p47, t1_bb, optimize=True)
    del _p47
    pacc(sigma, ((1, _t),))
    _p48 = einsum('ekl,aeij->aijkl', _p31, t2_abab, optimize=True)
    del _p31
    _p49 = einsum('aijkl,bk->abijl', _p48, t1_aa, optimize=True)
    del _p48
    _t = einsum('abijl,cl->abcij', _p49, t1_bb, optimize=True)
    del _p49
    pacc(sigma, ((-1, _t),))
    return sigma


def eaeom_ccsdt_sigma31_abbbb(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('a,bcij->abcij', r1_a, I['m59'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('a,bcij->abcij', r1_a, I['m60'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('d,kd->k', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('k,abckji->abcij', _p0, t3_abbabb, optimize=True)
    del _p0
    pacc(sigma, ((1, _t),))
    _p1 = einsum('d,akdj->ajk', r1_a, g_abab[v, o, v, o], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p1, t2_bbbb, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p2 = einsum('d,kbdj->bjk', r1_a, g_abab[o, v, v, o], optimize=True)
    _t = einsum('bjk,acki->abcij', _p2, t2_abab, optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p3 = einsum('d,kcdj->cjk', r1_a, g_abab[o, v, v, o], optimize=True)
    _t = einsum('cjk,abki->abcij', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p4 = einsum('d,abde->abe', r1_a, g_abab[v, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p4, t2_bbbb, optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p5 = einsum('d,kldj->jkl', r1_a, g_abab[o, o, v, o], optimize=True)
    _t = einsum('jkl,abckil->abcij', _p5, t3_abbabb, optimize=True)
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('jkl,abckli->abcij', _p5, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p10 = einsum('jkl,ak->ajl', _p5, t1_aa, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p10, t2_bbbb, optimize=True)
    del _p10
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p11 = einsum('jkl,bl->bjk', _p5, t1_bb, optimize=True)
    _t = einsum('bjk,acki->abcij', _p11, t2_abab, optimize=True)
    del _p11
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p12 = einsum('jkl,cl->cjk', _p5, t1_bb, optimize=True)
    del _p5
    _t = einsum('cjk,abki->abcij', _p12, t2_abab, optimize=True)
    del _p12
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p6 = einsum('d,kaed->aek', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aek,ebckji->abcij', _p6, t3_abbabb, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('d,akde->aek', r1_a, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aek,ebcijk->abcij', _p7, t3_bbbbbb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p15 = einsum('aek,ecij->acijk', _p7, t2_bbbb, optimize=True)
    del _p7
    _t = einsum('acijk,bk->abcij', _p15, t1_bb, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p8 = einsum('d,kbde->bek', r1_a, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bek,aeckji->abcij', _p8, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p16 = einsum('bek,ecij->bcijk', _p8, t2_bbbb, optimize=True)
    del _p8
    _t = einsum('bcijk,ak->abcij', _p16, t1_aa, optimize=True)
    del _p16
    pacc(sigma, ((-1, _t),))
    _p9 = einsum('d,kcde->cek', r1_a, g_abab[o, v, v, v], optimize=True)
    _t = einsum('cek,aebkji->abcij', _p9, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p18 = einsum('cek,ebij->bcijk', _p9, t2_bbbb, optimize=True)
    del _p9
    _t = einsum('bcijk,ak->abcij', _p18, t1_aa, optimize=True)
    del _p18
    pacc(sigma, ((1, _t),))
    _p13 = einsum('d,akdj->ajk', r1_a, I['h4'], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p13, t2_bbbb, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p14 = einsum('d,kbdj->bjk', r1_a, I['h5'], optimize=True)
    _t = einsum('bjk,acki->abcij', _p14, t2_abab, optimize=True)
    del _p14
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p17 = einsum('d,kcdj->cjk', r1_a, I['h5'], optimize=True)
    _t = einsum('cjk,abki->abcij', _p17, t2_abab, optimize=True)
    del _p17
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p19 = einsum('d,kd->k', r1_a, I['h1'], optimize=True)
    _t = einsum('k,abckji->abcij', _p19, t3_abbabb, optimize=True)
    del _p19
    pacc(sigma, ((-1, _t),))
    _p20 = einsum('d,kd->k', r1_a, I['h2'], optimize=True)
    _t = einsum('k,abckji->abcij', _p20, t3_abbabb, optimize=True)
    del _p20
    pacc(sigma, ((1, _t),))
    _p21 = einsum('d,kldj->jkl', r1_a, I['h6'], optimize=True)
    _t = einsum('jkl,abckil->abcij', _p21, t3_abbabb, optimize=True)
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('jkl,abckli->abcij', _p21, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p35 = einsum('jkl,ak->ajl', _p21, t1_aa, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p35, t2_bbbb, optimize=True)
    del _p35
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p36 = einsum('jkl,bl->bjk', _p21, t1_bb, optimize=True)
    _t = einsum('bjk,acki->abcij', _p36, t2_abab, optimize=True)
    del _p36
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p37 = einsum('jkl,cl->cjk', _p21, t1_bb, optimize=True)
    del _p21
    _t = einsum('cjk,abki->abcij', _p37, t2_abab, optimize=True)
    del _p37
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p22 = einsum('d,kled->ekl', r1_a, g_aaaa[o, o, v, v], optimize=True)
    _p23 = einsum('ekl,ebckji->bcijl', _p22, t3_abbabb, optimize=True)
    _t = einsum('bcijl,al->abcij', _p23, t1_aa, optimize=True)
    del _p23
    pacc(sigma, ((1, _t),))
    _p29 = einsum('ekl,eblj->bjk', _p22, t2_abab, optimize=True)
    _t = einsum('bjk,acki->abcij', _p29, t2_abab, optimize=True)
    del _p29
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p32 = einsum('ekl,eclj->cjk', _p22, t2_abab, optimize=True)
    del _p22
    _t = einsum('cjk,abki->abcij', _p32, t2_abab, optimize=True)
    del _p32
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p24 = einsum('d,klde->ekl', r1_a, g_abab[o, o, v, v], optimize=True)
    _p25 = einsum('ekl,ebcijl->bcijk', _p24, t3_bbbbbb, optimize=True)
    _t = einsum('bcijk,ak->abcij', _p25, t1_aa, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t),))
    _p26 = einsum('ekl,aeckji->acijl', _p24, t3_abbabb, optimize=True)
    _t = einsum('acijl,bl->abcij', _p26, t1_bb, optimize=True)
    del _p26
    pacc(sigma, ((-1, _t),))
    _p27 = einsum('ekl,aebkji->abijl', _p24, t3_abbabb, optimize=True)
    _t = einsum('abijl,cl->abcij', _p27, t1_bb, optimize=True)
    del _p27
    pacc(sigma, ((1, _t),))
    _p28 = einsum('ekl,aekj->ajl', _p24, t2_abab, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p28, t2_bbbb, optimize=True)
    del _p28
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p30 = einsum('ekl,ebjl->bjk', _p24, t2_bbbb, optimize=True)
    _t = einsum('bjk,acki->abcij', _p30, t2_abab, optimize=True)
    del _p30
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p31 = einsum('ekl,ackl->ace', _p24, t2_abab, optimize=True)
    _t = einsum('ace,beij->abcij', _p31, I['m61'], optimize=True)
    del _p31
    pacc(sigma, ((1, _t),))
    _p33 = einsum('ekl,ecjl->cjk', _p24, t2_bbbb, optimize=True)
    _t = einsum('cjk,abki->abcij', _p33, t2_abab, optimize=True)
    del _p33
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p34 = einsum('ekl,abkl->abe', _p24, t2_abab, optimize=True)
    _t = einsum('abe,ceij->abcij', _p34, I['m62'], optimize=True)
    del _p34
    pacc(sigma, ((1, _t),))
    _p38 = einsum('ekl,ecij->cijkl', _p24, t2_bbbb, optimize=True)
    del _p24
    _p39 = einsum('cijkl,ak->acijl', _p38, t1_aa, optimize=True)
    del _p38
    _t = einsum('acijl,bl->abcij', _p39, t1_bb, optimize=True)
    del _p39
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    return sigma


def eaeom_ccsdt_sigma32_aaaaa(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('bci,aj->abcij', r2_aaa, I['m63'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('abi,cj->abcij', r2_aaa, I['m64'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('bck,aijk->abcij', r2_aaa, I['m65'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('abk,cijk->abcij', r2_aaa, I['m66'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dci,abdj->abcij', r2_aaa, I['m67'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _t = einsum('dai,bcdj->abcij', r2_aaa, I['m68'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('bck,aijk->abcij', r2_aaa, I['m69'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('dci,abdj->abcij', r2_aaa, I['m70'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(2, 1, 0, 3, 4)), (1, _t.transpose(2, 1, 0, 4, 3)),))
    _t = einsum('abk,cijk->abcij', r2_aaa, I['m71'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dbi,acdj->abcij', r2_aaa, I['m72'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p0 = einsum('dck,kldj->cjl', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('cjl,abil->abcij', _p0, t2_aaaa, optimize=True)
    del _p0
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _p1 = einsum('cdk,lkjd->cjl', r2_abb, g_abab[o, o, o, v], optimize=True)
    _t = einsum('cjl,abil->abcij', _p1, t2_aaaa, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(0, 2, 1, 3, 4)), (-1, _t.transpose(0, 2, 1, 4, 3)),))
    _p2 = einsum('dak,kldj->ajl', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p2, t2_aaaa, optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p3 = einsum('adk,lkjd->ajl', r2_abb, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p4 = einsum('dck,kaed->ace', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p4, t2_aaaa, optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p5 = einsum('cdk,aked->ace', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p5, t2_aaaa, optimize=True)
    del _p5
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p6 = einsum('dei,kade->aik', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aik,bcjk->abcij', _p6, t2_aaaa, optimize=True)
    del _p6
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)), (0.5, _t.transpose(1, 0, 2, 3, 4)), (-0.5, _t.transpose(1, 0, 2, 4, 3)),))
    _p7 = einsum('dck,kbed->bce', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p7, t2_aaaa, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t), (1, _t.transpose(2, 1, 0, 3, 4)),))
    _p8 = einsum('cdk,bked->bce', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p8, t2_aaaa, optimize=True)
    del _p8
    pacc(sigma, ((-1, _t), (1, _t.transpose(2, 1, 0, 3, 4)),))
    _p9 = einsum('dbk,kced->bce', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p9, t2_aaaa, optimize=True)
    del _p9
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p10 = einsum('bdk,cked->bce', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p10, t2_aaaa, optimize=True)
    del _p10
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p11 = einsum('dei,kcde->cik', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('cik,abjk->abcij', _p11, t2_aaaa, optimize=True)
    del _p11
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p12 = einsum('dck,kled->cel', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cel,eabijl->abcij', _p12, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p27 = einsum('cel,ebij->bcijl', _p12, t2_aaaa, optimize=True)
    _t = einsum('bcijl,al->abcij', _p27, t1_aa, optimize=True)
    del _p27
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p30 = einsum('cel,eaij->acijl', _p12, t2_aaaa, optimize=True)
    del _p12
    _t = einsum('acijl,bl->abcij', _p30, t1_aa, optimize=True)
    del _p30
    pacc(sigma, ((1, _t), (-1, _t.transpose(2, 1, 0, 3, 4)),))
    _p13 = einsum('cdk,lked->cel', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cel,eabijl->abcij', _p13, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p28 = einsum('cel,ebij->bcijl', _p13, t2_aaaa, optimize=True)
    _t = einsum('bcijl,al->abcij', _p28, t1_aa, optimize=True)
    del _p28
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p31 = einsum('cel,eaij->acijl', _p13, t2_aaaa, optimize=True)
    del _p13
    _t = einsum('acijl,bl->abcij', _p31, t1_aa, optimize=True)
    del _p31
    pacc(sigma, ((1, _t), (-1, _t.transpose(2, 1, 0, 3, 4)),))
    _p14 = einsum('dck,klde->cel', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cel,baeijl->abcij', _p14, t3_aabaab, optimize=True)
    del _p14
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p15 = einsum('cdk,kled->cel', r2_abb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('cel,baeijl->abcij', _p15, t3_aabaab, optimize=True)
    del _p15
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p16 = einsum('dak,kled->ael', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcijl->abcij', _p16, t3_aaaaaa, optimize=True)
    del _p16
    pacc(sigma, ((1, _t),))
    _p17 = einsum('adk,lked->ael', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcijl->abcij', _p17, t3_aaaaaa, optimize=True)
    del _p17
    pacc(sigma, ((1, _t),))
    _p18 = einsum('dak,klde->ael', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,cbeijl->abcij', _p18, t3_aabaab, optimize=True)
    del _p18
    pacc(sigma, ((1, _t),))
    _p19 = einsum('adk,kled->ael', r2_abb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ael,cbeijl->abcij', _p19, t3_aabaab, optimize=True)
    del _p19
    pacc(sigma, ((1, _t),))
    _p20 = einsum('dei,klde->ikl', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ikl,abcjkl->abcij', _p20, t3_aaaaaa, optimize=True)
    pacc(sigma, ((0.25, _t), (-0.25, _t.transpose(0, 1, 2, 4, 3)),))
    _p29 = einsum('ikl,al->aik', _p20, t1_aa, optimize=True)
    _t = einsum('aik,bcjk->abcij', _p29, t2_aaaa, optimize=True)
    del _p29
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)), (-0.5, _t.transpose(1, 0, 2, 3, 4)), (0.5, _t.transpose(1, 0, 2, 4, 3)),))
    _p36 = einsum('ikl,cl->cik', _p20, t1_aa, optimize=True)
    del _p20
    _t = einsum('cik,abjk->abcij', _p36, t2_aaaa, optimize=True)
    del _p36
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p21 = einsum('dek,klde->l', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('l,abcijl->abcij', _p21, t3_aaaaaa, optimize=True)
    del _p21
    pacc(sigma, ((0.5, _t),))
    _p22 = einsum('dek,lkde->l', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('l,abcijl->abcij', _p22, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('l,abcijl->abcij', _p22, t3_aaaaaa, optimize=True)
    del _p22
    pacc(sigma, ((-0.5, _t),))
    _p23 = einsum('dck,kldj->cjl', r2_aaa, I['h3'], optimize=True)
    _t = einsum('cjl,abil->abcij', _p23, t2_aaaa, optimize=True)
    del _p23
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(0, 2, 1, 3, 4)), (-1, _t.transpose(0, 2, 1, 4, 3)),))
    _p24 = einsum('cdk,lkdj->cjl', r2_abb, I['h7'], optimize=True)
    _t = einsum('cjl,abil->abcij', _p24, t2_aaaa, optimize=True)
    del _p24
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(0, 2, 1, 3, 4)), (-1, _t.transpose(0, 2, 1, 4, 3)),))
    _p25 = einsum('dak,kldj->ajl', r2_aaa, I['h3'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p25, t2_aaaa, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p26 = einsum('adk,lkdj->ajl', r2_abb, I['h7'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p26, t2_aaaa, optimize=True)
    del _p26
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p32 = einsum('dbk,kled->bel', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _p33 = einsum('bel,eaij->abijl', _p32, t2_aaaa, optimize=True)
    del _p32
    _t = einsum('abijl,cl->abcij', _p33, t1_aa, optimize=True)
    del _p33
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p34 = einsum('bdk,lked->bel', r2_abb, g_abab[o, o, v, v], optimize=True)
    _p35 = einsum('bel,eaij->abijl', _p34, t2_aaaa, optimize=True)
    del _p34
    _t = einsum('abijl,cl->abcij', _p35, t1_aa, optimize=True)
    del _p35
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    return sigma


def eaeom_ccsdt_sigma32_aabab(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('bcj,ai->abcij', r2_abb, I['m73'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('abi,cj->abcij', r2_aaa, I['m74'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bck,aijk->abcij', r2_abb, I['m75'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('abk,cijk->abcij', r2_aaa, I['m76'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbi,acdj->abcij', r2_aaa, I['m77'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dcj,abdi->abcij', r2_abb, I['m78'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bdj,acdi->abcij', r2_abb, I['m79'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dai,bcdj->abcij', r2_aaa, I['m80'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('adj,bcdi->abcij', r2_abb, I['m81'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbi,acdj->abcij', r2_aaa, I['m82'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bdj,acdi->abcij', r2_abb, I['m83'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p0 = einsum('dck,lkdj->cjl', r2_abb, g_abab[o, o, v, o], optimize=True)
    _t = einsum('cjl,abil->abcij', _p0, t2_aaaa, optimize=True)
    del _p0
    pacc(sigma, ((-1, _t),))
    _p1 = einsum('dbk,kldj->bjl', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('bjl,acil->abcij', _p1, t2_abab, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t),))
    _p2 = einsum('bdk,kldj->bjl', r2_abb, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('bjl,acil->abcij', _p2, t2_abab, optimize=True)
    del _p2
    pacc(sigma, ((1, _t),))
    _p3 = einsum('dbk,kldi->bil', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('bil,aclj->abcij', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t),))
    _p4 = einsum('bdk,lkid->bil', r2_abb, g_abab[o, o, o, v], optimize=True)
    _t = einsum('bil,aclj->abcij', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((1, _t),))
    _p5 = einsum('dak,kldj->ajl', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p5, t2_abab, optimize=True)
    del _p5
    pacc(sigma, ((1, _t),))
    _p6 = einsum('adk,kldj->ajl', r2_abb, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p6, t2_abab, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('dak,kldi->ail', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ail,bclj->abcij', _p7, t2_abab, optimize=True)
    del _p7
    pacc(sigma, ((1, _t),))
    _p8 = einsum('adk,lkid->ail', r2_abb, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ail,bclj->abcij', _p8, t2_abab, optimize=True)
    del _p8
    pacc(sigma, ((-1, _t),))
    _p9 = einsum('dck,akde->ace', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('ace,beij->abcij', _p9, t2_abab, optimize=True)
    del _p9
    pacc(sigma, ((-1, _t),))
    _p10 = einsum('dbk,kaed->abe', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((-1, _t),))
    _p11 = einsum('bdk,aked->abe', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p11, t2_abab, optimize=True)
    del _p11
    pacc(sigma, ((-1, _t),))
    _p12 = einsum('dei,kade->aik', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aik,bckj->abcij', _p12, t2_abab, optimize=True)
    del _p12
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p13 = einsum('dej,akde->ajk', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('ajk,bcik->abcij', _p13, I['m84'], optimize=True)
    del _p13
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p14 = einsum('dck,bkde->bce', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p14, t2_abab, optimize=True)
    del _p14
    pacc(sigma, ((1, _t),))
    _p15 = einsum('dak,kbed->abe', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((1, _t),))
    _p16 = einsum('adk,bked->abe', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p16, t2_abab, optimize=True)
    del _p16
    pacc(sigma, ((1, _t),))
    _p17 = einsum('dbk,kcde->bce', r2_aaa, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p17, t2_abab, optimize=True)
    del _p17
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p18 = einsum('bdk,kced->bce', r2_abb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p18, t2_abab, optimize=True)
    del _p18
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p19 = einsum('dej,kcde->cjk', r2_abb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('cjk,abik->abcij', _p19, I['m85'], optimize=True)
    del _p19
    pacc(sigma, ((1, _t),))
    _p20 = einsum('dck,lkde->cel', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cel,baeilj->abcij', _p20, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p42 = einsum('cel,beij->bcijl', _p20, t2_abab, optimize=True)
    _t = einsum('bcijl,al->abcij', _p42, t1_aa, optimize=True)
    del _p42
    pacc(sigma, ((1, _t),))
    _p47 = einsum('cel,aeij->acijl', _p20, t2_abab, optimize=True)
    del _p20
    _t = einsum('acijl,bl->abcij', _p47, t1_aa, optimize=True)
    del _p47
    pacc(sigma, ((-1, _t),))
    _p21 = einsum('dbk,kled->bel', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bel,eacilj->abcij', _p21, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p43 = einsum('bel,ecij->bcijl', _p21, t2_abab, optimize=True)
    del _p21
    _t = einsum('bcijl,al->abcij', _p43, t1_aa, optimize=True)
    del _p43
    pacc(sigma, ((1, _t),))
    _p22 = einsum('dbk,klde->bel', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bel,aecijl->abcij', _p22, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p50 = einsum('bel,aeij->abijl', _p22, t2_abab, optimize=True)
    del _p22
    _t = einsum('abijl,cl->abcij', _p50, t1_bb, optimize=True)
    del _p50
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p23 = einsum('bdk,lked->bel', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bel,eacilj->abcij', _p23, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p44 = einsum('bel,ecij->bcijl', _p23, t2_abab, optimize=True)
    del _p23
    _t = einsum('bcijl,al->abcij', _p44, t1_aa, optimize=True)
    del _p44
    pacc(sigma, ((1, _t),))
    _p24 = einsum('bdk,kled->bel', r2_abb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('bel,aecijl->abcij', _p24, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p51 = einsum('bel,aeij->abijl', _p24, t2_abab, optimize=True)
    del _p24
    _t = einsum('abijl,cl->abcij', _p51, t1_bb, optimize=True)
    del _p51
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p25 = einsum('dak,kled->ael', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcilj->abcij', _p25, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p48 = einsum('ael,ecij->acijl', _p25, t2_abab, optimize=True)
    del _p25
    _t = einsum('acijl,bl->abcij', _p48, t1_aa, optimize=True)
    del _p48
    pacc(sigma, ((-1, _t),))
    _p26 = einsum('adk,lked->ael', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcilj->abcij', _p26, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p49 = einsum('ael,ecij->acijl', _p26, t2_abab, optimize=True)
    del _p26
    _t = einsum('acijl,bl->abcij', _p49, t1_aa, optimize=True)
    del _p49
    pacc(sigma, ((-1, _t),))
    _p27 = einsum('dak,klde->ael', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,becijl->abcij', _p27, t3_abbabb, optimize=True)
    del _p27
    pacc(sigma, ((1, _t),))
    _p28 = einsum('adk,kled->ael', r2_abb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ael,becijl->abcij', _p28, t3_abbabb, optimize=True)
    del _p28
    pacc(sigma, ((1, _t),))
    _p29 = einsum('dei,klde->ikl', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ikl,abclkj->abcij', _p29, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _p45 = einsum('ikl,al->aik', _p29, t1_aa, optimize=True)
    del _p29
    _t = einsum('aik,bckj->abcij', _p45, t2_abab, optimize=True)
    del _p45
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p30 = einsum('dej,klde->jkl', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('jkl,abcikl->abcij', _p30, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _t = einsum('jkl,abcikl->abcij', _p30, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _t = einsum('jkl,abcikl->abcij', _p30, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _t = einsum('jkl,abcikl->abcij', _p30, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _p46 = einsum('jkl,ak->ajl', _p30, t1_aa, optimize=True)
    _t = einsum('ajl,bcil->abcij', _p46, I['m86'], optimize=True)
    del _p46
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p52 = einsum('jkl,cl->cjk', _p30, t1_bb, optimize=True)
    del _p30
    _t = einsum('cjk,abik->abcij', _p52, I['m87'], optimize=True)
    del _p52
    pacc(sigma, ((1, _t),))
    _p31 = einsum('dek,klde->l', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('l,abcilj->abcij', _p31, t3_aabaab, optimize=True)
    del _p31
    pacc(sigma, ((-0.5, _t),))
    _p32 = einsum('dek,lkde->l', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('l,abcilj->abcij', _p32, t3_aabaab, optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('l,abcilj->abcij', _p32, t3_aabaab, optimize=True)
    del _p32
    pacc(sigma, ((0.5, _t),))
    _p33 = einsum('dck,lkdj->cjl', r2_abb, I['h6'], optimize=True)
    _t = einsum('cjl,abil->abcij', _p33, t2_aaaa, optimize=True)
    del _p33
    pacc(sigma, ((-1, _t),))
    _p34 = einsum('dbk,kldj->bjl', r2_aaa, I['h6'], optimize=True)
    _t = einsum('bjl,acil->abcij', _p34, t2_abab, optimize=True)
    del _p34
    pacc(sigma, ((-1, _t),))
    _p35 = einsum('bdk,kldj->bjl', r2_abb, I['h8'], optimize=True)
    _t = einsum('bjl,acil->abcij', _p35, t2_abab, optimize=True)
    del _p35
    pacc(sigma, ((-1, _t),))
    _p36 = einsum('dbk,kldi->bil', r2_aaa, I['h3'], optimize=True)
    _t = einsum('bil,aclj->abcij', _p36, t2_abab, optimize=True)
    del _p36
    pacc(sigma, ((1, _t),))
    _p37 = einsum('bdk,lkdi->bil', r2_abb, I['h7'], optimize=True)
    _t = einsum('bil,aclj->abcij', _p37, t2_abab, optimize=True)
    del _p37
    pacc(sigma, ((1, _t),))
    _p38 = einsum('dak,kldj->ajl', r2_aaa, I['h6'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p38, t2_abab, optimize=True)
    del _p38
    pacc(sigma, ((1, _t),))
    _p39 = einsum('adk,kldj->ajl', r2_abb, I['h8'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p39, t2_abab, optimize=True)
    del _p39
    pacc(sigma, ((1, _t),))
    _p40 = einsum('dak,kldi->ail', r2_aaa, I['h3'], optimize=True)
    _t = einsum('ail,bclj->abcij', _p40, t2_abab, optimize=True)
    del _p40
    pacc(sigma, ((-1, _t),))
    _p41 = einsum('adk,lkdi->ail', r2_abb, I['h7'], optimize=True)
    _t = einsum('ail,bclj->abcij', _p41, t2_abab, optimize=True)
    del _p41
    pacc(sigma, ((-1, _t),))
    return sigma


def eaeom_ccsdt_sigma32_abbbb(r2_aaa, r2_abb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('aci,bj->abcij', r2_abb, I['m88'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('abi,cj->abcij', r2_abb, I['m89'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ack,bijk->abcij', r2_abb, I['m90'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abk,cijk->abcij', r2_abb, I['m91'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dci,abdj->abcij', r2_abb, I['m92'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _t = einsum('adi,bcdj->abcij', r2_abb, I['m93'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ack,bijk->abcij', r2_abb, I['m94'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dci,abdj->abcij', r2_abb, I['m95'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('abk,cijk->abcij', r2_abb, I['m96'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dbi,acdj->abcij', r2_abb, I['m97'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p0 = einsum('dck,lkdj->cjl', r2_abb, g_abab[o, o, v, o], optimize=True)
    _t = einsum('cjl,abli->abcij', _p0, t2_abab, optimize=True)
    del _p0
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _p1 = einsum('dak,kldj->ajl', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p1, t2_bbbb, optimize=True)
    del _p1
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p2 = einsum('adk,kldj->ajl', r2_abb, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p2, t2_bbbb, optimize=True)
    del _p2
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p3 = einsum('dck,akde->ace', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p3, t2_bbbb, optimize=True)
    del _p3
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p4 = einsum('dei,akde->aik', r2_abb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aik,bcjk->abcij', _p4, I['m98'], optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p5 = einsum('dei,kbde->bik', r2_abb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bik,acjk->abcij', _p5, I['m99'], optimize=True)
    del _p5
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p6 = einsum('dak,kbde->abe', r2_aaa, g_abab[o, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p6, t2_bbbb, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('adk,kbed->abe', r2_abb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p7, t2_bbbb, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t),))
    _p8 = einsum('dak,kcde->ace', r2_aaa, g_abab[o, v, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p8, t2_bbbb, optimize=True)
    del _p8
    pacc(sigma, ((1, _t),))
    _p9 = einsum('adk,kced->ace', r2_abb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p9, t2_bbbb, optimize=True)
    del _p9
    pacc(sigma, ((1, _t),))
    _p10 = einsum('dei,kcde->cik', r2_abb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('cik,abjk->abcij', _p10, I['m100'], optimize=True)
    del _p10
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p11 = einsum('dck,lkde->cel', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cel,aeblji->abcij', _p11, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p22 = einsum('cel,ebij->bcijl', _p11, t2_bbbb, optimize=True)
    del _p11
    _t = einsum('bcijl,al->abcij', _p22, t1_aa, optimize=True)
    del _p22
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 2, 1, 3, 4)),))
    _p12 = einsum('dak,kled->ael', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ael,ebclji->abcij', _p12, t3_abbabb, optimize=True)
    del _p12
    pacc(sigma, ((-1, _t),))
    _p13 = einsum('adk,lked->ael', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,ebclji->abcij', _p13, t3_abbabb, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t),))
    _p14 = einsum('dak,klde->ael', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcijl->abcij', _p14, t3_bbbbbb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p25 = einsum('ael,ecij->acijl', _p14, t2_bbbb, optimize=True)
    _t = einsum('acijl,bl->abcij', _p25, t1_bb, optimize=True)
    del _p25
    pacc(sigma, ((1, _t),))
    _p27 = einsum('ael,ebij->abijl', _p14, t2_bbbb, optimize=True)
    del _p14
    _t = einsum('abijl,cl->abcij', _p27, t1_bb, optimize=True)
    del _p27
    pacc(sigma, ((-1, _t),))
    _p15 = einsum('adk,kled->ael', r2_abb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ael,ebcijl->abcij', _p15, t3_bbbbbb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p26 = einsum('ael,ecij->acijl', _p15, t2_bbbb, optimize=True)
    _t = einsum('acijl,bl->abcij', _p26, t1_bb, optimize=True)
    del _p26
    pacc(sigma, ((1, _t),))
    _p28 = einsum('ael,ebij->abijl', _p15, t2_bbbb, optimize=True)
    del _p15
    _t = einsum('abijl,cl->abcij', _p28, t1_bb, optimize=True)
    del _p28
    pacc(sigma, ((-1, _t),))
    _p16 = einsum('dei,klde->ikl', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ikl,abckjl->abcij', _p16, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ikl,abckjl->abcij', _p16, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ikl,abcklj->abcij', _p16, t3_abbabb, optimize=True)
    pacc(sigma, ((0.25, _t), (-0.25, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ikl,abcklj->abcij', _p16, t3_abbabb, optimize=True)
    pacc(sigma, ((0.25, _t), (-0.25, _t.transpose(0, 1, 2, 4, 3)),))
    _p23 = einsum('ikl,ak->ail', _p16, t1_aa, optimize=True)
    _t = einsum('ail,bcjl->abcij', _p23, I['m101'], optimize=True)
    del _p23
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p24 = einsum('ikl,bl->bik', _p16, t1_bb, optimize=True)
    _t = einsum('bik,acjk->abcij', _p24, I['m102'], optimize=True)
    del _p24
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p29 = einsum('ikl,cl->cik', _p16, t1_bb, optimize=True)
    del _p16
    _t = einsum('cik,abjk->abcij', _p29, I['m103'], optimize=True)
    del _p29
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p17 = einsum('dek,klde->l', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('l,abclji->abcij', _p17, t3_abbabb, optimize=True)
    del _p17
    pacc(sigma, ((-0.5, _t),))
    _p18 = einsum('dek,lkde->l', r2_abb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('l,abclji->abcij', _p18, t3_abbabb, optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('l,abclji->abcij', _p18, t3_abbabb, optimize=True)
    del _p18
    pacc(sigma, ((0.5, _t),))
    _p19 = einsum('dck,lkdj->cjl', r2_abb, I['h6'], optimize=True)
    _t = einsum('cjl,abli->abcij', _p19, t2_abab, optimize=True)
    del _p19
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _p20 = einsum('dak,kldj->ajl', r2_aaa, I['h6'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p20, t2_bbbb, optimize=True)
    del _p20
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p21 = einsum('adk,kldj->ajl', r2_abb, I['h8'], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p21, t2_bbbb, optimize=True)
    del _p21
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma


def eaeom_ccsdt_sigma33_aaaaa(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('abcij,->abcij', r3_aaaaa, I['m104'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abcik,jk->abcij', r3_aaaaa, I['m105'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dbcij,ad->abcij', r3_aaaaa, I['m106'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('dabij,cd->abcij', r3_aaaaa, I['m107'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abckl,ijkl->abcij', r3_aaaaa, I['m108'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbcik,adjk->abcij', r3_aaaaa, I['m109'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('cbdik,adjk->abcij', r3_aabab, I['m110'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('dabik,cdjk->abcij', r3_aaaaa, I['m111'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('badik,cdjk->abcij', r3_aabab, I['m112'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('decij,deab->abcij', r3_aaaaa, g_aaaa[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 2, 1, 3, 4)), (0.5, _t.transpose(2, 0, 1, 3, 4)),))
    _t = einsum('abckl,ijkl->abcij', r3_aaaaa, I['m113'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p0 = einsum('decij,kade->acijk', r3_aaaaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('acijk,bk->abcij', _p0, t1_aa, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 2, 1, 3, 4)),))
    _p1 = einsum('decij,kbde->bcijk', r3_aaaaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p1, t1_aa, optimize=True)
    del _p1
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(2, 1, 0, 3, 4)),))
    _p2 = einsum('debij,kcde->bcijk', r3_aaaaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p2, t1_aa, optimize=True)
    del _p2
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p3 = einsum('dbckl,kled->bce', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bce,eaij->abcij', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p4 = einsum('cbdkl,kled->bce', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p4, I['m114'], optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p5 = einsum('dabkl,kled->abe', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p5, t2_aaaa, optimize=True)
    del _p5
    pacc(sigma, ((-0.5, _t),))
    _p6 = einsum('badkl,kled->abe', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('abe,ceij->abcij', _p6, I['m115'], optimize=True)
    del _p6
    pacc(sigma, ((1, _t),))
    _p7 = einsum('decij,klde->cijkl', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cijkl,abkl->abcij', _p7, t2_aaaa, optimize=True)
    pacc(sigma, ((0.25, _t), (-0.25, _t.transpose(0, 2, 1, 3, 4)),))
    _p15 = einsum('cijkl,al->acijk', _p7, t1_aa, optimize=True)
    del _p7
    _t = einsum('acijk,bk->abcij', _p15, t1_aa, optimize=True)
    del _p15
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 2, 1, 3, 4)),))
    _p8 = einsum('decik,klde->cil', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cil,abjl->abcij', _p8, t2_aaaa, optimize=True)
    del _p8
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)), (0.5, _t.transpose(0, 2, 1, 3, 4)), (-0.5, _t.transpose(0, 2, 1, 4, 3)),))
    _p9 = einsum('dceik,lkde->cil', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cil,abjl->abcij', _p9, t2_aaaa, optimize=True)
    del _p9
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)), (0.5, _t.transpose(0, 2, 1, 3, 4)), (-0.5, _t.transpose(0, 2, 1, 4, 3)),))
    _p10 = einsum('cdeik,lkde->cil', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cil,abjl->abcij', _p10, t2_aaaa, optimize=True)
    del _p10
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)), (-0.5, _t.transpose(0, 2, 1, 3, 4)), (0.5, _t.transpose(0, 2, 1, 4, 3)),))
    _p11 = einsum('deaij,klde->aijkl', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('aijkl,bckl->abcij', _p11, t2_aaaa, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _p16 = einsum('aijkl,bl->abijk', _p11, t1_aa, optimize=True)
    del _p11
    _t = einsum('abijk,ck->abcij', _p16, t1_aa, optimize=True)
    del _p16
    pacc(sigma, ((-0.5, _t),))
    _p12 = einsum('deaik,klde->ail', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p12, t2_aaaa, optimize=True)
    del _p12
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p13 = einsum('daeik,lkde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p13, t2_aaaa, optimize=True)
    del _p13
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p14 = einsum('adeik,lkde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p14, t2_aaaa, optimize=True)
    del _p14
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma


def eaeom_ccsdt_sigma33_aabab(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('abcij,->abcij', r3_aabab, I['m116'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abcik,jk->abcij', r3_aabab, I['m117'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abckj,ik->abcij', r3_aabab, I['m118'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbcij,ad->abcij', r3_aabab, I['m119'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('badij,cd->abcij', r3_aabab, I['m120'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abckl,ijkl->abcij', r3_aabab, I['m121'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbcik,adjk->abcij', r3_aabab, I['m122'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('dbckj,adik->abcij', r3_aabab, I['m123'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bdcjk,adik->abcij', r3_abbbb, I['m124'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('dabik,cdjk->abcij', r3_aaaaa, I['m125'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('badik,cdjk->abcij', r3_aabab, I['m126'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('badkj,cdik->abcij', r3_aabab, I['m127'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('decij,abde->abcij', r3_aabab, g_aaaa[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('dbeij,deac->abcij', r3_aabab, g_abab[v, v, v, v], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p0 = einsum('decij,kade->acijk', r3_aabab, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('acijk,bk->abcij', _p0, t1_aa, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t),))
    _p1 = einsum('dbeij,akde->abijk', r3_aabab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abijk,ck->abcij', _p1, t1_bb, optimize=True)
    del _p1
    pacc(sigma, ((-0.5, _t),))
    _p2 = einsum('bdeij,akde->abijk', r3_aabab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abijk,ck->abcij', _p2, t1_bb, optimize=True)
    del _p2
    pacc(sigma, ((0.5, _t),))
    _p3 = einsum('decij,kbde->bcijk', r3_aabab, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p3, t1_aa, optimize=True)
    del _p3
    pacc(sigma, ((-0.5, _t),))
    _p4 = einsum('daeij,bkde->abijk', r3_aabab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abijk,ck->abcij', _p4, t1_bb, optimize=True)
    del _p4
    pacc(sigma, ((0.5, _t),))
    _p5 = einsum('adeij,bkde->abijk', r3_aabab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('abijk,ck->abcij', _p5, t1_bb, optimize=True)
    del _p5
    pacc(sigma, ((-0.5, _t),))
    _p6 = einsum('dbeij,kcde->bcijk', r3_aabab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p6, t1_aa, optimize=True)
    del _p6
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p7 = einsum('bdeij,kcde->bcijk', r3_aabab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p7, t1_aa, optimize=True)
    del _p7
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('dbckl,klde->bce', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p8, I['m128'], optimize=True)
    del _p8
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('bdckl,kled->bce', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('bce,aeij->abcij', _p9, t2_abab, optimize=True)
    del _p9
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p10 = einsum('dabkl,kled->abe', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((-0.5, _t),))
    _p11 = einsum('badkl,kled->abe', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('abe,ceij->abcij', _p11, I['m129'], optimize=True)
    del _p11
    pacc(sigma, ((1, _t),))
    _p12 = einsum('decij,klde->cijkl', r3_aabab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cijkl,abkl->abcij', _p12, t2_aaaa, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _p31 = einsum('cijkl,al->acijk', _p12, t1_aa, optimize=True)
    del _p12
    _t = einsum('acijk,bk->abcij', _p31, t1_aa, optimize=True)
    del _p31
    pacc(sigma, ((-0.5, _t),))
    _p13 = einsum('dbeij,klde->bijkl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bijkl,ackl->abcij', _p13, I['m130'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p32 = einsum('bijkl,ak->abijl', _p13, t1_aa, optimize=True)
    del _p13
    _t = einsum('abijl,cl->abcij', _p32, t1_bb, optimize=True)
    del _p32
    pacc(sigma, ((0.5, _t),))
    _p14 = einsum('bdeij,klde->bijkl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bijkl,ackl->abcij', _p14, I['m131'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p33 = einsum('bijkl,ak->abijl', _p14, t1_aa, optimize=True)
    del _p14
    _t = einsum('abijl,cl->abcij', _p33, t1_bb, optimize=True)
    del _p33
    pacc(sigma, ((-0.5, _t),))
    _p15 = einsum('debik,klde->bil', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bil,aclj->abcij', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((-0.5, _t),))
    _p16 = einsum('dbeik,lkde->bil', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bil,aclj->abcij', _p16, t2_abab, optimize=True)
    del _p16
    pacc(sigma, ((-0.5, _t),))
    _p17 = einsum('bdeik,lkde->bil', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bil,aclj->abcij', _p17, t2_abab, optimize=True)
    del _p17
    pacc(sigma, ((0.5, _t),))
    _p18 = einsum('deckj,klde->cjl', r3_aabab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cjl,abil->abcij', _p18, t2_aaaa, optimize=True)
    del _p18
    pacc(sigma, ((-0.5, _t),))
    _p19 = einsum('decjk,lkde->cjl', r3_abbbb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cjl,abil->abcij', _p19, I['m132'], optimize=True)
    del _p19
    pacc(sigma, ((1, _t),))
    _p20 = einsum('dbekj,klde->bjl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bjl,acil->abcij', _p20, t2_abab, optimize=True)
    del _p20
    pacc(sigma, ((-0.5, _t),))
    _p21 = einsum('bdekj,klde->bjl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bjl,acil->abcij', _p21, t2_abab, optimize=True)
    del _p21
    pacc(sigma, ((0.5, _t),))
    _p22 = einsum('bdejk,kled->bjl', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('bjl,acil->abcij', _p22, t2_abab, optimize=True)
    del _p22
    pacc(sigma, ((0.5, _t),))
    _p23 = einsum('daeij,klde->aijkl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('aijkl,bckl->abcij', _p23, I['m133'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p34 = einsum('aijkl,bk->abijl', _p23, t1_aa, optimize=True)
    del _p23
    _t = einsum('abijl,cl->abcij', _p34, t1_bb, optimize=True)
    del _p34
    pacc(sigma, ((-0.5, _t),))
    _p24 = einsum('adeij,klde->aijkl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('aijkl,bckl->abcij', _p24, I['m134'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p35 = einsum('aijkl,bk->abijl', _p24, t1_aa, optimize=True)
    del _p24
    _t = einsum('abijl,cl->abcij', _p35, t1_bb, optimize=True)
    del _p35
    pacc(sigma, ((0.5, _t),))
    _p25 = einsum('deaik,klde->ail', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ail,bclj->abcij', _p25, t2_abab, optimize=True)
    del _p25
    pacc(sigma, ((0.5, _t),))
    _p26 = einsum('daeik,lkde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bclj->abcij', _p26, t2_abab, optimize=True)
    del _p26
    pacc(sigma, ((0.5, _t),))
    _p27 = einsum('adeik,lkde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bclj->abcij', _p27, t2_abab, optimize=True)
    del _p27
    pacc(sigma, ((-0.5, _t),))
    _p28 = einsum('daekj,klde->ajl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p28, t2_abab, optimize=True)
    del _p28
    pacc(sigma, ((0.5, _t),))
    _p29 = einsum('adekj,klde->ajl', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p29, t2_abab, optimize=True)
    del _p29
    pacc(sigma, ((-0.5, _t),))
    _p30 = einsum('adejk,kled->ajl', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ajl,bcil->abcij', _p30, t2_abab, optimize=True)
    del _p30
    pacc(sigma, ((-0.5, _t),))
    return sigma


def eaeom_ccsdt_sigma33_abbbb(r3_aaaaa, r3_aabab, r3_abbbb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,nv,no,no))
    _t = einsum('abcij,->abcij', r3_abbbb, I['m135'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abcik,jk->abcij', r3_abbbb, I['m136'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dbcij,ad->abcij', r3_abbbb, I['m137'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('adcij,bd->abcij', r3_abbbb, I['m138'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('adbij,cd->abcij', r3_abbbb, I['m139'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abckl,ijkl->abcij', r3_abbbb, I['m140'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('dbcik,adjk->abcij', r3_abbbb, I['m141'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dacki,bdjk->abcij', r3_aabab, I['m142'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('adcik,bdjk->abcij', r3_abbbb, I['m143'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('dabki,cdjk->abcij', r3_aabab, I['m144'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('adbik,cdjk->abcij', r3_abbbb, I['m145'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('decij,deab->abcij', r3_abbbb, g_abab[v, v, v, v], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _t = einsum('adeij,bced->abcij', r3_abbbb, g_bbbb[v, v, v, v], optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('abckl,ijkl->abcij', r3_abbbb, I['m146'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p0 = einsum('decij,akde->acijk', r3_abbbb, g_abab[v, o, v, v], optimize=True)
    _t = einsum('acijk,bk->abcij', _p0, I['m147'], optimize=True)
    del _p0
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p1 = einsum('decij,kbde->bcijk', r3_abbbb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p1, I['m148'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    _p2 = einsum('adeij,kbed->abijk', r3_abbbb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('abijk,ck->abcij', _p2, t1_bb, optimize=True)
    del _p2
    pacc(sigma, ((-0.5, _t),))
    _p3 = einsum('debij,kcde->bcijk', r3_abbbb, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bcijk,ak->abcij', _p3, I['m149'], optimize=True)
    del _p3
    pacc(sigma, ((1, _t),))
    _p4 = einsum('adeij,kced->acijk', r3_abbbb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('acijk,bk->abcij', _p4, t1_bb, optimize=True)
    del _p4
    pacc(sigma, ((0.5, _t),))
    _p5 = einsum('dackl,klde->ace', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ace,beij->abcij', _p5, I['m150'], optimize=True)
    del _p5
    pacc(sigma, ((1, _t),))
    _p6 = einsum('adckl,kled->ace', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ace,ebij->abcij', _p6, t2_bbbb, optimize=True)
    del _p6
    pacc(sigma, ((-0.5, _t),))
    _p7 = einsum('dabkl,klde->abe', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('abe,ceij->abcij', _p7, I['m151'], optimize=True)
    del _p7
    pacc(sigma, ((1, _t),))
    _p8 = einsum('adbkl,kled->abe', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('abe,ecij->abcij', _p8, t2_bbbb, optimize=True)
    del _p8
    pacc(sigma, ((0.5, _t),))
    _p9 = einsum('decij,klde->cijkl', r3_abbbb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cijkl,abkl->abcij', _p9, I['m152'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p16 = einsum('cijkl,ak->acijl', _p9, t1_aa, optimize=True)
    del _p9
    _t = einsum('acijl,bl->abcij', _p16, I['m153'], optimize=True)
    del _p16
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1, 3, 4)),))
    _p10 = einsum('decki,klde->cil', r3_aabab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('cil,ablj->abcij', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)), (0.5, _t.transpose(0, 2, 1, 3, 4)), (-0.5, _t.transpose(0, 2, 1, 4, 3)),))
    _p11 = einsum('decik,lkde->cil', r3_abbbb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('cil,abjl->abcij', _p11, I['m154'], optimize=True)
    del _p11
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(0, 2, 1, 3, 4)), (1, _t.transpose(0, 2, 1, 4, 3)),))
    _p12 = einsum('adeij,kled->aijkl', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('aijkl,bckl->abcij', _p12, t2_bbbb, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _p17 = einsum('aijkl,bl->abijk', _p12, t1_bb, optimize=True)
    del _p12
    _t = einsum('abijk,ck->abcij', _p17, t1_bb, optimize=True)
    del _p17
    pacc(sigma, ((0.5, _t),))
    _p13 = einsum('daeki,klde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p13, t2_bbbb, optimize=True)
    del _p13
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p14 = einsum('adeki,klde->ail', r3_aabab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p14, t2_bbbb, optimize=True)
    del _p14
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p15 = einsum('adeik,kled->ail', r3_abbbb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ail,bcjl->abcij', _p15, t2_bbbb, optimize=True)
    del _p15
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma

