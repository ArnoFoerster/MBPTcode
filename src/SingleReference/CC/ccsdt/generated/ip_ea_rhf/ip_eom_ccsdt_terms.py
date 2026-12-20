# GENERATED CODE -- do not edit by hand.
# Closed-shell IP-EOM-CCSDT sigma vector on the spin-blocked 1h + 2h1p + 3h2p manifold, right eigenvectors of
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
        I['h0'] = einsum('ijak,al->ijkl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h1'] = einsum('iabc,bj->iacj', g_aaaa[o, v, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h2'] = einsum('ijab,aj->ib', g_aaaa[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h3'] = einsum('ijab,bj->ia', g_abab[o, o, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1), (3, 2)}:
        I['h4'] = einsum('ijab,ak->ijbk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1), (3, 2)}:
        I['h5'] = einsum('ijab,ak->ijbk', g_abab[o, o, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h6'] = einsum('ijab,abkl->ijkl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
    if blocks & {(3, 1)}:
        I['h7'] = einsum('ijab,ackj->ibck', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
    if blocks & {(3, 1)}:
        I['h8'] = einsum('ijab,cbkj->iack', g_abab[o, o, v, v], t2_abab, optimize=True)
    if blocks & {(3, 1)}:
        I['h9'] = einsum('ijab,bckj->iack', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
    if blocks & {(3, 1)}:
        I['h10'] = einsum('ijab,ak,bl->ijkl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h11'] = einsum('ijak,al->ijkl', g_abab[o, o, v, o], t1_aa, optimize=True)
    if blocks & {(3, 1)}:
        I['h12'] = einsum('ijka,al->ijkl', g_abab[o, o, o, v], t1_bb, optimize=True)
    if blocks & {(3, 1)}:
        I['h13'] = einsum('iabc,cj->iabj', g_abab[o, v, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1)}:
        I['h14'] = einsum('iabc,bj->iacj', g_abab[o, v, v, v], t1_aa, optimize=True)
    if blocks & {(3, 1), (3, 2)}:
        I['h15'] = einsum('ijab,bk->ijak', g_abab[o, o, v, v], t1_bb, optimize=True)
    if blocks & {(3, 1)}:
        I['h16'] = einsum('ijab,abkl->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
    if blocks & {(3, 1)}:
        I['h17'] = einsum('ijab,ackj->ibck', g_abab[o, o, v, v], t2_abab, optimize=True)
    if blocks & {(3, 1)}:
        I['h18'] = einsum('ijab,bcjk->iack', g_aaaa[o, o, v, v], t2_abab, optimize=True)
    if blocks & {(3, 1)}:
        I['h19'] = einsum('ijab,bckj->iack', g_abab[o, o, v, v], t2_bbbb, optimize=True)
    if blocks & {(3, 1)}:
        I['h20'] = einsum('ijab,ak,bl->ijkl', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
    if blocks & {(3, 1)}:
        I['h21'] = einsum('ijab,acjk->ibck', g_aaaa[o, o, v, v], t2_abab, optimize=True)
    if blocks & {(3, 2)}:
        I['h22'] = einsum('ijab,ak->ijbk', g_bbbb[o, o, v, v], t1_bb, optimize=True)
    if (1, 1) in blocks:
        _m = 1 * einsum('jj->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('jj->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('ja,aj->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('ja,aj->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkjk->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('jkjk->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('jkab,abjk->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('jkab,ak,bj->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('jkab,aj,bk->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('jkab,bk,aj->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('jkab,ak,bj->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m0'] = _m
        del _m
    if (1, 1) in blocks:
        _m = -1 * einsum('ji->ij', f_aa[o, o], optimize=True)
        _m += -1 * einsum('ja,ai->ij', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkai,ak->ij', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('jkia,ak->ij', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('jkab,abik->ij', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('jkab,abik->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('jkab,abik->ij', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('jkab,ak,bi->ij', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('jkab,bk,ai->ij', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m1'] = _m
        del _m
    if (1, 2) in blocks:
        _m = 1 * einsum('ja->aj', f_aa[o, v], optimize=True)
        _m += -1 * einsum('jkba,bk->aj', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('jkab,bk->aj', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m2'] = _m
        del _m
    if (1, 2) in blocks:
        _m = 1 * einsum('ja->aj', f_bb[o, v], optimize=True)
        _m += 1 * einsum('kjba,bk->aj', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('jkba,bk->aj', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m3'] = _m
        del _m
    if (1, 2) in blocks:
        _m = 0.5 * einsum('jkai->aijk', g_aaaa[o, o, v, o], optimize=True)
        _m += -0.5 * einsum('jkba,bi->aijk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m4'] = _m
        del _m
    if (1, 2) in blocks:
        _m = -0.5 * einsum('jkia->aijk', g_abab[o, o, o, v], optimize=True)
        _m += -0.5 * einsum('jkia->aijk', g_abab[o, o, o, v], optimize=True)
        _m += -0.5 * einsum('jkba,bi->aijk', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('jkba,bi->aijk', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m5'] = _m
        del _m
    if (1, 3) in blocks:
        _m = 0.25 * einsum('jkab->abjk', g_abab[o, o, v, v], optimize=True)
        _m += 0.25 * einsum('jkab->abjk', g_abab[o, o, v, v], optimize=True)
        _m += 0.25 * einsum('jkab->abjk', g_abab[o, o, v, v], optimize=True)
        _m += 0.25 * einsum('jkab->abjk', g_abab[o, o, v, v], optimize=True)
        I['m6'] = _m
        del _m
    if (2, 1) in blocks:
        _m = 1 * einsum('aj->aj', f_aa[v, o], optimize=True)
        _m += -1 * einsum('kj,ak->aj', f_aa[o, o], t1_aa, optimize=True)
        _m += 1 * einsum('ab,bj->aj', f_aa[v, v], t1_aa, optimize=True)
        _m += -1 * einsum('kb,bajk->aj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('kb,abjk->aj', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kb,ak,bj->aj', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('kabj,bk->aj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('akjb,bk->aj', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbj,bakl->aj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('kljb,abkl->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kljb,abkl->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kabc,bcjk->aj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('akbc,bcjk->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('akbc,bcjk->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bcajkl->aj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.25 * einsum('klbc,bacjkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klbc,bacjkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klbc,abcjkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('klbc,abcjkl->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klbc,acbjkl->aj', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('klbc,cajk,bl->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,bajk,cl->aj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('klbc,acjl,bk->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,acjk,bl->aj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klbc,cakl,bj->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('klbc,ackl,bj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('klbc,ackl,bj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('klbc,al,bcjk->aj', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klbc,ak,bcjl->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,ak,bcjl->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('klbj,ak,bl->aj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('kljb,ak,bl->aj', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kabc,bk,cj->aj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('akbc,ck,bj->aj', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,ak,bl,cj->aj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,ak,cl,bj->aj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m7'] = _m
        del _m
    if (2, 1) in blocks:
        _m = -1 * einsum('kb,baij->aijk', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('kaij->aijk', g_aaaa[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,al->aijk', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += -0.5 * einsum('kabc,bcij->aijk', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('klbc,bcaijl->aijk', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('klbc,bacijl->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klbc,abcijl->aijk', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('klbc,caij,bl->aijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,baij,cl->aijk', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klbc,al,bcij->aijk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('kabc,bj,ci->aijk', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,al,bj,ci->aijk', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m8'] = _m
        del _m
    if (2, 1) in blocks:
        _m = -1 * einsum('kabj,bi->aijk', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('klbj,bail->aijk', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('kljb,abil->aijk', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('klbc,cail,bj->aijk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,acil,bj->aijk', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klbj,al,bi->aijk', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        I['m9'] = _m
        del _m
    if (2, 1) in blocks:
        _m = 1 * einsum('aj->aj', f_bb[v, o], optimize=True)
        _m += -1 * einsum('kj,ak->aj', f_bb[o, o], t1_bb, optimize=True)
        _m += 1 * einsum('ab,bj->aj', f_bb[v, v], t1_bb, optimize=True)
        _m += 1 * einsum('kb,bakj->aj', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kb,bajk->aj', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('kb,ak,bj->aj', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kabj,bk->aj', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('kabj,bk->aj', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbj,bakl->aj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbj,bakl->aj', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbj,bakl->aj', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('kabc,bckj->aj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('kabc,bckj->aj', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kabc,bcjk->aj', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.25 * einsum('klbc,bcalkj->aj', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('klbc,bcakjl->aj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klbc,bcaklj->aj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('klbc,bcakjl->aj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klbc,bcaklj->aj', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('klbc,bcajkl->aj', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('klbc,cakj,bl->aj', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,bakj,cl->aj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klbc,cajl,bk->aj', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,cajk,bl->aj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,bakl,cj->aj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,bakl,cj->aj', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('klbc,cakl,bj->aj', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,al,bckj->aj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,al,bckj->aj', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klbc,al,bcjk->aj', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('klbj,al,bk->aj', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klbj,ak,bl->aj', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('kabc,bk,cj->aj', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('kabc,bk,cj->aj', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('klbc,al,bk,cj->aj', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klbc,ak,bl,cj->aj', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m10'] = _m
        del _m
    if (2, 1) in blocks:
        _m = -1 * einsum('kb,baij->aijk', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('kaij->aijk', g_abab[o, v, o, o], optimize=True)
        _m += 1 * einsum('klij,al->aijk', g_abab[o, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('kabj,bi->aijk', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kaib,bj->aijk', g_abab[o, v, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('klbj,bail->aijk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('klbi,balj->aijk', g_aaaa[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('klib,bajl->aijk', g_abab[o, o, o, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('kabc,bcij->aijk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('kabc,bcij->aijk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,bcailj->aijk', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('klbc,bcaijl->aijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('klbc,bcaijl->aijk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('klbc,caij,bl->aijk', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,baij,cl->aijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('klbc,bail,cj->aijk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('klbc,calj,bi->aijk', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,cajl,bi->aijk', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klbc,al,bcij->aijk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('klbc,al,bcij->aijk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('klbj,al,bi->aijk', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klib,al,bj->aijk', g_abab[o, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('kabc,cj,bi->aijk', g_abab[o, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klbc,al,cj,bi->aijk', g_abab[o, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        I['m11'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('kk->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('kk->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('kb,bk->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kb,bk->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klkl->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klbc,bl,ck->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klbc,bk,cl->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klbc,cl,bk->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klbc,bl,ck->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m12'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('kj->jk', f_aa[o, o], optimize=True)
        _m += -1 * einsum('kb,bj->jk', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('klbj,bl->jk', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kljb,bl->jk', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,bcjl->jk', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klbc,bcjl->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,bcjl->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klbc,bl,cj->jk', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,cl,bj->jk', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m13'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('ab->ab', f_aa[v, v], optimize=True)
        _m += -1 * einsum('kb,ak->ab', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kacb,ck->ab', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('akbc,ck->ab', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klcb,cakl->ab', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klbc,ackl->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,ackl->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klcb,ak,cl->ab', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,ak,cl->ab', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m14'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.5 * einsum('klij->ijkl', g_aaaa[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klbc,bcij->ijkl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klbc,bj,ci->ijkl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m15'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('kabj->abjk', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('klbj,al->abjk', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('kacb,cj->abjk', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('klcb,cajl->abjk', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('klbc,acjl->abjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klcb,al,cj->abjk', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m16'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('akjb->abjk', g_abab[v, o, o, v], optimize=True)
        _m += -1 * einsum('lkjb,al->abjk', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += 1 * einsum('akcb,cj->abjk', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lkcb,cajl->abjk', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('klcb,acjl->abjk', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lkcb,al,cj->abjk', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m17'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.5 * einsum('klbj,bi->ijkl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        I['m18'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        _m += -0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        I['m19'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('kk->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('kk->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('kb,bk->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('kb,bk->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klkl->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('klkl->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bckl->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('klbc,bl,ck->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('klbc,bk,cl->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('klbc,cl,bk->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('klbc,bl,ck->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m20'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('kj->jk', f_bb[o, o], optimize=True)
        _m += -1 * einsum('kb,bj->jk', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lkbj,bl->jk', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('klbj,bl->jk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('lkbc,bclj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lkbc,bclj->jk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,bcjl->jk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lkbc,bl,cj->jk', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('klbc,bl,cj->jk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m21'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('ki->ik', f_aa[o, o], optimize=True)
        _m += -1 * einsum('kb,bi->ik', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('klbi,bl->ik', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('klib,bl->ik', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,bcil->ik', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('klbc,bcil->ik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klbc,bcil->ik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klbc,bl,ci->ik', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('klbc,cl,bi->ik', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m22'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('ab->ab', f_bb[v, v], optimize=True)
        _m += -1 * einsum('kb,ak->ab', f_bb[o, v], t1_bb, optimize=True)
        _m += 1 * einsum('kacb,ck->ab', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('kacb,ck->ab', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klcb,cakl->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klcb,cakl->ab', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('klcb,cakl->ab', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('klcb,al,ck->ab', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('klcb,ak,cl->ab', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m23'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 0.5 * einsum('klij->ijkl', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('klij->ijkl', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('klbj,bi->ijkl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('klbj,bi->ijkl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('klib,bj->ijkl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('klib,bj->ijkl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.25 * einsum('klbc,bcij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bcij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bcij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('klbc,bcij->ijkl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('klbc,cj,bi->ijkl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('klbc,cj,bi->ijkl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m24'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('kabj->abjk', g_abab[o, v, v, o], optimize=True)
        _m += -1 * einsum('klbj,al->abjk', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('kabc,cj->abjk', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += -1 * einsum('klcb,calj->abjk', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('klbc,cajl->abjk', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('klbc,al,cj->abjk', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m25'] = _m
        del _m
    if (2, 2) in blocks:
        _m = 1 * einsum('kabj->abjk', g_bbbb[o, v, v, o], optimize=True)
        _m += -1 * einsum('klbj,al->abjk', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('kacb,cj->abjk', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lkcb,calj->abjk', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klcb,cajl->abjk', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('klcb,al,cj->abjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m26'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -1 * einsum('kaib->abik', g_abab[o, v, o, v], optimize=True)
        _m += 1 * einsum('klib,al->abik', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('kacb,ci->abik', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('klcb,cail->abik', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('klcb,al,ci->abik', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m27'] = _m
        del _m
    if (2, 2) in blocks:
        _m = -0.5 * einsum('caij->acij', t2_abab, optimize=True)
        _m += -0.5 * einsum('caij->acij', t2_abab, optimize=True)
        I['m28'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -1 * einsum('kb->bk', f_aa[o, v], optimize=True)
        _m += 1 * einsum('klcb,cl->bk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('klbc,cl->bk', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m29'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 1 * einsum('kb->bk', f_bb[o, v], optimize=True)
        _m += 1 * einsum('lkcb,cl->bk', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('klcb,cl->bk', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m30'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('klbj->bjkl', g_aaaa[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('klcb,cj->bjkl', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m31'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('kljb->bjkl', g_abab[o, o, o, v], optimize=True)
        _m += -0.5 * einsum('kljb->bjkl', g_abab[o, o, o, v], optimize=True)
        _m += -0.5 * einsum('klcb,cj->bjkl', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('klcb,cj->bjkl', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m32'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('kabc->abck', g_aaaa[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('klbc,al->abck', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m33'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('akbc->abck', g_abab[v, o, v, v], optimize=True)
        _m += 0.5 * einsum('akbc->abck', g_abab[v, o, v, v], optimize=True)
        _m += -0.5 * einsum('lkbc,al->abck', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('lkbc,al->abck', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m34'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 1 * einsum('kb->bk', f_aa[o, v], optimize=True)
        _m += -1 * einsum('klcb,cl->bk', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('klbc,cl->bk', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m35'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -1 * einsum('kb->bk', f_bb[o, v], optimize=True)
        _m += -1 * einsum('lkcb,cl->bk', g_abab[o, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('klcb,cl->bk', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m36'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('klbj->bjkl', g_abab[o, o, v, o], optimize=True)
        _m += -0.5 * einsum('klbj->bjkl', g_abab[o, o, v, o], optimize=True)
        _m += -0.5 * einsum('klbc,cj->bjkl', g_abab[o, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,cj->bjkl', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m37'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('klbj->bjkl', g_bbbb[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('klcb,cj->bjkl', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m38'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('lkbi->bikl', g_aaaa[o, o, v, o], optimize=True)
        _m += 0.5 * einsum('lkcb,ci->bikl', g_aaaa[o, o, v, v], t1_aa, optimize=True)
        I['m39'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('klib->bikl', g_abab[o, o, o, v], optimize=True)
        _m += 0.5 * einsum('klcb,ci->bikl', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m40'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('klib->bikl', g_abab[o, o, o, v], optimize=True)
        _m += -0.5 * einsum('klcb,ci->bikl', g_abab[o, o, v, v], t1_aa, optimize=True)
        I['m41'] = _m
        del _m
    if (2, 3) in blocks:
        _m = 0.5 * einsum('kabc->abck', g_abab[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('kabc->abck', g_abab[o, v, v, v], optimize=True)
        _m += -0.5 * einsum('klbc,al->abck', g_abab[o, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('klbc,al->abck', g_abab[o, o, v, v], t1_bb, optimize=True)
        I['m42'] = _m
        del _m
    if (2, 3) in blocks:
        _m = -0.5 * einsum('kabc->abck', g_bbbb[o, v, v, v], optimize=True)
        _m += 0.5 * einsum('klbc,al->abck', g_bbbb[o, o, v, v], t1_bb, optimize=True)
        I['m43'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('lk,abjl->abjk', f_aa[o, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lc,cabjkl->abjk', f_aa[o, v], t3_aaaaaa, optimize=True)
        _m += -1 * einsum('lc,bacjkl->abjk', f_bb[o, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lc,abjl,ck->abjk', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('abjk->abjk', g_aaaa[v, v, o, o], optimize=True)
        _m += 1 * einsum('abck,cj->abjk', g_aaaa[v, v, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmjk,ablm->abjk', g_aaaa[o, o, o, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abcd,cdjk->abjk', g_aaaa[v, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmck,cabjlm->abjk', g_aaaa[o, o, v, o], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('lmkc,bacjlm->abjk', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmkc,bacjlm->abjk', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('lmck,abjl,cm->abjk', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmkc,abjl,cm->abjk', g_abab[o, o, o, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,ablm,cj->abjk', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dabjkl,cm->abjk', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cabjkl,dm->abjk', g_abab[o, o, v, v], t3_aaaaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,badjkm,cl->abjk', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,badjkl,cm->abjk', g_bbbb[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dabjlm,ck->abjk', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,badjlm,ck->abjk', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,badjlm,ck->abjk', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -1 * einsum('lmjk,am,bl->abjk', g_aaaa[o, o, o, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('abcd,ck,dj->abjk', g_aaaa[v, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,abjl,cdkm->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,abjl,cdkm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abjl,cdkm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbjk->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,cakm,dbjl->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,cakl,bdjm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,adkm,cbjl->abjk', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,ackm,bdjl->abjk', g_bbbb[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cajk,dblm->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cajk,bdlm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,cajk,bdlm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,abjl,cm,dk->abjk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,abjl,dm,ck->abjk', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,ablm,ck,dj->abjk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,bl,cdjk->abjk', g_aaaa[o, o, v, v], t1_aa, t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmck,am,bl,cj->abjk', g_aaaa[o, o, v, o], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,bl,ck,dj->abjk', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, t1_aa, optimize=True)
        I['m44'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('lj,abkl->abjk', f_aa[o, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lc,abkl,cj->abjk', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('abcj,ck->abjk', g_aaaa[v, v, v, o], t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcj,cabklm->abjk', g_aaaa[o, o, v, o], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmjc,backlm->abjk', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmjc,backlm->abjk', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmcj,abkl,cm->abjk', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmjc,abkl,cm->abjk', g_abab[o, o, o, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcj,ablm,ck->abjk', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,dabklm,cj->abjk', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,badklm,cj->abjk', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,badklm,cj->abjk', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,abkl,cdjm->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,abkl,cdjm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,abkl,cdjm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,cajm,dbkl->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,cajl,bdkm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,adjm,cbkl->abjk', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,acjm,bdkl->abjk', g_bbbb[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,abkl,cm,dj->abjk', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,abkl,dm,cj->abjk', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,am,bl,ck->abjk', g_aaaa[o, o, v, o], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m45'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('li,abkl->abik', f_aa[o, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,abkl,ci->abik', f_aa[o, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('abci,ck->abik', g_aaaa[v, v, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmci,cabklm->abik', g_aaaa[o, o, v, o], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('lmic,backlm->abik', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmic,backlm->abik', g_abab[o, o, o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('lmci,abkl,cm->abik', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmic,abkl,cm->abik', g_abab[o, o, o, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmci,ablm,ck->abik', g_aaaa[o, o, v, o], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,dabklm,ci->abik', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,badklm,ci->abik', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,badklm,ci->abik', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,abkl,cdim->abik', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,abkl,cdim->abik', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abkl,cdim->abik', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,caim,dbkl->abik', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,cail,bdkm->abik', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,adim,cbkl->abik', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,acim,bdkl->abik', g_bbbb[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,abkl,cm,di->abik', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,abkl,dm,ci->abik', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmci,am,bl,ck->abik', g_aaaa[o, o, v, o], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m46'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('ac,cbjk->abjk', f_aa[v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,al,cbjk->abjk', f_aa[o, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lajk,bl->abjk', g_aaaa[o, v, o, o], t1_aa, optimize=True)
        _m += 1 * einsum('lack,cbjl->abjk', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('alkc,bcjl->abjk', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdbjkl->abjk', g_aaaa[o, v, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('alcd,cbdjkl->abjk', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('alcd,bcdjkl->abjk', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmck,am,cbjl->abjk', g_aaaa[o, o, v, o], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmkc,al,bcjm->abjk', g_abab[o, o, o, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lacd,dbjk,cl->abjk', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,cbjk,dl->abjk', g_abab[v, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,dbjl,ck->abjk', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,bdjl,ck->abjk', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lacd,bl,cdjk->abjk', g_aaaa[o, v, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdbjkl->abjk', g_aaaa[o, o, v, v], t1_aa, t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,al,cbdjkm->abjk', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,bcdjkm->abjk', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 1 * einsum('lack,bl,cj->abjk', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dbjk,cm->abjk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cbjk,dm->abjk', g_abab[o, o, v, v], t1_aa, t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,dbjl,ck->abjk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,bdjm,ck->abjk', g_abab[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lacd,bl,ck,dj->abjk', g_aaaa[o, v, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m47'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('ac,cbij->abij', f_aa[v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,al,cbij->abij', f_aa[o, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('laij,bl->abij', g_aaaa[o, v, o, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lacd,cdbijl->abij', g_aaaa[o, v, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('alcd,cbdijl->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('alcd,bcdijl->abij', g_abab[v, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('lacd,dbij,cl->abij', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,cbij,dl->abij', g_abab[v, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lacd,bl,cdij->abij', g_aaaa[o, v, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdbijl->abij', g_aaaa[o, o, v, v], t1_aa, t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,al,cbdijm->abij', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,bcdijm->abij', g_abab[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 1 * einsum('lmcd,al,dbij,cm->abij', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cbij,dm->abij', g_abab[o, o, v, v], t1_aa, t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,bl,cj,di->abij', g_aaaa[o, v, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m48'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('lc,cabijl->abij', f_aa[o, v], t3_aaaaaa, optimize=True)
        _m += -1 * einsum('lc,bacijl->abij', f_bb[o, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('abij->abij', g_aaaa[v, v, o, o], optimize=True)
        _m += 0.5 * einsum('lmij,ablm->abij', g_aaaa[o, o, o, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abcd,cdij->abij', g_aaaa[v, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,dabijl,cm->abij', g_aaaa[o, o, v, v], t3_aaaaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cabijl,dm->abij', g_abab[o, o, v, v], t3_aaaaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,badijm,cl->abij', g_abab[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,badijl,cm->abij', g_bbbb[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -1 * einsum('lmij,am,bl->abij', g_aaaa[o, o, o, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('abcd,cj,di->abij', g_aaaa[v, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdij->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbij->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbij->abij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbij->abij', g_abab[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,caij,dblm->abij', g_aaaa[o, o, v, v], t2_aaaa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,caij,bdlm->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,caij,bdlm->abij', g_abab[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,ablm,cj,di->abij', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,bl,cdij->abij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,am,bl,cj,di->abij', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, t1_aa, optimize=True)
        I['m49'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('lacj,cbkl->abjk', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('aljc,bckl->abjk', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcj,am,cbkl->abjk', g_aaaa[o, o, v, o], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmjc,al,bckm->abjk', g_abab[o, o, o, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lacd,dbkl,cj->abjk', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,bdkl,cj->abjk', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lacj,bl,ck->abjk', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,am,dbkl,cj->abjk', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,bdkm,cj->abjk', g_abab[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        I['m50'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('laci,cbkl->abik', g_aaaa[o, v, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('alic,bckl->abik', g_abab[v, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmci,am,cbkl->abik', g_aaaa[o, o, v, o], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmic,al,bckm->abik', g_abab[o, o, o, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lacd,dbkl,ci->abik', g_aaaa[o, v, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,bdkl,ci->abik', g_abab[v, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('laci,bl,ck->abik', g_aaaa[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,dbkl,ci->abik', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,bdkm,ci->abik', g_abab[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        I['m51'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('lk,abjl->abjk', f_bb[o, o], t2_abab, optimize=True)
        _m += 1 * einsum('ac,cbjk->abjk', f_aa[v, v], t2_abab, optimize=True)
        _m += 1 * einsum('bc,acjk->abjk', f_bb[v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lc,cabjlk->abjk', f_aa[o, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lc,acbjkl->abjk', f_bb[o, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lc,abjl,ck->abjk', f_bb[o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lc,al,cbjk->abjk', f_aa[o, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lc,acjk,bl->abjk', f_bb[o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('abjk->abjk', g_abab[v, v, o, o], optimize=True)
        _m += -1 * einsum('aljk,bl->abjk', g_abab[v, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('lbjk,al->abjk', g_abab[o, v, o, o], t1_aa, optimize=True)
        _m += 1 * einsum('abck,cj->abjk', g_abab[v, v, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmjk,ablm->abjk', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmjk,ablm->abjk', g_abab[o, o, o, o], t2_abab, optimize=True)
        _m += -1 * einsum('alck,cbjl->abjk', g_abab[v, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lbck,cajl->abjk', g_abab[o, v, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lbck,acjl->abjk', g_bbbb[o, v, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('abcd,cdjk->abjk', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('abcd,cdjk->abjk', g_abab[v, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmck,cabjlm->abjk', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmck,cabjlm->abjk', g_abab[o, o, v, o], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmck,acbjlm->abjk', g_bbbb[o, o, v, o], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lacd,cdbjlk->abjk', g_aaaa[o, v, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('alcd,cdbjkl->abjk', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('alcd,cdbjkl->abjk', g_abab[v, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lbcd,cadjlk->abjk', g_abab[o, v, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lbcd,acdjlk->abjk', g_abab[o, v, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lbcd,adcjkl->abjk', g_bbbb[o, v, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmck,abjm,cl->abjk', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmck,abjl,cm->abjk', g_bbbb[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,ablm,cj->abjk', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmck,ablm,cj->abjk', g_abab[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmck,al,cbjm->abjk', g_abab[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmck,cajl,bm->abjk', g_abab[o, o, v, o], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmck,acjl,bm->abjk', g_bbbb[o, o, v, o], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lacd,dbjk,cl->abjk', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,cbjk,dl->abjk', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lbcd,adjk,cl->abjk', g_abab[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lbcd,adjk,cl->abjk', g_bbbb[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('alcd,cbjl,dk->abjk', g_abab[v, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lbcd,cajl,dk->abjk', g_abab[o, v, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lbcd,adjl,ck->abjk', g_bbbb[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('alcd,bl,cdjk->abjk', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,bl,cdjk->abjk', g_abab[v, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lbcd,al,cdjk->abjk', g_abab[o, v, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lbcd,al,cdjk->abjk', g_abab[o, v, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,dabjlk,cm->abjk', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,cabjlk,dm->abjk', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adbjkm,cl->abjk', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adbjkl,cm->abjk', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cabjlm,dk->abjk', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cabjlm,dk->abjk', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,adbjlm,ck->abjk', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdbjlk->abjk', g_aaaa[o, o, v, v], t1_aa, t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdbjkm->abjk', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdbjkm->abjk', g_abab[o, o, v, v], t1_aa, t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmcd,cadjlk,bm->abjk', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,acdjlk,bm->abjk', g_abab[o, o, v, v], t3_aabaab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,adcjkl,bm->abjk', g_bbbb[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 1 * einsum('lmjk,al,bm->abjk', g_abab[o, o, o, o], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('alck,bl,cj->abjk', g_abab[v, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lbck,al,cj->abjk', g_abab[o, v, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('abcd,dk,cj->abjk', g_abab[v, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,abjm,cdlk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abjm,cdlk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abjl,cdkm->abjk', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbjk->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,adlk,cbjm->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adjk,cblm->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adjk,cblm->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,acjk,dblm->abjk', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,abjm,cl,dk->abjk', g_abab[o, o, v, v], t2_abab, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,abjl,cm,dk->abjk', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,al,dbjk,cm->abjk', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cbjk,dm->abjk', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adjk,bm,cl->abjk', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adjk,bl,cm->abjk', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,ablm,dk,cj->abjk', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,ablm,dk,cj->abjk', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,cbjm,dk->abjk', g_abab[o, o, v, v], t1_aa, t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,cajl,bm,dk->abjk', g_abab[o, o, v, v], t2_aaaa, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,adjl,bm,ck->abjk', g_bbbb[o, o, v, v], t2_abab, t1_bb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,al,bm,cdjk->abjk', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,bm,cdjk->abjk', g_abab[o, o, v, v], t1_aa, t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('lmck,al,bm,cj->abjk', g_abab[o, o, v, o], t1_aa, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,bl,dk,cj->abjk', g_abab[v, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lbcd,al,dk,cj->abjk', g_abab[o, v, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,bm,dk,cj->abjk', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, t1_aa, optimize=True)
        I['m52'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('lj,ablk->abjk', f_aa[o, o], t2_abab, optimize=True)
        _m += -1 * einsum('lc,ablk,cj->abjk', f_aa[o, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('abjc,ck->abjk', g_abab[v, v, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('lacj,cblk->abjk', g_aaaa[o, v, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('aljc,cbkl->abjk', g_abab[v, o, o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lbjc,aclk->abjk', g_abab[o, v, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcj,cabmlk->abjk', g_aaaa[o, o, v, o], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmjc,acblkm->abjk', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmjc,acblmk->abjk', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmcj,ablk,cm->abjk', g_aaaa[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmjc,ablk,cm->abjk', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmjc,ablm,ck->abjk', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmjc,ablm,ck->abjk', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcj,am,cblk->abjk', g_aaaa[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmjc,al,cbkm->abjk', g_abab[o, o, o, v], t1_aa, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmjc,aclk,bm->abjk', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,dblk,cj->abjk', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dbkl,cj->abjk', g_abab[v, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lbcd,adlk,cj->abjk', g_abab[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,dabmlk,cj->abjk', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adblkm,cj->abjk', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,adblmk,cj->abjk', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -1 * einsum('aljc,bl,ck->abjk', g_abab[v, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lbjc,al,ck->abjk', g_abab[o, v, o, v], t1_aa, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,ablk,cdjm->abjk', g_aaaa[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,ablk,cdjm->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,ablk,cdjm->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cajm,dblk->abjk', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cajl,dbkm->abjk', g_abab[o, o, v, v], t2_aaaa, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,adjm,cblk->abjk', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,acjm,dbkl->abjk', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,ablk,cm,dj->abjk', g_aaaa[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,ablk,dm,cj->abjk', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,dblk,cj->abjk', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dbkm,cj->abjk', g_abab[o, o, v, v], t1_aa, t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adlk,bm,cj->abjk', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmjc,al,bm,ck->abjk', g_abab[o, o, o, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m53'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('li,ablk->abik', f_aa[o, o], t2_abab, optimize=True)
        _m += 1 * einsum('lc,ablk,ci->abik', f_aa[o, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('abic,ck->abik', g_abab[v, v, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('laci,cblk->abik', g_aaaa[o, v, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('alic,cbkl->abik', g_abab[v, o, o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lbic,aclk->abik', g_abab[o, v, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmci,cabmlk->abik', g_aaaa[o, o, v, o], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmic,acblkm->abik', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmic,acblmk->abik', g_abab[o, o, o, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmci,ablk,cm->abik', g_aaaa[o, o, v, o], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmic,ablk,cm->abik', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmic,ablm,ck->abik', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmic,ablm,ck->abik', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmci,am,cblk->abik', g_aaaa[o, o, v, o], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lmic,al,cbkm->abik', g_abab[o, o, o, v], t1_aa, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmic,aclk,bm->abik', g_abab[o, o, o, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lacd,dblk,ci->abik', g_aaaa[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,dbkl,ci->abik', g_abab[v, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lbcd,adlk,ci->abik', g_abab[o, v, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,dabmlk,ci->abik', g_aaaa[o, o, v, v], t3_aabaab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,adblkm,ci->abik', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adblmk,ci->abik', g_abab[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += 1 * einsum('alic,bl,ck->abik', g_abab[v, o, o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lbic,al,ck->abik', g_abab[o, v, o, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,ablk,cdim->abik', g_aaaa[o, o, v, v], t2_abab, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,ablk,cdim->abik', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,ablk,cdim->abik', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,caim,dblk->abik', g_aaaa[o, o, v, v], t2_aaaa, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,cail,dbkm->abik', g_abab[o, o, v, v], t2_aaaa, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,adim,cblk->abik', g_abab[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,acim,dbkl->abik', g_bbbb[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,ablk,cm,di->abik', g_aaaa[o, o, v, v], t2_abab, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,ablk,dm,ci->abik', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,am,dblk,ci->abik', g_aaaa[o, o, v, v], t1_aa, t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,dbkm,ci->abik', g_abab[o, o, v, v], t1_aa, t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,adlk,bm,ci->abik', g_abab[o, o, v, v], t2_abab, t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmic,al,bm,ck->abik', g_abab[o, o, o, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m54'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -0.5 * einsum('abim->abim', t2_abab, optimize=True)
        _m += -0.5 * einsum('abim->abim', t2_abab, optimize=True)
        I['m55'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -1 * einsum('lk,abjl->abjk', f_bb[o, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('lj,abkl->abjk', f_bb[o, o], t2_bbbb, optimize=True)
        _m += -1 * einsum('lc,cablkj->abjk', f_aa[o, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lc,cabjkl->abjk', f_bb[o, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('lc,abjl,ck->abjk', f_bb[o, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('lc,abkl,cj->abjk', f_bb[o, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('abjk->abjk', g_bbbb[v, v, o, o], optimize=True)
        _m += 1 * einsum('abck,cj->abjk', g_bbbb[v, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('abcj,ck->abjk', g_bbbb[v, v, v, o], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmjk,ablm->abjk', g_bbbb[o, o, o, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('abcd,cdjk->abjk', g_bbbb[v, v, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmck,cabljm->abjk', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmck,cablmj->abjk', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmck,cabjlm->abjk', g_bbbb[o, o, v, o], t3_bbbbbb, optimize=True)
        _m += 0.5 * einsum('lmcj,cablkm->abjk', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcj,cablmk->abjk', g_abab[o, o, v, o], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcj,cabklm->abjk', g_bbbb[o, o, v, o], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('lmck,abjm,cl->abjk', g_abab[o, o, v, o], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lmck,abjl,cm->abjk', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,ablm,cj->abjk', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcj,abkm,cl->abjk', g_abab[o, o, v, o], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcj,abkl,cm->abjk', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcj,ablm,ck->abjk', g_bbbb[o, o, v, o], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,dablkj,cm->abjk', g_aaaa[o, o, v, v], t3_abbabb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,cablkj,dm->abjk', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,dabjkm,cl->abjk', g_abab[o, o, v, v], t3_bbbbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dabjkl,cm->abjk', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cabljm,dk->abjk', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cablmj,dk->abjk', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dabjlm,ck->abjk', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cablkm,dj->abjk', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cablmk,dj->abjk', g_abab[o, o, v, v], t3_abbabb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dabklm,cj->abjk', g_bbbb[o, o, v, v], t3_bbbbbb, t1_bb, optimize=True)
        _m += -1 * einsum('lmjk,am,bl->abjk', g_bbbb[o, o, o, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('abcd,ck,dj->abjk', g_bbbb[v, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,abjm,cdlk->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abjm,cdlk->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,abjl,cdkm->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lmcd,abkm,cdlj->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,abkm,cdlj->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,abkl,cdjm->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 0.25 * einsum('lmcd,ablm,cdjk->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbjk->abjk', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,calm,dbjk->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,camk,dblj->abjk', g_aaaa[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,calk,dbjm->abjk', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,dakm,cblj->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cakm,dbjl->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,camj,dblk->abjk', g_aaaa[o, o, v, v], t2_abab, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,calj,dbkm->abjk', g_abab[o, o, v, v], t2_abab, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,dajm,cblk->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,cajm,dbkl->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lmcd,dajk,cblm->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,dajk,cblm->abjk', g_abab[o, o, v, v], t2_bbbb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cajk,dblm->abjk', g_bbbb[o, o, v, v], t2_bbbb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,abjm,cl,dk->abjk', g_abab[o, o, v, v], t2_bbbb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,abjl,cm,dk->abjk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,abkm,cl,dj->abjk', g_abab[o, o, v, v], t2_bbbb, t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,abkl,cm,dj->abjk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,ablm,ck,dj->abjk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,am,bl,cdjk->abjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmck,am,bl,cj->abjk', g_bbbb[o, o, v, o], t1_bb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcj,am,bl,ck->abjk', g_bbbb[o, o, v, o], t1_bb, t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,bl,ck,dj->abjk', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, t1_bb, optimize=True)
        I['m56'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 1 * einsum('ac,cbjk->abjk', f_bb[v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lc,al,cbjk->abjk', f_bb[o, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('lajk,bl->abjk', g_bbbb[o, v, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('lack,cblj->abjk', g_abab[o, v, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('lack,cbjl->abjk', g_bbbb[o, v, v, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('lacj,cblk->abjk', g_abab[o, v, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lacj,cbkl->abjk', g_bbbb[o, v, v, o], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lacd,cdblkj->abjk', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lacd,cdblkj->abjk', g_abab[o, v, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lacd,cdbjkl->abjk', g_bbbb[o, v, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('lmck,am,cblj->abjk', g_abab[o, o, v, o], t1_bb, t2_abab, optimize=True)
        _m += -1 * einsum('lmck,am,cbjl->abjk', g_bbbb[o, o, v, o], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcj,am,cblk->abjk', g_abab[o, o, v, o], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('lmcj,am,cbkl->abjk', g_bbbb[o, o, v, o], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('lacd,dbjk,cl->abjk', g_abab[o, v, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lacd,dbjk,cl->abjk', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cblj,dk->abjk', g_abab[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,dbjl,ck->abjk', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('lacd,cblk,dj->abjk', g_abab[o, v, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lacd,dbkl,cj->abjk', g_bbbb[o, v, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lacd,bl,cdjk->abjk', g_bbbb[o, v, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdblkj->abjk', g_abab[o, o, v, v], t1_bb, t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdblkj->abjk', g_abab[o, o, v, v], t1_bb, t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdbjkl->abjk', g_bbbb[o, o, v, v], t1_bb, t3_bbbbbb, optimize=True)
        _m += 1 * einsum('lack,bl,cj->abjk', g_bbbb[o, v, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lacj,bl,ck->abjk', g_bbbb[o, v, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,am,dbjk,cl->abjk', g_abab[o, o, v, v], t1_bb, t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dbjk,cm->abjk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,cblj,dk->abjk', g_abab[o, o, v, v], t1_bb, t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,dbjl,ck->abjk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,am,cblk,dj->abjk', g_abab[o, o, v, v], t1_bb, t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,am,dbkl,cj->abjk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,bl,ck,dj->abjk', g_bbbb[o, v, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m57'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 0.5 * einsum('am->am', t1_bb, optimize=True)
        _m += 0.5 * einsum('am->am', t1_bb, optimize=True)
        I['m58'] = _m
        del _m
    if (3, 1) in blocks:
        _m = 0.5 * einsum('abjm->abjm', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('abjm->abjm', t2_bbbb, optimize=True)
        I['m59'] = _m
        del _m
    if (3, 1) in blocks:
        _m = -0.5 * einsum('abkm->abkm', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('abkm->abkm', t2_bbbb, optimize=True)
        I['m60'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('ak->ak', f_aa[v, o], optimize=True)
        _m += 1 * einsum('lk,al->ak', f_aa[o, o], t1_aa, optimize=True)
        _m += -1 * einsum('ac,ck->ak', f_aa[v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cakl->ak', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,ackl->ak', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lc,al,ck->ak', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lack,cl->ak', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('alkc,cl->ak', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,calm->ak', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmkc,aclm->ak', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmkc,aclm->ak', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdkl->ak', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('alcd,cdkl->ak', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,cdkl->ak', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdaklm->ak', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cadklm->ak', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,cadklm->ak', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdklm->ak', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdklm->ak', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,adcklm->ak', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmcd,dakl,cm->ak', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cakl,dm->ak', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adkm,cl->ak', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adkl,cm->ak', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dalm,ck->ak', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ck->ak', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ck->ak', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdkl->ak', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdkm->ak', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdkm->ak', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lmck,al,cm->ak', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmkc,al,cm->ak', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cl,dk->ak', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dl,ck->ak', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cm,dk->ak', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dm,ck->ak', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m61'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('ai->ai', f_aa[v, o], optimize=True)
        _m += 1 * einsum('li,al->ai', f_aa[o, o], t1_aa, optimize=True)
        _m += -1 * einsum('ac,ci->ai', f_aa[v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cail->ai', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,acil->ai', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lc,al,ci->ai', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('laci,cl->ai', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('alic,cl->ai', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmci,calm->ai', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmic,aclm->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmic,aclm->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdil->ai', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('alcd,cdil->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,cdil->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdailm->ai', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cadilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,cadilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,adcilm->ai', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmcd,dail,cm->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cail,dm->ai', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adim,cl->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adil,cm->ai', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dalm,ci->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdil->ai', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdim->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdim->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lmci,al,cm->ai', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmic,al,cm->ai', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cl,di->ai', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dl,ci->ai', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cm,di->ai', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dm,ci->ai', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m62'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,cajk->ajkl', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lajk->ajkl', g_aaaa[o, v, o, o], optimize=True)
        _m += -1 * einsum('lmjk,am->ajkl', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += 1 * einsum('lack,cj->ajkl', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmck,cajm->ajkl', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmkc,acjm->ajkl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdjk->ajkl', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cdajkm->ajkl', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cadjkm->ajkl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmcd,acdjkm->ajkl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmcd,dajk,cm->ajkl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cajk,dm->ajkl', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,dajm,ck->ajkl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,adjm,ck->ajkl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdjk->ajkl', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmck,am,cj->ajkl', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lacd,ck,dj->ajkl', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,ck,dj->ajkl', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m63'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,caij->aijl', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('laij->aijl', g_aaaa[o, v, o, o], optimize=True)
        _m += -1 * einsum('lmij,am->aijl', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lacd,cdij->aijl', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cdaijm->aijl', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cadijm->aijl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmcd,acdijm->aijl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmcd,daij,cm->aijl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,caij,dm->aijl', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdij->aijl', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lacd,cj,di->aijl', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,cj,di->aijl', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m64'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,abkl->abck', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('abck->abck', g_aaaa[v, v, v, o], optimize=True)
        _m += -1 * einsum('abdc,dk->abck', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmck,ablm->abck', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmdc,dabklm->abck', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,badklm->abck', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmcd,badklm->abck', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmdc,abkl,dm->abck', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,abkl,dm->abck', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,ablm,dk->abck', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmck,am,bl->abck', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,am,bl,dk->abck', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m65'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,abil->abci', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('abci->abci', g_aaaa[v, v, v, o], optimize=True)
        _m += -1 * einsum('abdc,di->abci', g_aaaa[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmci,ablm->abci', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmdc,dabilm->abci', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,badilm->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmcd,badilm->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -1 * einsum('lmdc,abil,dm->abci', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,abil,dm->abci', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,ablm,di->abci', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmci,am,bl->abci', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,am,bl,di->abci', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m66'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lack,bl->abck', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ladc,dbkl->abck', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('alcd,bdkl->abck', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,dbkl->abck', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,al,bdkm->abck', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('ladc,bl,dk->abck', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m67'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lacj,ck->ajkl', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,cakm->ajkl', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmjc,ackm->ajkl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,dakm,cj->ajkl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adkm,cj->ajkl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,am,ck->ajkl', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        I['m68'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('laci,ck->aikl', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmci,cakm->aikl', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmic,ackm->aikl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,dakm,ci->aikl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,adkm,ci->aikl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmci,am,ck->aikl', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        I['m69'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('laci,bl->abci', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ladc,dbil->abci', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('alcd,bdil->abci', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,dbil->abci', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,al,bdim->abci', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('ladc,bl,di->abci', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        I['m70'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('bk->bk', f_bb[v, o], optimize=True)
        _m += -1 * einsum('lk,bl->bk', f_bb[o, o], t1_bb, optimize=True)
        _m += 1 * einsum('bc,ck->bk', f_bb[v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lc,cblk->bk', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lc,cbkl->bk', f_bb[o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lc,bl,ck->bk', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lbck,cl->bk', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lbck,cl->bk', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmck,cblm->bk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmck,cblm->bk', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmck,cblm->bk', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lbcd,cdlk->bk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lbcd,cdlk->bk', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lbcd,cdkl->bk', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.25 * einsum('lmcd,cdbmlk->bk', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdblkm->bk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdblmk->bk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('lmcd,cdblkm->bk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdblmk->bk', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdbklm->bk', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += -1 * einsum('lmcd,dblk,cm->bk', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cblk,dm->bk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,dbkm,cl->bk', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,dbkl,cm->bk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cblm,dk->bk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cblm,dk->bk', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dblm,ck->bk', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,bm,cdlk->bk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,bm,cdlk->bk', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,bm,cdkl->bk', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmck,bm,cl->bk', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmck,bl,cm->bk', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lbcd,cl,dk->bk', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lbcd,cl,dk->bk', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,bm,cl,dk->bk', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,bl,cm,dk->bk', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m71'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('aj->aj', f_aa[v, o], optimize=True)
        _m += -1 * einsum('lj,al->aj', f_aa[o, o], t1_aa, optimize=True)
        _m += 1 * einsum('ac,cj->aj', f_aa[v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lc,cajl->aj', f_aa[o, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lc,acjl->aj', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lc,al,cj->aj', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lacj,cl->aj', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('aljc,cl->aj', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcj,calm->aj', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmjc,aclm->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmjc,aclm->aj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lacd,cdjl->aj', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('alcd,cdjl->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('alcd,cdjl->aj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdajlm->aj', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.25 * einsum('lmcd,cadjlm->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,cadjlm->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,acdjlm->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,acdjlm->aj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,adcjlm->aj', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmcd,dajl,cm->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,cajl,dm->aj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,adjm,cl->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,adjl,cm->aj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dalm,cj->aj', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm,cj->aj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdjl->aj', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,al,cdjm->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,al,cdjm->aj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcj,al,cm->aj', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmjc,al,cm->aj', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lacd,cl,dj->aj', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('alcd,dl,cj->aj', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,cm,dj->aj', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,dm,cj->aj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m72'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('ai->ai', f_aa[v, o], optimize=True)
        _m += 1 * einsum('li,al->ai', f_aa[o, o], t1_aa, optimize=True)
        _m += -1 * einsum('ac,ci->ai', f_aa[v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cail->ai', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lc,acil->ai', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lc,al,ci->ai', f_aa[o, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('laci,cl->ai', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('alic,cl->ai', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmci,calm->ai', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmic,aclm->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmic,aclm->ai', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdil->ai', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('alcd,cdil->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,cdil->ai', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdailm->ai', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cadilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,cadilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.25 * einsum('lmcd,acdilm->ai', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,adcilm->ai', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmcd,dail,cm->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,cail,dm->ai', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adim,cl->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adil,cm->ai', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dalm,ci->ai', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,adlm,ci->ai', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdil->ai', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdim->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,al,cdim->ai', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lmci,al,cm->ai', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmic,al,cm->ai', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cl,di->ai', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dl,ci->ai', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,cm,di->ai', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,al,dm,ci->ai', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m73'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,acjk->ajkl', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('aljk->ajkl', g_abab[v, o, o, o], optimize=True)
        _m += 1 * einsum('mljk,am->ajkl', g_abab[o, o, o, o], t1_aa, optimize=True)
        _m += -1 * einsum('alck,cj->ajkl', g_abab[v, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('mlck,cajm->ajkl', g_abab[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmck,acjm->ajkl', g_bbbb[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,cdjk->ajkl', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('alcd,cdjk->ajkl', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('mlcd,cadjmk->ajkl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('mlcd,acdjmk->ajkl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,adcjkm->ajkl', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('mlcd,adjk,cm->ajkl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adjk,cm->ajkl', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('mlcd,cajm,dk->ajkl', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,adjm,ck->ajkl', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('mlcd,am,cdjk->ajkl', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 0.5 * einsum('mlcd,am,cdjk->ajkl', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('mlck,am,cj->ajkl', g_abab[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dk,cj->ajkl', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('mlcd,am,dk,cj->ajkl', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m74'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,cbjk->bjkl', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lbjk->bjkl', g_abab[o, v, o, o], optimize=True)
        _m += 1 * einsum('lmjk,bm->bjkl', g_abab[o, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('lbck,cj->bjkl', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmck,cbjm->bjkl', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('lbcd,cdjk->bjkl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lbcd,cdjk->bjkl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdbjmk->bjkl', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,cdbjkm->bjkl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmcd,cdbjkm->bjkl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmcd,dbjk,cm->bjkl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,cbjk,dm->bjkl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,cbjm,dk->bjkl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,bm,cdjk->bjkl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,bm,cdjk->bjkl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('lmck,bm,cj->bjkl', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lbcd,dk,cj->bjkl', g_abab[o, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,bm,dk,cj->bjkl', g_abab[o, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        I['m75'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,caij->aijl', f_aa[o, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('laij->aijl', g_aaaa[o, v, o, o], optimize=True)
        _m += 1 * einsum('lmij,am->aijl', g_aaaa[o, o, o, o], t1_aa, optimize=True)
        _m += -1 * einsum('lacj,ci->aijl', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('laci,cj->aijl', g_aaaa[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,caim->aijl', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmjc,acim->aijl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmci,cajm->aijl', g_aaaa[o, o, v, o], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmic,acjm->aijl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lacd,cdij->aijl', g_aaaa[o, v, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cdaijm->aijl', g_aaaa[o, o, v, v], t3_aaaaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cadijm->aijl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,acdijm->aijl', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 1 * einsum('lmcd,daij,cm->aijl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,caij,dm->aijl', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,daim,cj->aijl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,adim,cj->aijl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,dajm,ci->aijl', g_aaaa[o, o, v, v], t2_aaaa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,adjm,ci->aijl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdij->aijl', g_aaaa[o, o, v, v], t1_aa, t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcj,am,ci->aijl', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmci,am,cj->aijl', g_aaaa[o, o, v, o], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lacd,cj,di->aijl', g_aaaa[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,am,cj,di->aijl', g_aaaa[o, o, v, v], t1_aa, t1_aa, t1_aa, optimize=True)
        I['m76'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,ablk->abck', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('abck->abck', g_abab[v, v, v, o], optimize=True)
        _m += -1 * einsum('alck,bl->abck', g_abab[v, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lbck,al->abck', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('abcd,dk->abck', g_abab[v, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,ablm->abck', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmck,ablm->abck', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('ladc,dblk->abck', g_aaaa[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('alcd,dbkl->abck', g_abab[v, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lbcd,adlk->abck', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmdc,dabmlk->abck', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,adblkm->abck', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcd,adblmk->abck', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmdc,ablk,dm->abck', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,ablk,dm->abck', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,ablm,dk->abck', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,ablm,dk->abck', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmdc,am,dblk->abck', g_aaaa[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,al,dbkm->abck', g_abab[o, o, v, v], t1_aa, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,adlk,bm->abck', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmck,al,bm->abck', g_abab[o, o, v, o], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('alcd,bl,dk->abck', g_abab[v, o, v, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lbcd,al,dk->abck', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,al,bm,dk->abck', g_abab[o, o, v, v], t1_aa, t1_bb, t1_bb, optimize=True)
        I['m77'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,abjl->abcj', f_bb[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('abjc->abcj', g_abab[v, v, o, v], optimize=True)
        _m += -1 * einsum('aljc,bl->abcj', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lbjc,al->abcj', g_abab[o, v, o, v], t1_aa, optimize=True)
        _m += 1 * einsum('abdc,dj->abcj', g_abab[v, v, v, v], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmjc,ablm->abcj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmjc,ablm->abcj', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('aldc,dbjl->abcj', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lbdc,dajl->abcj', g_abab[o, v, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lbdc,adjl->abcj', g_bbbb[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmdc,dabjlm->abcj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmdc,dabjlm->abcj', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmdc,adbjlm->abcj', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmdc,abjm,dl->abcj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,abjl,dm->abcj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmdc,ablm,dj->abcj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmdc,ablm,dj->abcj', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,al,dbjm->abcj', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,dajl,bm->abcj', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += -1 * einsum('lmdc,adjl,bm->abcj', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmjc,al,bm->abcj', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('aldc,bl,dj->abcj', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lbdc,al,dj->abcj', g_abab[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,al,bm,dj->abcj', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m78'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,abil->abci', f_bb[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('abic->abci', g_abab[v, v, o, v], optimize=True)
        _m += 1 * einsum('alic,bl->abci', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('lbic,al->abci', g_abab[o, v, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('abdc,di->abci', g_abab[v, v, v, v], t1_aa, optimize=True)
        _m += -0.5 * einsum('lmic,ablm->abci', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmic,ablm->abci', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('aldc,dbil->abci', g_abab[v, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lbdc,dail->abci', g_abab[o, v, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lbdc,adil->abci', g_bbbb[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmdc,dabilm->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmdc,dabilm->abci', g_abab[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmdc,adbilm->abci', g_bbbb[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmdc,abim,dl->abci', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,abil,dm->abci', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,ablm,di->abci', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmdc,ablm,di->abci', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,al,dbim->abci', g_abab[o, o, v, v], t1_aa, t2_abab, optimize=True)
        _m += -1 * einsum('lmdc,dail,bm->abci', g_abab[o, o, v, v], t2_aaaa, t1_bb, optimize=True)
        _m += 1 * einsum('lmdc,adil,bm->abci', g_bbbb[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmic,al,bm->abci', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('aldc,bl,di->abci', g_abab[v, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lbdc,al,di->abci', g_abab[o, v, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,al,bm,di->abci', g_abab[o, o, v, v], t1_aa, t1_bb, t1_aa, optimize=True)
        I['m79'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('aljc,ck->ajkl', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('mljc,acmk->ajkl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += 1 * einsum('mlcd,admk,cj->ajkl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('mljc,am,ck->ajkl', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        I['m80'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lbjc,ck->bjkl', g_abab[o, v, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('lmcj,cbmk->bjkl', g_aaaa[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('lmjc,cbkm->bjkl', g_abab[o, o, o, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lmcd,dbmk,cj->bjkl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,dbkm,cj->bjkl', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += 1 * einsum('lmjc,bm,ck->bjkl', g_abab[o, o, o, v], t1_bb, t1_bb, optimize=True)
        I['m81'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('alic,ck->aikl', g_abab[v, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('mlic,acmk->aikl', g_abab[o, o, o, v], t2_abab, optimize=True)
        _m += -1 * einsum('mlcd,admk,ci->aikl', g_abab[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('mlic,am,ck->aikl', g_abab[o, o, o, v], t1_aa, t1_bb, optimize=True)
        I['m82'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lbic,ck->bikl', g_abab[o, v, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lmci,cbmk->bikl', g_aaaa[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lmic,cbkm->bikl', g_abab[o, o, o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,dbmk,ci->bikl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dbkm,ci->bikl', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmic,bm,ck->bikl', g_abab[o, o, o, v], t1_bb, t1_bb, optimize=True)
        I['m83'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        I['m84'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('acik->acik', t2_abab, optimize=True)
        _m += -0.5 * einsum('acik->acik', t2_abab, optimize=True)
        I['m85'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('acjk->acjk', t2_abab, optimize=True)
        _m += 0.5 * einsum('acjk->acjk', t2_abab, optimize=True)
        I['m86'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('caij->acij', t2_aaaa, optimize=True)
        I['m87'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('adik->adik', t2_abab, optimize=True)
        _m += -0.5 * einsum('adik->adik', t2_abab, optimize=True)
        I['m88'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('adjk->adjk', t2_abab, optimize=True)
        _m += 0.5 * einsum('adjk->adjk', t2_abab, optimize=True)
        I['m89'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('ak->ak', f_bb[v, o], optimize=True)
        _m += 1 * einsum('lk,al->ak', f_bb[o, o], t1_bb, optimize=True)
        _m += -1 * einsum('ac,ck->ak', f_bb[v, v], t1_bb, optimize=True)
        _m += -1 * einsum('lc,calk->ak', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('lc,cakl->ak', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lc,al,ck->ak', f_bb[o, v], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lack,cl->ak', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lack,cl->ak', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,calm->ak', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmck,calm->ak', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmck,calm->ak', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lacd,cdlk->ak', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lacd,cdlk->ak', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdkl->ak', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdamlk->ak', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdalkm->ak', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('lmcd,cdalmk->ak', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdalkm->ak', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('lmcd,cdalmk->ak', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.25 * einsum('lmcd,cdaklm->ak', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('lmcd,dalk,cm->ak', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,calk,dm->ak', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,dakm,cl->ak', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dakl,cm->ak', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,calm,dk->ak', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,calm,dk->ak', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,dalm,ck->ak', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdlk->ak', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdlk->ak', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdkl->ak', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += 1 * einsum('lmck,am,cl->ak', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmck,al,cm->ak', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cl,dk->ak', g_abab[o, v, v, v], t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,cl,dk->ak', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,cl,dk->ak', g_abab[o, o, v, v], t1_bb, t1_aa, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,al,cm,dk->ak', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m90'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,cajk->ajkl', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lajk->ajkl', g_bbbb[o, v, o, o], optimize=True)
        _m += -1 * einsum('lmjk,am->ajkl', g_bbbb[o, o, o, o], t1_bb, optimize=True)
        _m += 1 * einsum('lack,cj->ajkl', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lacj,ck->ajkl', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('mlck,camj->ajkl', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lmck,cajm->ajkl', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 1 * einsum('mlcj,camk->ajkl', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 1 * einsum('lmcj,cakm->ajkl', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lacd,cdjk->ajkl', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('mlcd,cdamkj->ajkl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('mlcd,cdamkj->ajkl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcd,cdajkm->ajkl', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('mlcd,dajk,cm->ajkl', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dajk,cm->ajkl', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('mlcd,camj,dk->ajkl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,dajm,ck->ajkl', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += 1 * einsum('mlcd,camk,dj->ajkl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,dakm,cj->ajkl', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdjk->ajkl', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('lmck,am,cj->ajkl', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcj,am,ck->ajkl', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += -1 * einsum('lacd,ck,dj->ajkl', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,am,ck,dj->ajkl', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m91'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,caik->aikl', f_aa[o, v], t2_abab, optimize=True)
        _m += 1 * einsum('laik->aikl', g_abab[o, v, o, o], optimize=True)
        _m += -1 * einsum('lmik,am->aikl', g_abab[o, o, o, o], t1_bb, optimize=True)
        _m += 1 * einsum('lack,ci->aikl', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmck,caim->aikl', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdik->aikl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lacd,cdik->aikl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,cdaimk->aikl', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdaikm->aikl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmcd,cdaikm->aikl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -1 * einsum('lmcd,daik,cm->aikl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,caik,dm->aikl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -1 * einsum('lmcd,caim,dk->aikl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdik->aikl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,am,cdik->aikl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += -1 * einsum('lmck,am,ci->aikl', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lacd,dk,ci->aikl', g_abab[o, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,am,dk,ci->aikl', g_abab[o, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        I['m92'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -1 * einsum('lc,caij->aijl', f_aa[o, v], t2_abab, optimize=True)
        _m += -1 * einsum('laij->aijl', g_abab[o, v, o, o], optimize=True)
        _m += 1 * einsum('lmij,am->aijl', g_abab[o, o, o, o], t1_bb, optimize=True)
        _m += -1 * einsum('lacj,ci->aijl', g_abab[o, v, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,caim->aijl', g_abab[o, o, v, o], t2_abab, optimize=True)
        _m += -0.5 * einsum('lacd,cdij->aijl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lacd,cdij->aijl', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdaimj->aijl', g_aaaa[o, o, v, v], t3_aabaab, optimize=True)
        _m += 0.5 * einsum('lmcd,cdaijm->aijl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 0.5 * einsum('lmcd,cdaijm->aijl', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += 1 * einsum('lmcd,daij,cm->aijl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,caij,dm->aijl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,caim,dj->aijl', g_abab[o, o, v, v], t2_abab, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdij->aijl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,am,cdij->aijl', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('lmcj,am,ci->aijl', g_abab[o, o, v, o], t1_bb, t1_aa, optimize=True)
        _m += -1 * einsum('lacd,dj,ci->aijl', g_abab[o, v, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,am,dj,ci->aijl', g_abab[o, o, v, v], t1_bb, t1_bb, t1_aa, optimize=True)
        I['m93'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lc,abkl->abck', f_bb[o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('abck->abck', g_bbbb[v, v, v, o], optimize=True)
        _m += -1 * einsum('abdc,dk->abck', g_bbbb[v, v, v, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmck,ablm->abck', g_bbbb[o, o, v, o], t2_bbbb, optimize=True)
        _m += 0.5 * einsum('lmdc,dablkm->abck', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmdc,dablmk->abck', g_abab[o, o, v, v], t3_abbabb, optimize=True)
        _m += -0.5 * einsum('lmdc,dabklm->abck', g_bbbb[o, o, v, v], t3_bbbbbb, optimize=True)
        _m += 1 * einsum('lmdc,abkm,dl->abck', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,abkl,dm->abck', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,ablm,dk->abck', g_bbbb[o, o, v, v], t2_bbbb, t1_bb, optimize=True)
        _m += -1 * einsum('lmck,am,bl->abck', g_bbbb[o, o, v, o], t1_bb, t1_bb, optimize=True)
        _m += 1 * einsum('lmdc,am,bl,dk->abck', g_bbbb[o, o, v, v], t1_bb, t1_bb, t1_bb, optimize=True)
        I['m94'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('lack,bl->abck', g_bbbb[o, v, v, o], t1_bb, optimize=True)
        _m += 1 * einsum('ladc,dblk->abck', g_abab[o, v, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('ladc,dbkl->abck', g_bbbb[o, v, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lmdc,am,dblk->abck', g_abab[o, o, v, v], t1_bb, t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,dbkl->abck', g_bbbb[o, o, v, v], t1_bb, t2_bbbb, optimize=True)
        _m += -1 * einsum('ladc,bl,dk->abck', g_bbbb[o, v, v, v], t1_bb, t1_bb, optimize=True)
        I['m95'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 1 * einsum('laic,ck->aikl', g_abab[o, v, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lmci,camk->aikl', g_aaaa[o, o, v, o], t2_abab, optimize=True)
        _m += -1 * einsum('lmic,cakm->aikl', g_abab[o, o, o, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,damk,ci->aikl', g_aaaa[o, o, v, v], t2_abab, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dakm,ci->aikl', g_abab[o, o, v, v], t2_bbbb, t1_aa, optimize=True)
        _m += -1 * einsum('lmic,am,ck->aikl', g_abab[o, o, o, v], t1_bb, t1_bb, optimize=True)
        I['m96'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('caij->acij', t2_abab, optimize=True)
        _m += 0.5 * einsum('caij->acij', t2_abab, optimize=True)
        I['m97'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('cajk->acjk', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('cajk->acjk', t2_bbbb, optimize=True)
        I['m98'] = _m
        del _m
    if (3, 2) in blocks:
        _m = 0.5 * einsum('caij->acij', t2_abab, optimize=True)
        _m += 0.5 * einsum('caij->acij', t2_abab, optimize=True)
        I['m99'] = _m
        del _m
    if (3, 2) in blocks:
        _m = -0.5 * einsum('dajk->adjk', t2_bbbb, optimize=True)
        _m += -0.5 * einsum('dajk->adjk', t2_bbbb, optimize=True)
        I['m100'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ll->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('ll->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('lc,cl->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cl->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmlm->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,cl,dm->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dm,cl->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m101'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lk->kl', f_aa[o, o], optimize=True)
        _m += -1 * einsum('lc,ck->kl', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmck,cm->kl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmkc,cm->kl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cdkm->kl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cdkm->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdkm->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cm,dk->kl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dm,ck->kl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m102'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('li->il', f_aa[o, o], optimize=True)
        _m += -1 * einsum('lc,ci->il', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmci,cm->il', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmic,cm->il', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cdim->il', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cm,di->il', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dm,ci->il', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m103'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ac->ac', f_aa[v, v], optimize=True)
        _m += -1 * einsum('lc,al->ac', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('ladc,dl->ac', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('alcd,dl->ac', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,dalm->ac', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,al,dm->ac', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,dm->ac', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m104'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmjk->jklm', g_aaaa[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmck,cj->jklm', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,ck,dj->jklm', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m105'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmij->ijlm', g_aaaa[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('lmcd,cdij->ijlm', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cj,di->ijlm', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m106'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('lack->ackl', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('lmck,am->ackl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ladc,dk->ackl', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,dakm->ackl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,adkm->ackl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,dk->ackl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m107'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('alkc->ackl', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('mlkc,am->ackl', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('aldc,dk->ackl', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('mldc,dakm->ackl', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmdc,adkm->ackl', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('mldc,am,dk->ackl', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m108'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('laci->acil', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('lmci,am->acil', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ladc,di->acil', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,daim->acil', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,adim->acil', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,di->acil', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m109'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('alic->acil', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('mlic,am->acil', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('aldc,di->acil', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('mldc,daim->acil', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmdc,adim->acil', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('mldc,am,di->acil', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m110'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('lmcj,ck->jklm', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        I['m111'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmci,ck->iklm', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        I['m112'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('dajk->adjk', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('dajk->adjk', t2_aaaa, optimize=True)
        I['m113'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('daij->adij', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('daij->adij', t2_aaaa, optimize=True)
        I['m114'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('abkm->abkm', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abkm->abkm', t2_aaaa, optimize=True)
        I['m115'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('abim->abim', t2_aaaa, optimize=True)
        _m += 0.5 * einsum('abim->abim', t2_aaaa, optimize=True)
        I['m116'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ll->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('ll->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('lc,cl->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cl->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmlm->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,cl,dm->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dm,cl->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m117'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lk->kl', f_bb[o, o], optimize=True)
        _m += -1 * einsum('lc,ck->kl', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('mlck,cm->kl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmck,cm->kl', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('mlcd,cdmk->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('mlcd,cdmk->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdkm->kl', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('mlcd,cm,dk->kl', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,cm,dk->kl', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m118'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lj->jl', f_aa[o, o], optimize=True)
        _m += -1 * einsum('lc,cj->jl', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmcj,cm->jl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('lmjc,cm->jl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcd,cdjm->jl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,cdjm->jl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdjm->jl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,cm,dj->jl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,dm,cj->jl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m119'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('li->il', f_aa[o, o], optimize=True)
        _m += 1 * einsum('lc,ci->il', f_aa[o, v], t1_aa, optimize=True)
        _m += -1 * einsum('lmci,cm->il', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmic,cm->il', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,cm,di->il', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,dm,ci->il', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m120'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ac->ac', f_aa[v, v], optimize=True)
        _m += -1 * einsum('lc,al->ac', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('ladc,dl->ac', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('alcd,dl->ac', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,dalm->ac', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,adlm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,al,dm->ac', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += -1 * einsum('lmcd,al,dm->ac', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m121'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('bc->bc', f_bb[v, v], optimize=True)
        _m += -1 * einsum('lc,bl->bc', f_bb[o, v], t1_bb, optimize=True)
        _m += 1 * einsum('lbdc,dl->bc', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lbdc,dl->bc', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,dblm->bc', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmdc,dblm->bc', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmdc,dblm->bc', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lmdc,bm,dl->bc', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,bl,dm->bc', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m122'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmjk->jklm', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmjk->jklm', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmck,cj->jklm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('lmck,cj->jklm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,dk,cj->jklm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,dk,cj->jklm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m123'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('mlij->ijlm', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('mlcj,ci->ijlm', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += 0.5 * einsum('mlci,cj->ijlm', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -0.25 * einsum('mlcd,cdij->ijlm', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('mlcd,cj,di->ijlm', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m124'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('alck->ackl', g_abab[v, o, v, o], optimize=True)
        _m += 1 * einsum('mlck,am->ackl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('alcd,dk->ackl', g_abab[v, o, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('mlcd,admk->ackl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('mlcd,am,dk->ackl', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        I['m125'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lbck->bckl', g_abab[o, v, v, o], optimize=True)
        _m += 1 * einsum('lmck,bm->bckl', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lbcd,dk->bckl', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lmdc,dbmk->bckl', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,dbkm->bckl', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,bm,dk->bckl', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m126'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('lbck->bckl', g_bbbb[o, v, v, o], optimize=True)
        _m += -1 * einsum('lmck,bm->bckl', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lbdc,dk->bckl', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('mldc,dbmk->bckl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,dbkm->bckl', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmdc,bm,dk->bckl', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m127'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('lacj->acjl', g_aaaa[o, v, v, o], optimize=True)
        _m += -1 * einsum('lmcj,am->acjl', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += -1 * einsum('ladc,dj->acjl', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,dajm->acjl', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmcd,adjm->acjl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,am,dj->acjl', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m128'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('aljc->acjl', g_abab[v, o, o, v], optimize=True)
        _m += 1 * einsum('mljc,am->acjl', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += -1 * einsum('aldc,dj->acjl', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('mldc,dajm->acjl', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += 1 * einsum('lmdc,adjm->acjl', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('mldc,am,dj->acjl', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m129'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lbjc->bcjl', g_abab[o, v, o, v], optimize=True)
        _m += 1 * einsum('lmjc,bm->bcjl', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -1 * einsum('lbdc,dj->bcjl', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,dbjm->bcjl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,bm,dj->bcjl', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m130'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('laci->acil', g_aaaa[o, v, v, o], optimize=True)
        _m += 1 * einsum('lmci,am->acil', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('ladc,di->acil', g_aaaa[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,daim->acil', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmcd,adim->acil', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmdc,am,di->acil', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m131'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('alic->acil', g_abab[v, o, o, v], optimize=True)
        _m += -1 * einsum('mlic,am->acil', g_abab[o, o, o, v], t1_aa, optimize=True)
        _m += 1 * einsum('aldc,di->acil', g_abab[v, o, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('mldc,daim->acil', g_abab[o, o, v, v], t2_aaaa, optimize=True)
        _m += -1 * einsum('lmdc,adim->acil', g_bbbb[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('mldc,am,di->acil', g_abab[o, o, v, v], t1_aa, t1_aa, optimize=True)
        I['m132'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('lbic->bcil', g_abab[o, v, o, v], optimize=True)
        _m += -1 * einsum('lmic,bm->bcil', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('lbdc,di->bcil', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,dbim->bcil', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmdc,bm,di->bcil', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m133'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmjc,ck->jklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmjc,ck->jklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        I['m134'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('lmic,ck->iklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmic,ck->iklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        I['m135'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('bl->bl', t1_bb, optimize=True)
        _m += -0.5 * einsum('bl->bl', t1_bb, optimize=True)
        I['m136'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('al->al', t1_aa, optimize=True)
        _m += -0.5 * einsum('al->al', t1_aa, optimize=True)
        I['m137'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('adjk->adjk', t2_abab, optimize=True)
        _m += -0.5 * einsum('adjk->adjk', t2_abab, optimize=True)
        I['m138'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('dbjk->bdjk', t2_abab, optimize=True)
        _m += -0.5 * einsum('dbjk->bdjk', t2_abab, optimize=True)
        I['m139'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.25 * einsum('ablm->ablm', t2_abab, optimize=True)
        _m += 0.25 * einsum('ablm->ablm', t2_abab, optimize=True)
        _m += 0.25 * einsum('ablm->ablm', t2_abab, optimize=True)
        _m += 0.25 * einsum('ablm->ablm', t2_abab, optimize=True)
        I['m140'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('bm->bm', t1_bb, optimize=True)
        _m += 0.5 * einsum('bm->bm', t1_bb, optimize=True)
        I['m141'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('abmk->abkm', t2_abab, optimize=True)
        _m += -0.5 * einsum('abmk->abkm', t2_abab, optimize=True)
        I['m142'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('abjm->abjm', t2_abab, optimize=True)
        _m += -0.5 * einsum('abjm->abjm', t2_abab, optimize=True)
        I['m143'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('abim->abim', t2_abab, optimize=True)
        _m += 0.5 * einsum('abim->abim', t2_abab, optimize=True)
        I['m144'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ll->', f_aa[o, o], optimize=True)
        _m += 1 * einsum('ll->', f_bb[o, o], optimize=True)
        _m += 1 * einsum('lc,cl->', f_aa[o, v], t1_aa, optimize=True)
        _m += 1 * einsum('lc,cl->', f_bb[o, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmlm->', g_aaaa[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmlm->', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdlm->', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 0.5 * einsum('lmcd,cl,dm->', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,dm,cl->', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += -0.5 * einsum('lmcd,cm,dl->', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m145'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lk->kl', f_bb[o, o], optimize=True)
        _m += -1 * einsum('lc,ck->kl', f_bb[o, v], t1_bb, optimize=True)
        _m += -1 * einsum('mlck,cm->kl', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmck,cm->kl', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('mlcd,cdmk->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('mlcd,cdmk->kl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,cdkm->kl', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('mlcd,cm,dk->kl', g_abab[o, o, v, v], t1_aa, t1_bb, optimize=True)
        _m += 1 * einsum('lmcd,cm,dk->kl', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m146'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('li->il', f_aa[o, o], optimize=True)
        _m += 1 * einsum('lc,ci->il', f_aa[o, v], t1_aa, optimize=True)
        _m += -1 * einsum('lmci,cm->il', g_aaaa[o, o, v, o], t1_aa, optimize=True)
        _m += 1 * einsum('lmic,cm->il', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_aaaa[o, o, v, v], t2_aaaa, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,cdim->il', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmcd,cm,di->il', g_aaaa[o, o, v, v], t1_aa, t1_aa, optimize=True)
        _m += 1 * einsum('lmcd,dm,ci->il', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m147'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('ac->ac', f_bb[v, v], optimize=True)
        _m += -1 * einsum('lc,al->ac', f_bb[o, v], t1_bb, optimize=True)
        _m += 1 * einsum('ladc,dl->ac', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += 1 * einsum('ladc,dl->ac', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmdc,dalm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmdc,dalm->ac', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmdc,dalm->ac', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -1 * einsum('lmdc,am,dl->ac', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        _m += 1 * einsum('lmdc,al,dm->ac', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m148'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmjk->jklm', g_bbbb[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmck,cj->jklm', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -0.5 * einsum('lmcj,ck->jklm', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += 0.25 * einsum('lmcd,cdjk->jklm', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += -0.5 * einsum('lmcd,ck,dj->jklm', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m149'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmik->iklm', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmck,ci->iklm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdik->iklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdik->iklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,dk,ci->iklm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m150'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('lmik->iklm', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmck,ci->iklm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -0.25 * einsum('lmcd,cdik->iklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdik->iklm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,dk,ci->iklm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m151'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('lmij->ijlm', g_abab[o, o, o, o], optimize=True)
        _m += -0.5 * einsum('lmcj,ci->ijlm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += -0.25 * einsum('lmcd,cdij->ijlm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.25 * einsum('lmcd,cdij->ijlm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -0.5 * einsum('lmcd,dj,ci->ijlm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m152'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmij->ijlm', g_abab[o, o, o, o], optimize=True)
        _m += 0.5 * einsum('lmcj,ci->ijlm', g_abab[o, o, v, o], t1_aa, optimize=True)
        _m += 0.25 * einsum('lmcd,cdij->ijlm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.25 * einsum('lmcd,cdij->ijlm', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 0.5 * einsum('lmcd,dj,ci->ijlm', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m153'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -1 * einsum('lack->ackl', g_abab[o, v, v, o], optimize=True)
        _m += 1 * einsum('lmck,am->ackl', g_abab[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('lacd,dk->ackl', g_abab[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('lmdc,damk->ackl', g_aaaa[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmcd,dakm->ackl', g_abab[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmcd,am,dk->ackl', g_abab[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m154'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('lack->ackl', g_bbbb[o, v, v, o], optimize=True)
        _m += -1 * einsum('lmck,am->ackl', g_bbbb[o, o, v, o], t1_bb, optimize=True)
        _m += -1 * einsum('ladc,dk->ackl', g_bbbb[o, v, v, v], t1_bb, optimize=True)
        _m += 1 * einsum('mldc,damk->ackl', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += 1 * einsum('lmdc,dakm->ackl', g_bbbb[o, o, v, v], t2_bbbb, optimize=True)
        _m += 1 * einsum('lmdc,am,dk->ackl', g_bbbb[o, o, v, v], t1_bb, t1_bb, optimize=True)
        I['m155'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 1 * einsum('laic->acil', g_abab[o, v, o, v], optimize=True)
        _m += -1 * einsum('lmic,am->acil', g_abab[o, o, o, v], t1_bb, optimize=True)
        _m += 1 * einsum('ladc,di->acil', g_abab[o, v, v, v], t1_aa, optimize=True)
        _m += -1 * einsum('lmdc,daim->acil', g_abab[o, o, v, v], t2_abab, optimize=True)
        _m += -1 * einsum('lmdc,am,di->acil', g_abab[o, o, v, v], t1_bb, t1_aa, optimize=True)
        I['m156'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('lmic,ck->iklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        I['m157'] = _m
        del _m
    if (3, 3) in blocks:
        _m = -0.5 * einsum('lmic,ck->iklm', g_abab[o, o, o, v], t1_bb, optimize=True)
        I['m158'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('dajk->adjk', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('dajk->adjk', t2_bbbb, optimize=True)
        I['m159'] = _m
        del _m
    if (3, 3) in blocks:
        _m = 0.5 * einsum('abkm->abkm', t2_bbbb, optimize=True)
        _m += 0.5 * einsum('abkm->abkm', t2_bbbb, optimize=True)
        I['m160'] = _m
        del _m
    return I


def ipeom_ccsdt_sigma11_a(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((no,))
    _t = einsum('i,->i', r1_a, I['m0'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('j,ij->i', r1_a, I['m1'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma12_a(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((no,))
    _t = einsum('aij,aj->i', r2_aaa, I['m2'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('aij,aj->i', r2_bab, I['m3'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ajk,aijk->i', r2_aaa, I['m4'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ajk,aijk->i', r2_bab, I['m5'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma13_a(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((no,))
    _t = einsum('abijk,jkab->i', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    pacc(sigma, ((0.25, _t),))
    _t = einsum('abijk,abjk->i', r3_abaab, I['m6'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abijk,jkab->i', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    pacc(sigma, ((0.25, _t),))
    return sigma


def ipeom_ccsdt_sigma21_aaa(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('i,aj->aij', r1_a, I['m7'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('k,aijk->aij', r1_a, I['m8'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('k,aijk->aij', r1_a, I['m9'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    return sigma


def ipeom_ccsdt_sigma21_bab(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('i,aj->aij', r1_a, I['m10'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('k,aijk->aij', r1_a, I['m11'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma22_aaa(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('aij,->aij', r2_aaa, I['m12'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('aik,jk->aij', r2_aaa, I['m13'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('bij,ab->aij', r2_aaa, I['m14'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('akl,ijkl->aij', r2_aaa, I['m15'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bik,abjk->aij', r2_aaa, I['m16'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('bik,abjk->aij', r2_bab, I['m17'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('akl,ijkl->aij', r2_aaa, I['m18'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _p0 = einsum('bkl,klcb->c', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('c,caij->aij', _p0, t2_aaaa, optimize=True)
    del _p0
    pacc(sigma, ((-0.5, _t),))
    _p1 = einsum('bkl,klcb->c', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('c,acij->aij', _p1, I['m19'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma22_bab(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('aij,->aij', r2_bab, I['m20'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('aik,jk->aij', r2_bab, I['m21'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('akj,ik->aij', r2_bab, I['m22'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bij,ab->aij', r2_bab, I['m23'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('akl,ijkl->aij', r2_bab, I['m24'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bik,abjk->aij', r2_aaa, I['m25'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bik,abjk->aij', r2_bab, I['m26'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bkj,abik->aij', r2_bab, I['m27'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('bkl,klcb->c', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('c,caij->aij', _p0, t2_abab, optimize=True)
    del _p0
    pacc(sigma, ((-0.5, _t),))
    _p1 = einsum('bkl,klcb->c', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('c,acij->aij', _p1, I['m28'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma23_aaa(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('baijk,bk->aij', r3_aaaaa, I['m29'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abijk,bk->aij', r3_abaab, I['m30'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baikl,bjkl->aij', r3_aaaaa, I['m31'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('abikl,bjkl->aij', r3_abaab, I['m32'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 2, 1)),))
    _t = einsum('bcijk,abck->aij', r3_aaaaa, I['m33'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bcijk,abck->aij', r3_abaab, I['m34'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma23_bab(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,no,no))
    _t = einsum('baikj,bk->aij', r3_abaab, I['m35'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baijk,bk->aij', r3_bbabb, I['m36'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baikl,bjkl->aij', r3_abaab, I['m37'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baikl,bjkl->aij', r3_bbabb, I['m38'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baklj,bikl->aij', r3_abaab, I['m39'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bakjl,bikl->aij', r3_bbabb, I['m40'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('baklj,bikl->aij', r3_bbabb, I['m41'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bcikj,abck->aij', r3_abaab, I['m42'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bcijk,abck->aij', r3_bbabb, I['m43'], optimize=True)
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma31_aaaaa(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('i,abjk->abijk', r1_a, I['m44'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('i,abjk->abijk', r1_a, I['m45'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _t = einsum('j,abik->abijk', r1_a, I['m46'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('i,abjk->abijk', r1_a, I['m47'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 3, 2, 4)),))
    _t = einsum('k,abij->abijk', r1_a, I['m48'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('k,abij->abijk', r1_a, I['m49'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('i,abjk->abijk', r1_a, I['m50'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 4, 3, 2)),))
    _t = einsum('j,abik->abijk', r1_a, I['m51'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p0 = einsum('l,lc->c', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('c,cabijk->abijk', _p0, t3_aaaaaa, optimize=True)
    del _p0
    pacc(sigma, ((-1, _t),))
    _p1 = einsum('l,lmjk->jkm', r1_a, g_aaaa[o, o, o, o], optimize=True)
    _t = einsum('jkm,abim->abijk', _p1, t2_aaaa, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p2 = einsum('l,lmij->ijm', r1_a, g_aaaa[o, o, o, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p2, t2_aaaa, optimize=True)
    del _p2
    pacc(sigma, ((-1, _t),))
    _p3 = einsum('l,lack->ack', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('ack,cbij->abijk', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p4 = einsum('l,laci->aci', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p4, t2_aaaa, optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p5 = einsum('l,lmck->ckm', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ckm,cabijm->abijk', _p5, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p11 = einsum('ckm,cbij->bijkm', _p5, t2_aaaa, optimize=True)
    del _p5
    _t = einsum('bijkm,am->abijk', _p11, t1_aa, optimize=True)
    del _p11
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p6 = einsum('l,lmkc->ckm', r1_a, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ckm,bacijm->abijk', _p6, t3_aabaab, optimize=True)
    del _p6
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p7 = einsum('l,lmci->cim', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('cim,cabjkm->abijk', _p7, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t),))
    _p14 = einsum('cim,cbjk->bijkm', _p7, t2_aaaa, optimize=True)
    del _p7
    _t = einsum('bijkm,am->abijk', _p14, t1_aa, optimize=True)
    del _p14
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('l,lmic->cim', r1_a, g_abab[o, o, o, v], optimize=True)
    _t = einsum('cim,bacjkm->abijk', _p8, t3_aabaab, optimize=True)
    del _p8
    pacc(sigma, ((1, _t),))
    _p9 = einsum('l,lacd->acd', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('acd,cdbijk->abijk', _p9, t3_aaaaaa, optimize=True)
    del _p9
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p10 = einsum('l,lmkj->jkm', r1_a, I['h0'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p10, t2_aaaa, optimize=True)
    del _p10
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p12 = einsum('l,lmjk->jkm', r1_a, I['h0'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p12, t2_aaaa, optimize=True)
    del _p12
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _p13 = einsum('l,lmik->ikm', r1_a, I['h0'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p13, t2_aaaa, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p15 = einsum('l,ladk->adk', r1_a, I['h1'], optimize=True)
    _t = einsum('adk,dbij->abijk', _p15, t2_aaaa, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p16 = einsum('l,ladi->adi', r1_a, I['h1'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p16, t2_aaaa, optimize=True)
    del _p16
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p17 = einsum('l,ld->d', r1_a, I['h2'], optimize=True)
    _t = einsum('d,dabijk->abijk', _p17, t3_aaaaaa, optimize=True)
    del _p17
    pacc(sigma, ((1, _t),))
    _p18 = einsum('l,lc->c', r1_a, I['h3'], optimize=True)
    _t = einsum('c,cabijk->abijk', _p18, t3_aaaaaa, optimize=True)
    del _p18
    pacc(sigma, ((-1, _t),))
    _p19 = einsum('l,lmdk->dkm', r1_a, I['h4'], optimize=True)
    _t = einsum('dkm,dabijm->abijk', _p19, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p36 = einsum('dkm,dbij->bijkm', _p19, t2_aaaa, optimize=True)
    del _p19
    _t = einsum('bijkm,am->abijk', _p36, t1_aa, optimize=True)
    del _p36
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p20 = einsum('l,lmdk->dkm', r1_a, I['h5'], optimize=True)
    _t = einsum('dkm,badijm->abijk', _p20, t3_aabaab, optimize=True)
    del _p20
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p21 = einsum('l,lmdi->dim', r1_a, I['h4'], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p21, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p38 = einsum('dim,dbjk->bijkm', _p21, t2_aaaa, optimize=True)
    del _p21
    _t = einsum('bijkm,am->abijk', _p38, t1_aa, optimize=True)
    del _p38
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p22 = einsum('l,lmdi->dim', r1_a, I['h5'], optimize=True)
    _t = einsum('dim,badjkm->abijk', _p22, t3_aabaab, optimize=True)
    del _p22
    pacc(sigma, ((1, _t),))
    _p23 = einsum('l,lmcd->cdm', r1_a, g_aaaa[o, o, v, v], optimize=True)
    _p24 = einsum('cdm,cdbijk->bijkm', _p23, t3_aaaaaa, optimize=True)
    del _p23
    _t = einsum('bijkm,am->abijk', _p24, t1_aa, optimize=True)
    del _p24
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p25 = einsum('l,lmjk->jkm', r1_a, I['h6'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p25, t2_aaaa, optimize=True)
    del _p25
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 3, 2, 4)),))
    _p26 = einsum('l,lmij->ijm', r1_a, I['h6'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p26, t2_aaaa, optimize=True)
    del _p26
    pacc(sigma, ((-0.5, _t),))
    _p27 = einsum('l,ldak->adk', r1_a, I['h7'], optimize=True)
    _t = einsum('adk,dbij->abijk', _p27, t2_aaaa, optimize=True)
    del _p27
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p28 = einsum('l,lcak->ack', r1_a, I['h8'], optimize=True)
    _t = einsum('ack,cbij->abijk', _p28, t2_aaaa, optimize=True)
    del _p28
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p29 = einsum('l,ldai->adi', r1_a, I['h7'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p29, t2_aaaa, optimize=True)
    del _p29
    pacc(sigma, ((1, _t),))
    _p30 = einsum('l,lcai->aci', r1_a, I['h8'], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p30, t2_aaaa, optimize=True)
    del _p30
    pacc(sigma, ((1, _t),))
    _p31 = einsum('l,lcbi->bci', r1_a, I['h9'], optimize=True)
    _t = einsum('bci,cajk->abijk', _p31, t2_aaaa, optimize=True)
    del _p31
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p32 = einsum('l,lcbi->bci', r1_a, I['h8'], optimize=True)
    _t = einsum('bci,cajk->abijk', _p32, t2_aaaa, optimize=True)
    del _p32
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p33 = einsum('l,lcbk->bck', r1_a, I['h9'], optimize=True)
    _t = einsum('bck,caij->abijk', _p33, t2_aaaa, optimize=True)
    del _p33
    pacc(sigma, ((1, _t),))
    _p34 = einsum('l,lcbk->bck', r1_a, I['h8'], optimize=True)
    _t = einsum('bck,caij->abijk', _p34, t2_aaaa, optimize=True)
    del _p34
    pacc(sigma, ((-1, _t),))
    _p35 = einsum('l,lmkj->jkm', r1_a, I['h10'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p35, t2_aaaa, optimize=True)
    del _p35
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p37 = einsum('l,lmji->ijm', r1_a, I['h10'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p37, t2_aaaa, optimize=True)
    del _p37
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma31_abaab(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('i,abjk->abijk', r1_a, I['m52'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('i,abjk->abijk', r1_a, I['m53'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('j,abik->abijk', r1_a, I['m54'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('l,lc->c', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('c,cabijk->abijk', _p0, t3_aabaab, optimize=True)
    del _p0
    pacc(sigma, ((-1, _t),))
    _p1 = einsum('l,lmjk->jkm', r1_a, g_abab[o, o, o, o], optimize=True)
    _t = einsum('jkm,abim->abijk', _p1, t2_abab, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p2 = einsum('l,lmij->ijm', r1_a, g_aaaa[o, o, o, o], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p2, t2_abab, optimize=True)
    del _p2
    pacc(sigma, ((1, _t),))
    _p3 = einsum('l,lbck->bck', r1_a, g_abab[o, v, v, o], optimize=True)
    _t = einsum('bck,caij->abijk', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t),))
    _p4 = einsum('l,lacj->acj', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('acj,cbik->abijk', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((-1, _t),))
    _p5 = einsum('l,lbjc->bcj', r1_a, g_abab[o, v, o, v], optimize=True)
    _t = einsum('bcj,acik->abijk', _p5, t2_abab, optimize=True)
    del _p5
    pacc(sigma, ((1, _t),))
    _p6 = einsum('l,laci->aci', r1_a, g_aaaa[o, v, v, o], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p6, t2_abab, optimize=True)
    del _p6
    pacc(sigma, ((1, _t),))
    _p7 = einsum('l,lbic->bci', r1_a, g_abab[o, v, o, v], optimize=True)
    _t = einsum('bci,acjk->abijk', _p7, t2_abab, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t),))
    _p8 = einsum('l,lmck->ckm', r1_a, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ckm,cabijm->abijk', _p8, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p16 = einsum('ckm,caij->aijkm', _p8, t2_aaaa, optimize=True)
    del _p8
    _t = einsum('aijkm,bm->abijk', _p16, t1_bb, optimize=True)
    del _p16
    pacc(sigma, ((1, _t),))
    _p9 = einsum('l,lmcj->cjm', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('cjm,cabimk->abijk', _p9, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p17 = einsum('cjm,cbik->bijkm', _p9, t2_abab, optimize=True)
    del _p9
    _t = einsum('bijkm,am->abijk', _p17, t1_aa, optimize=True)
    del _p17
    pacc(sigma, ((1, _t),))
    _p10 = einsum('l,lmjc->cjm', r1_a, g_abab[o, o, o, v], optimize=True)
    _t = einsum('cjm,acbikm->abijk', _p10, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p18 = einsum('cjm,acik->aijkm', _p10, t2_abab, optimize=True)
    del _p10
    _t = einsum('aijkm,bm->abijk', _p18, t1_bb, optimize=True)
    del _p18
    pacc(sigma, ((-1, _t),))
    _p11 = einsum('l,lmci->cim', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('cim,cabjmk->abijk', _p11, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p23 = einsum('cim,cbjk->bijkm', _p11, t2_abab, optimize=True)
    del _p11
    _t = einsum('bijkm,am->abijk', _p23, t1_aa, optimize=True)
    del _p23
    pacc(sigma, ((-1, _t),))
    _p12 = einsum('l,lmic->cim', r1_a, g_abab[o, o, o, v], optimize=True)
    _t = einsum('cim,acbjkm->abijk', _p12, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p24 = einsum('cim,acjk->aijkm', _p12, t2_abab, optimize=True)
    del _p12
    _t = einsum('aijkm,bm->abijk', _p24, t1_bb, optimize=True)
    del _p24
    pacc(sigma, ((1, _t),))
    _p13 = einsum('l,lacd->acd', r1_a, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('acd,cdbijk->abijk', _p13, t3_aabaab, optimize=True)
    del _p13
    pacc(sigma, ((-0.5, _t),))
    _p14 = einsum('l,lbcd->bcd', r1_a, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bcd,cadijk->abijk', _p14, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('bcd,acdijk->abijk', _p14, t3_aabaab, optimize=True)
    del _p14
    pacc(sigma, ((0.5, _t),))
    _p15 = einsum('l,lmkj->jkm', r1_a, I['h11'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p19 = einsum('l,lmjk->jkm', r1_a, I['h12'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p19, t2_abab, optimize=True)
    del _p19
    pacc(sigma, ((-1, _t),))
    _p20 = einsum('l,lmji->ijm', r1_a, I['h0'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p20, t2_abab, optimize=True)
    del _p20
    pacc(sigma, ((1, _t),))
    _p21 = einsum('l,lmik->ikm', r1_a, I['h12'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p21, t2_abab, optimize=True)
    del _p21
    pacc(sigma, ((1, _t),))
    _p22 = einsum('l,lmij->ijm', r1_a, I['h0'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p22, t2_abab, optimize=True)
    del _p22
    pacc(sigma, ((-1, _t),))
    _p25 = einsum('l,lbck->bck', r1_a, I['h13'], optimize=True)
    _t = einsum('bck,caij->abijk', _p25, t2_aaaa, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t),))
    _p26 = einsum('l,ladj->adj', r1_a, I['h1'], optimize=True)
    _t = einsum('adj,dbik->abijk', _p26, t2_abab, optimize=True)
    del _p26
    pacc(sigma, ((1, _t),))
    _p27 = einsum('l,lbdj->bdj', r1_a, I['h14'], optimize=True)
    _t = einsum('bdj,adik->abijk', _p27, t2_abab, optimize=True)
    del _p27
    pacc(sigma, ((1, _t),))
    _p28 = einsum('l,ladi->adi', r1_a, I['h1'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p28, t2_abab, optimize=True)
    del _p28
    pacc(sigma, ((-1, _t),))
    _p29 = einsum('l,lbdi->bdi', r1_a, I['h14'], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p29, t2_abab, optimize=True)
    del _p29
    pacc(sigma, ((-1, _t),))
    _p30 = einsum('l,ld->d', r1_a, I['h2'], optimize=True)
    _t = einsum('d,dabijk->abijk', _p30, t3_aabaab, optimize=True)
    del _p30
    pacc(sigma, ((1, _t),))
    _p31 = einsum('l,lc->c', r1_a, I['h3'], optimize=True)
    _t = einsum('c,cabijk->abijk', _p31, t3_aabaab, optimize=True)
    del _p31
    pacc(sigma, ((-1, _t),))
    _p32 = einsum('l,lmck->ckm', r1_a, I['h15'], optimize=True)
    _t = einsum('ckm,cabijm->abijk', _p32, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p52 = einsum('ckm,caij->aijkm', _p32, t2_aaaa, optimize=True)
    del _p32
    _t = einsum('aijkm,bm->abijk', _p52, t1_bb, optimize=True)
    del _p52
    pacc(sigma, ((1, _t),))
    _p33 = einsum('l,lmdj->djm', r1_a, I['h4'], optimize=True)
    _t = einsum('djm,dabimk->abijk', _p33, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p53 = einsum('djm,dbik->bijkm', _p33, t2_abab, optimize=True)
    del _p33
    _t = einsum('bijkm,am->abijk', _p53, t1_aa, optimize=True)
    del _p53
    pacc(sigma, ((-1, _t),))
    _p34 = einsum('l,lmdj->djm', r1_a, I['h5'], optimize=True)
    _t = einsum('djm,adbikm->abijk', _p34, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p54 = einsum('djm,adik->aijkm', _p34, t2_abab, optimize=True)
    del _p34
    _t = einsum('aijkm,bm->abijk', _p54, t1_bb, optimize=True)
    del _p54
    pacc(sigma, ((-1, _t),))
    _p35 = einsum('l,lmdi->dim', r1_a, I['h4'], optimize=True)
    _t = einsum('dim,dabjmk->abijk', _p35, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p56 = einsum('dim,dbjk->bijkm', _p35, t2_abab, optimize=True)
    del _p35
    _t = einsum('bijkm,am->abijk', _p56, t1_aa, optimize=True)
    del _p56
    pacc(sigma, ((1, _t),))
    _p36 = einsum('l,lmdi->dim', r1_a, I['h5'], optimize=True)
    _t = einsum('dim,adbjkm->abijk', _p36, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p57 = einsum('dim,adjk->aijkm', _p36, t2_abab, optimize=True)
    del _p36
    _t = einsum('aijkm,bm->abijk', _p57, t1_bb, optimize=True)
    del _p57
    pacc(sigma, ((1, _t),))
    _p37 = einsum('l,lmcd->cdm', r1_a, g_aaaa[o, o, v, v], optimize=True)
    _p38 = einsum('cdm,cdbijk->bijkm', _p37, t3_aabaab, optimize=True)
    del _p37
    _t = einsum('bijkm,am->abijk', _p38, t1_aa, optimize=True)
    del _p38
    pacc(sigma, ((0.5, _t),))
    _p39 = einsum('l,lmcd->cdm', r1_a, g_abab[o, o, v, v], optimize=True)
    _p40 = einsum('cdm,cadijk->aijkm', _p39, t3_aabaab, optimize=True)
    _t = einsum('aijkm,bm->abijk', _p40, t1_bb, optimize=True)
    del _p40
    pacc(sigma, ((0.5, _t),))
    _p41 = einsum('cdm,acdijk->aijkm', _p39, t3_aabaab, optimize=True)
    del _p39
    _t = einsum('aijkm,bm->abijk', _p41, t1_bb, optimize=True)
    del _p41
    pacc(sigma, ((-0.5, _t),))
    _p42 = einsum('l,lmjk->jkm', r1_a, I['h16'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p42, I['m55'], optimize=True)
    del _p42
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p43 = einsum('l,lmij->ijm', r1_a, I['h6'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p43, t2_abab, optimize=True)
    del _p43
    pacc(sigma, ((0.5, _t),))
    _p44 = einsum('l,ldaj->adj', r1_a, I['h7'], optimize=True)
    _t = einsum('adj,dbik->abijk', _p44, t2_abab, optimize=True)
    del _p44
    pacc(sigma, ((-1, _t),))
    _p45 = einsum('l,lcaj->acj', r1_a, I['h8'], optimize=True)
    _t = einsum('acj,cbik->abijk', _p45, t2_abab, optimize=True)
    del _p45
    pacc(sigma, ((-1, _t),))
    _p46 = einsum('l,ldai->adi', r1_a, I['h7'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p46, t2_abab, optimize=True)
    del _p46
    pacc(sigma, ((1, _t),))
    _p47 = einsum('l,lcai->aci', r1_a, I['h8'], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p47, t2_abab, optimize=True)
    del _p47
    pacc(sigma, ((1, _t),))
    _p48 = einsum('l,ldbi->bdi', r1_a, I['h17'], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p48, t2_abab, optimize=True)
    del _p48
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p49 = einsum('l,lcbk->bck', r1_a, I['h18'], optimize=True)
    _t = einsum('bck,caij->abijk', _p49, t2_aaaa, optimize=True)
    del _p49
    pacc(sigma, ((-1, _t),))
    _p50 = einsum('l,lcbk->bck', r1_a, I['h19'], optimize=True)
    _t = einsum('bck,caij->abijk', _p50, t2_aaaa, optimize=True)
    del _p50
    pacc(sigma, ((1, _t),))
    _p51 = einsum('l,lmjk->jkm', r1_a, I['h20'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p51, t2_abab, optimize=True)
    del _p51
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p55 = einsum('l,lmji->ijm', r1_a, I['h10'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p55, t2_abab, optimize=True)
    del _p55
    pacc(sigma, ((-1, _t),))
    return sigma


def ipeom_ccsdt_sigma31_bbabb(r1_a, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('i,abjk->abijk', r1_a, I['m56'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('i,abjk->abijk', r1_a, I['m57'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p0 = einsum('l,lc->c', r1_a, f_aa[o, v], optimize=True)
    _t = einsum('c,cabijk->abijk', _p0, t3_abbabb, optimize=True)
    del _p0
    pacc(sigma, ((-1, _t),))
    _p1 = einsum('l,lmik->ikm', r1_a, g_abab[o, o, o, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p1, t2_bbbb, optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    _p2 = einsum('l,lmij->ijm', r1_a, g_abab[o, o, o, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p2, t2_bbbb, optimize=True)
    del _p2
    pacc(sigma, ((-1, _t),))
    _p3 = einsum('l,lack->ack', r1_a, g_abab[o, v, v, o], optimize=True)
    _t = einsum('ack,cbij->abijk', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p4 = einsum('l,laic->aci', r1_a, g_abab[o, v, o, v], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p4, t2_bbbb, optimize=True)
    del _p4
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p5 = einsum('l,lmck->ckm', r1_a, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ckm,cabijm->abijk', _p5, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p10 = einsum('ckm,cbij->bijkm', _p5, t2_abab, optimize=True)
    del _p5
    _t = einsum('bijkm,am->abijk', _p10, t1_bb, optimize=True)
    del _p10
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p6 = einsum('l,lmci->cim', r1_a, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('cim,cabmkj->abijk', _p6, t3_abbabb, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('l,lmic->cim', r1_a, g_abab[o, o, o, v], optimize=True)
    _t = einsum('cim,cabjkm->abijk', _p7, t3_bbbbbb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p13 = einsum('cim,cbjk->bijkm', _p7, t2_bbbb, optimize=True)
    del _p7
    _t = einsum('bijkm,am->abijk', _p13, t1_bb, optimize=True)
    del _p13
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('l,lacd->acd', r1_a, g_abab[o, v, v, v], optimize=True)
    _t = einsum('acd,cdbijk->abijk', _p8, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('acd,cdbijk->abijk', _p8, t3_abbabb, optimize=True)
    del _p8
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('l,lmki->ikm', r1_a, I['h11'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p9, t2_bbbb, optimize=True)
    del _p9
    pacc(sigma, ((1, _t),))
    _p11 = einsum('l,lmji->ijm', r1_a, I['h11'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p11, t2_bbbb, optimize=True)
    del _p11
    pacc(sigma, ((-1, _t),))
    _p12 = einsum('l,lmik->ikm', r1_a, I['h12'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p12, t2_bbbb, optimize=True)
    del _p12
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p14 = einsum('l,lack->ack', r1_a, I['h13'], optimize=True)
    _t = einsum('ack,cbij->abijk', _p14, t2_abab, optimize=True)
    del _p14
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p15 = einsum('l,ladi->adi', r1_a, I['h14'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p15, t2_bbbb, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p16 = einsum('l,ld->d', r1_a, I['h2'], optimize=True)
    _t = einsum('d,dabijk->abijk', _p16, t3_abbabb, optimize=True)
    del _p16
    pacc(sigma, ((1, _t),))
    _p17 = einsum('l,lc->c', r1_a, I['h3'], optimize=True)
    _t = einsum('c,cabijk->abijk', _p17, t3_abbabb, optimize=True)
    del _p17
    pacc(sigma, ((-1, _t),))
    _p18 = einsum('l,lmck->ckm', r1_a, I['h15'], optimize=True)
    _t = einsum('ckm,cabijm->abijk', _p18, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p34 = einsum('ckm,cbij->bijkm', _p18, t2_abab, optimize=True)
    del _p18
    _t = einsum('bijkm,am->abijk', _p34, t1_bb, optimize=True)
    del _p34
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 2, 4, 3)),))
    _p19 = einsum('l,lmdi->dim', r1_a, I['h4'], optimize=True)
    _t = einsum('dim,dabmkj->abijk', _p19, t3_abbabb, optimize=True)
    del _p19
    pacc(sigma, ((1, _t),))
    _p20 = einsum('l,lmdi->dim', r1_a, I['h5'], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p20, t3_bbbbbb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p36 = einsum('dim,dbjk->bijkm', _p20, t2_bbbb, optimize=True)
    del _p20
    _t = einsum('bijkm,am->abijk', _p36, t1_bb, optimize=True)
    del _p36
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p21 = einsum('l,lmcd->cdm', r1_a, g_abab[o, o, v, v], optimize=True)
    _p22 = einsum('cdm,cdbijk->bijkm', _p21, t3_abbabb, optimize=True)
    del _p21
    _t = einsum('bijkm,am->abijk', _p22, I['m58'], optimize=True)
    del _p22
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p23 = einsum('l,lmik->ikm', r1_a, I['h16'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p23, I['m59'], optimize=True)
    del _p23
    pacc(sigma, ((1, _t),))
    _p24 = einsum('l,lmij->ijm', r1_a, I['h16'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p24, I['m60'], optimize=True)
    del _p24
    pacc(sigma, ((1, _t),))
    _p25 = einsum('l,ldak->adk', r1_a, I['h21'], optimize=True)
    _t = einsum('adk,dbij->abijk', _p25, t2_abab, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p26 = einsum('l,lcak->ack', r1_a, I['h19'], optimize=True)
    _t = einsum('ack,cbij->abijk', _p26, t2_abab, optimize=True)
    del _p26
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p27 = einsum('l,ldai->adi', r1_a, I['h17'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p27, t2_bbbb, optimize=True)
    del _p27
    pacc(sigma, ((1, _t),))
    _p28 = einsum('l,ldbi->bdi', r1_a, I['h17'], optimize=True)
    _t = einsum('bdi,dajk->abijk', _p28, t2_bbbb, optimize=True)
    del _p28
    pacc(sigma, ((-1, _t),))
    _p29 = einsum('l,lcbj->bcj', r1_a, I['h18'], optimize=True)
    _t = einsum('bcj,caik->abijk', _p29, t2_abab, optimize=True)
    del _p29
    pacc(sigma, ((1, _t),))
    _p30 = einsum('l,lcbj->bcj', r1_a, I['h19'], optimize=True)
    _t = einsum('bcj,caik->abijk', _p30, t2_abab, optimize=True)
    del _p30
    pacc(sigma, ((-1, _t),))
    _p31 = einsum('l,lcbk->bck', r1_a, I['h18'], optimize=True)
    _t = einsum('bck,caij->abijk', _p31, t2_abab, optimize=True)
    del _p31
    pacc(sigma, ((-1, _t),))
    _p32 = einsum('l,lcbk->bck', r1_a, I['h19'], optimize=True)
    _t = einsum('bck,caij->abijk', _p32, t2_abab, optimize=True)
    del _p32
    pacc(sigma, ((1, _t),))
    _p33 = einsum('l,lmik->ikm', r1_a, I['h20'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p33, t2_bbbb, optimize=True)
    del _p33
    pacc(sigma, ((1, _t),))
    _p35 = einsum('l,lmij->ijm', r1_a, I['h20'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p35, t2_bbbb, optimize=True)
    del _p35
    pacc(sigma, ((-1, _t),))
    return sigma


def ipeom_ccsdt_sigma32_aaaaa(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('bij,ak->abijk', r2_aaa, I['m61'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('bjk,ai->abijk', r2_aaa, I['m62'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bil,ajkl->abijk', r2_aaa, I['m63'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 3, 2, 4)),))
    _t = einsum('bkl,aijl->abijk', r2_aaa, I['m64'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('cij,abck->abijk', r2_aaa, I['m65'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('cjk,abci->abijk', r2_aaa, I['m66'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cij,abck->abijk', r2_aaa, I['m67'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('bil,ajkl->abijk', r2_aaa, I['m68'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 4, 3, 2)),))
    _t = einsum('bjl,aikl->abijk', r2_aaa, I['m69'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('cjk,abci->abijk', r2_aaa, I['m70'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p0 = einsum('blm,lmck->bck', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('bck,caij->abijk', _p0, t2_aaaa, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 2, 4, 3)), (-0.5, _t.transpose(1, 0, 2, 3, 4)), (0.5, _t.transpose(1, 0, 2, 4, 3)),))
    _p1 = einsum('cil,lmck->ikm', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p1, t2_aaaa, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p2 = einsum('cil,mlkc->ikm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p2, t2_aaaa, optimize=True)
    del _p2
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p3 = einsum('cil,lmcj->ijm', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _p4 = einsum('cil,mljc->ijm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p4, t2_aaaa, optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _p5 = einsum('blm,lmci->bci', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('bci,cajk->abijk', _p5, t2_aaaa, optimize=True)
    del _p5
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p6 = einsum('cjl,lmci->ijm', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p6, t2_aaaa, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p7 = einsum('cjl,mlic->ijm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p7, t2_aaaa, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p8 = einsum('cil,ladc->adi', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p8, t2_aaaa, optimize=True)
    del _p8
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 3, 2, 4)),))
    _p9 = einsum('cil,aldc->adi', r2_bab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p9, t2_aaaa, optimize=True)
    del _p9
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 3, 2, 4)),))
    _p10 = einsum('ckl,ladc->adk', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('adk,dbij->abijk', _p10, t2_aaaa, optimize=True)
    del _p10
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p11 = einsum('ckl,aldc->adk', r2_bab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('adk,dbij->abijk', _p11, t2_aaaa, optimize=True)
    del _p11
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p12 = einsum('blm,lmcd->bcd', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bcd,cdaijk->abijk', _p12, t3_aaaaaa, optimize=True)
    del _p12
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(1, 0, 2, 3, 4)),))
    _p13 = einsum('cil,lmdc->dim', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p13, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p31 = einsum('dim,dbjk->bijkm', _p13, t2_aaaa, optimize=True)
    del _p13
    _t = einsum('bijkm,am->abijk', _p31, t1_aa, optimize=True)
    del _p31
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 3, 2, 4)),))
    _p14 = einsum('cil,mldc->dim', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p14, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p32 = einsum('dim,dbjk->bijkm', _p14, t2_aaaa, optimize=True)
    del _p14
    _t = einsum('bijkm,am->abijk', _p32, t1_aa, optimize=True)
    del _p32
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)), (1, _t.transpose(1, 0, 2, 3, 4)), (-1, _t.transpose(1, 0, 3, 2, 4)),))
    _p15 = einsum('cil,lmcd->dim', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,badjkm->abijk', _p15, t3_aabaab, optimize=True)
    del _p15
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p16 = einsum('cil,lmdc->dim', r2_bab, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('dim,badjkm->abijk', _p16, t3_aabaab, optimize=True)
    del _p16
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p17 = einsum('ckl,lmdc->dkm', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('dkm,dabijm->abijk', _p17, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p33 = einsum('dkm,dbij->bijkm', _p17, t2_aaaa, optimize=True)
    del _p17
    _t = einsum('bijkm,am->abijk', _p33, t1_aa, optimize=True)
    del _p33
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p18 = einsum('ckl,mldc->dkm', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dkm,dabijm->abijk', _p18, t3_aaaaaa, optimize=True)
    pacc(sigma, ((1, _t),))
    _p34 = einsum('dkm,dbij->bijkm', _p18, t2_aaaa, optimize=True)
    del _p18
    _t = einsum('bijkm,am->abijk', _p34, t1_aa, optimize=True)
    del _p34
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p19 = einsum('ckl,lmcd->dkm', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dkm,badijm->abijk', _p19, t3_aabaab, optimize=True)
    del _p19
    pacc(sigma, ((-1, _t),))
    _p20 = einsum('ckl,lmdc->dkm', r2_bab, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('dkm,badijm->abijk', _p20, t3_aabaab, optimize=True)
    del _p20
    pacc(sigma, ((1, _t),))
    _p21 = einsum('clm,lmdc->d', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p21, t3_aaaaaa, optimize=True)
    del _p21
    pacc(sigma, ((-0.5, _t),))
    _p22 = einsum('clm,lmdc->d', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p22, t3_aaaaaa, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('d,dabijk->abijk', _p22, t3_aaaaaa, optimize=True)
    del _p22
    pacc(sigma, ((-0.5, _t),))
    _p23 = einsum('blm,lmdk->bdk', r2_aaa, I['h4'], optimize=True)
    _t = einsum('bdk,daij->abijk', _p23, t2_aaaa, optimize=True)
    del _p23
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)), (0.5, _t.transpose(1, 0, 2, 3, 4)), (-0.5, _t.transpose(1, 0, 2, 4, 3)),))
    _p24 = einsum('cil,lmck->ikm', r2_aaa, I['h4'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p24, t2_aaaa, optimize=True)
    del _p24
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p25 = einsum('cil,mlck->ikm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p25, t2_aaaa, optimize=True)
    del _p25
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p26 = einsum('cil,lmcj->ijm', r2_aaa, I['h4'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p26, t2_aaaa, optimize=True)
    del _p26
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 4, 3, 2)),))
    _p27 = einsum('cil,mlcj->ijm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p27, t2_aaaa, optimize=True)
    del _p27
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _p28 = einsum('blm,lmdi->bdi', r2_aaa, I['h4'], optimize=True)
    _t = einsum('bdi,dajk->abijk', _p28, t2_aaaa, optimize=True)
    del _p28
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p29 = einsum('cjl,lmci->ijm', r2_aaa, I['h4'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p29, t2_aaaa, optimize=True)
    del _p29
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p30 = einsum('cjl,mlci->ijm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p30, t2_aaaa, optimize=True)
    del _p30
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma


def ipeom_ccsdt_sigma32_abaab(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('aij,bk->abijk', r2_aaa, I['m71'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bik,aj->abijk', r2_bab, I['m72'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bjk,ai->abijk', r2_bab, I['m73'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bil,ajkl->abijk', r2_bab, I['m74'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('ail,bjkl->abijk', r2_aaa, I['m75'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('blk,aijl->abijk', r2_bab, I['m76'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cij,abck->abijk', r2_aaa, I['m77'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cik,abcj->abijk', r2_bab, I['m78'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cjk,abci->abijk', r2_bab, I['m79'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bil,ajkl->abijk', r2_bab, I['m80'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ail,bjkl->abijk', r2_aaa, I['m81'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('bjl,aikl->abijk', r2_bab, I['m82'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ajl,bikl->abijk', r2_aaa, I['m83'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('blm,lmck->bck', r2_bab, g_abab[o, o, v, o], optimize=True)
    _t = einsum('bck,acij->abijk', _p0, I['m84'], optimize=True)
    del _p0
    pacc(sigma, ((1, _t),))
    _p1 = einsum('blm,lmjc->bcj', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('bcj,acik->abijk', _p1, I['m85'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    _p2 = einsum('alm,lmcj->acj', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('acj,cbik->abijk', _p2, t2_abab, optimize=True)
    del _p2
    pacc(sigma, ((0.5, _t),))
    _p3 = einsum('cil,lmck->ikm', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p4 = einsum('cil,lmck->ikm', r2_bab, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p5 = einsum('cil,lmcj->ijm', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p5, t2_abab, optimize=True)
    del _p5
    pacc(sigma, ((-1, _t),))
    _p6 = einsum('cil,mljc->ijm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p6, t2_abab, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t),))
    _p7 = einsum('clk,lmjc->jkm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('jkm,abim->abijk', _p7, t2_abab, optimize=True)
    del _p7
    pacc(sigma, ((-1, _t),))
    _p8 = einsum('blm,lmic->bci', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('bci,acjk->abijk', _p8, I['m86'], optimize=True)
    del _p8
    pacc(sigma, ((1, _t),))
    _p9 = einsum('alm,lmci->aci', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('aci,cbjk->abijk', _p9, t2_abab, optimize=True)
    del _p9
    pacc(sigma, ((-0.5, _t),))
    _p10 = einsum('cjl,lmci->ijm', r2_aaa, g_aaaa[o, o, v, o], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((1, _t),))
    _p11 = einsum('cjl,mlic->ijm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p11, t2_abab, optimize=True)
    del _p11
    pacc(sigma, ((1, _t),))
    _p12 = einsum('clk,lmic->ikm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p12, t2_abab, optimize=True)
    del _p12
    pacc(sigma, ((1, _t),))
    _p13 = einsum('cil,ladc->adi', r2_aaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p13, t2_abab, optimize=True)
    del _p13
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p14 = einsum('cil,aldc->adi', r2_bab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p14, t2_abab, optimize=True)
    del _p14
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p15 = einsum('cil,lbcd->bdi', r2_aaa, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p16 = einsum('cil,lbdc->bdi', r2_bab, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p16, t2_abab, optimize=True)
    del _p16
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p17 = einsum('clk,lbdc->bdk', r2_bab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p17, t2_aaaa, optimize=True)
    del _p17
    pacc(sigma, ((-1, _t),))
    _p18 = einsum('blm,lmcd->bcd', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bcd,cadijk->abijk', _p18, t3_aabaab, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _t = einsum('bcd,acdijk->abijk', _p18, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.25, _t),))
    _t = einsum('bcd,cadijk->abijk', _p18, t3_aabaab, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _t = einsum('bcd,acdijk->abijk', _p18, t3_aabaab, optimize=True)
    del _p18
    pacc(sigma, ((-0.25, _t),))
    _p19 = einsum('alm,lmcd->acd', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('acd,cdbijk->abijk', _p19, t3_aabaab, optimize=True)
    del _p19
    pacc(sigma, ((0.25, _t),))
    _p20 = einsum('cil,lmdc->dim', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjmk->abijk', _p20, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p40 = einsum('dim,dbjk->bijkm', _p20, t2_abab, optimize=True)
    del _p20
    _t = einsum('bijkm,am->abijk', _p40, t1_aa, optimize=True)
    del _p40
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p21 = einsum('cil,mldc->dim', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjmk->abijk', _p21, t3_aabaab, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p41 = einsum('dim,dbjk->bijkm', _p21, t2_abab, optimize=True)
    del _p21
    _t = einsum('bijkm,am->abijk', _p41, t1_aa, optimize=True)
    del _p41
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p22 = einsum('cil,lmcd->dim', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,adbjkm->abijk', _p22, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p42 = einsum('dim,adjk->aijkm', _p22, t2_abab, optimize=True)
    del _p22
    _t = einsum('aijkm,bm->abijk', _p42, t1_bb, optimize=True)
    del _p42
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p23 = einsum('cil,lmdc->dim', r2_bab, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('dim,adbjkm->abijk', _p23, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p43 = einsum('dim,adjk->aijkm', _p23, t2_abab, optimize=True)
    del _p23
    _t = einsum('aijkm,bm->abijk', _p43, t1_bb, optimize=True)
    del _p43
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p24 = einsum('clk,lmdc->dkm', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dkm,dabijm->abijk', _p24, t3_aabaab, optimize=True)
    pacc(sigma, ((1, _t),))
    _p44 = einsum('dkm,daij->aijkm', _p24, t2_aaaa, optimize=True)
    del _p24
    _t = einsum('aijkm,bm->abijk', _p44, t1_bb, optimize=True)
    del _p44
    pacc(sigma, ((1, _t),))
    _p25 = einsum('clm,lmdc->d', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p25, t3_aabaab, optimize=True)
    del _p25
    pacc(sigma, ((-0.5, _t),))
    _p26 = einsum('clm,lmdc->d', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p26, t3_aabaab, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('d,dabijk->abijk', _p26, t3_aabaab, optimize=True)
    del _p26
    pacc(sigma, ((-0.5, _t),))
    _p27 = einsum('blm,lmck->bck', r2_bab, I['h15'], optimize=True)
    _t = einsum('bck,acij->abijk', _p27, I['m87'], optimize=True)
    del _p27
    pacc(sigma, ((1, _t),))
    _p28 = einsum('blm,lmdj->bdj', r2_bab, I['h5'], optimize=True)
    _t = einsum('bdj,adik->abijk', _p28, I['m88'], optimize=True)
    del _p28
    pacc(sigma, ((1, _t),))
    _p29 = einsum('alm,lmdj->adj', r2_aaa, I['h4'], optimize=True)
    _t = einsum('adj,dbik->abijk', _p29, t2_abab, optimize=True)
    del _p29
    pacc(sigma, ((-0.5, _t),))
    _p30 = einsum('cil,lmck->ikm', r2_aaa, I['h15'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p30, t2_abab, optimize=True)
    del _p30
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 3, 2, 4)),))
    _p31 = einsum('cil,lmck->ikm', r2_bab, I['h22'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p31, t2_abab, optimize=True)
    del _p31
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p32 = einsum('cil,lmcj->ijm', r2_aaa, I['h4'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p32, t2_abab, optimize=True)
    del _p32
    pacc(sigma, ((1, _t),))
    _p33 = einsum('cil,mlcj->ijm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p33, t2_abab, optimize=True)
    del _p33
    pacc(sigma, ((-1, _t),))
    _p34 = einsum('clk,lmcj->jkm', r2_bab, I['h5'], optimize=True)
    _t = einsum('jkm,abim->abijk', _p34, t2_abab, optimize=True)
    del _p34
    pacc(sigma, ((-1, _t),))
    _p35 = einsum('blm,lmdi->bdi', r2_bab, I['h5'], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p35, I['m89'], optimize=True)
    del _p35
    pacc(sigma, ((1, _t),))
    _p36 = einsum('alm,lmdi->adi', r2_aaa, I['h4'], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p36, t2_abab, optimize=True)
    del _p36
    pacc(sigma, ((0.5, _t),))
    _p37 = einsum('cjl,lmci->ijm', r2_aaa, I['h4'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p37, t2_abab, optimize=True)
    del _p37
    pacc(sigma, ((-1, _t),))
    _p38 = einsum('cjl,mlci->ijm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p38, t2_abab, optimize=True)
    del _p38
    pacc(sigma, ((1, _t),))
    _p39 = einsum('clk,lmci->ikm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p39, t2_abab, optimize=True)
    del _p39
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma32_bbabb(r2_aaa, r2_bab, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('bij,ak->abijk', r2_bab, I['m90'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('bil,ajkl->abijk', r2_bab, I['m91'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('blj,aikl->abijk', r2_bab, I['m92'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('blk,aijl->abijk', r2_bab, I['m93'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('cij,abck->abijk', r2_bab, I['m94'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('cij,abck->abijk', r2_bab, I['m95'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('blj,aikl->abijk', r2_bab, I['m96'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p0 = einsum('blm,lmck->bck', r2_bab, g_abab[o, o, v, o], optimize=True)
    _t = einsum('bck,acij->abijk', _p0, I['m97'], optimize=True)
    del _p0
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p1 = einsum('cil,lmck->ikm', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p1, t2_bbbb, optimize=True)
    del _p1
    pacc(sigma, ((-1, _t),))
    _p2 = einsum('cil,lmck->ikm', r2_bab, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p2, t2_bbbb, optimize=True)
    del _p2
    pacc(sigma, ((-1, _t),))
    _p3 = einsum('cil,lmcj->ijm', r2_aaa, g_abab[o, o, v, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p3, t2_bbbb, optimize=True)
    del _p3
    pacc(sigma, ((1, _t),))
    _p4 = einsum('cil,lmcj->ijm', r2_bab, g_bbbb[o, o, v, o], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p4, t2_bbbb, optimize=True)
    del _p4
    pacc(sigma, ((1, _t),))
    _p5 = einsum('blm,lmic->bci', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('bci,acjk->abijk', _p5, I['m98'], optimize=True)
    del _p5
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p6 = einsum('clj,lmic->ijm', r2_bab, g_abab[o, o, o, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p6, t2_bbbb, optimize=True)
    del _p6
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    _p7 = einsum('cil,lacd->adi', r2_aaa, g_abab[o, v, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p7, t2_bbbb, optimize=True)
    del _p7
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('cil,ladc->adi', r2_bab, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p8, t2_bbbb, optimize=True)
    del _p8
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('clj,ladc->adj', r2_bab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('adj,dbik->abijk', _p9, t2_abab, optimize=True)
    del _p9
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p10 = einsum('clk,ladc->adk', r2_bab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('adk,dbij->abijk', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p11 = einsum('blm,lmcd->bcd', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bcd,cdaijk->abijk', _p11, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bcd,cdaijk->abijk', _p11, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bcd,cdaijk->abijk', _p11, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bcd,cdaijk->abijk', _p11, t3_abbabb, optimize=True)
    del _p11
    pacc(sigma, ((-0.25, _t), (0.25, _t.transpose(1, 0, 2, 3, 4)),))
    _p12 = einsum('cil,lmdc->dim', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('dim,dabmkj->abijk', _p12, t3_abbabb, optimize=True)
    del _p12
    pacc(sigma, ((1, _t),))
    _p13 = einsum('cil,lmcd->dim', r2_aaa, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p13, t3_bbbbbb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p27 = einsum('dim,dbjk->bijkm', _p13, t2_bbbb, optimize=True)
    del _p13
    _t = einsum('bijkm,am->abijk', _p27, t1_bb, optimize=True)
    del _p27
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p14 = einsum('cil,mldc->dim', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dim,dabmkj->abijk', _p14, t3_abbabb, optimize=True)
    del _p14
    pacc(sigma, ((-1, _t),))
    _p15 = einsum('cil,lmdc->dim', r2_bab, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('dim,dabjkm->abijk', _p15, t3_bbbbbb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p28 = einsum('dim,dbjk->bijkm', _p15, t2_bbbb, optimize=True)
    del _p15
    _t = einsum('bijkm,am->abijk', _p28, t1_bb, optimize=True)
    del _p28
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p16 = einsum('clj,lmdc->djm', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('djm,dabikm->abijk', _p16, t3_abbabb, optimize=True)
    pacc(sigma, ((-1, _t),))
    _p29 = einsum('djm,dbik->bijkm', _p16, t2_abab, optimize=True)
    del _p16
    _t = einsum('bijkm,am->abijk', _p29, t1_bb, optimize=True)
    del _p29
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p17 = einsum('clk,lmdc->dkm', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('dkm,dabijm->abijk', _p17, t3_abbabb, optimize=True)
    pacc(sigma, ((1, _t),))
    _p30 = einsum('dkm,dbij->bijkm', _p17, t2_abab, optimize=True)
    del _p17
    _t = einsum('bijkm,am->abijk', _p30, t1_bb, optimize=True)
    del _p30
    pacc(sigma, ((-1, _t), (1, _t.transpose(1, 0, 2, 3, 4)),))
    _p18 = einsum('clm,lmdc->d', r2_aaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p18, t3_abbabb, optimize=True)
    del _p18
    pacc(sigma, ((-0.5, _t),))
    _p19 = einsum('clm,lmdc->d', r2_bab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('d,dabijk->abijk', _p19, t3_abbabb, optimize=True)
    pacc(sigma, ((-0.5, _t),))
    _t = einsum('d,dabijk->abijk', _p19, t3_abbabb, optimize=True)
    del _p19
    pacc(sigma, ((-0.5, _t),))
    _p20 = einsum('blm,lmck->bck', r2_bab, I['h15'], optimize=True)
    _t = einsum('bck,acij->abijk', _p20, I['m99'], optimize=True)
    del _p20
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _p21 = einsum('cil,lmck->ikm', r2_aaa, I['h15'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p21, t2_bbbb, optimize=True)
    del _p21
    pacc(sigma, ((-1, _t),))
    _p22 = einsum('cil,lmck->ikm', r2_bab, I['h22'], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p22, t2_bbbb, optimize=True)
    del _p22
    pacc(sigma, ((1, _t),))
    _p23 = einsum('cil,lmcj->ijm', r2_aaa, I['h15'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p23, t2_bbbb, optimize=True)
    del _p23
    pacc(sigma, ((1, _t),))
    _p24 = einsum('cil,lmcj->ijm', r2_bab, I['h22'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p24, t2_bbbb, optimize=True)
    del _p24
    pacc(sigma, ((-1, _t),))
    _p25 = einsum('blm,lmdi->bdi', r2_bab, I['h5'], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p25, I['m100'], optimize=True)
    del _p25
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p26 = einsum('clj,lmci->ijm', r2_bab, I['h5'], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p26, t2_bbbb, optimize=True)
    del _p26
    pacc(sigma, ((-1, _t), (1, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma


def ipeom_ccsdt_sigma33_aaaaa(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('abijk,->abijk', r3_aaaaa, I['m101'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abijl,kl->abijk', r3_aaaaa, I['m102'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('abjkl,il->abijk', r3_aaaaa, I['m103'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbijk,ac->abijk', r3_aaaaa, I['m104'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('abilm,jklm->abijk', r3_aaaaa, I['m105'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('abklm,ijlm->abijk', r3_aaaaa, I['m106'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbijl,ackl->abijk', r3_aaaaa, I['m107'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('bcijl,ackl->abijk', r3_abaab, I['m108'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('cbjkl,acil->abijk', r3_aaaaa, I['m109'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('bcjkl,acil->abijk', r3_abaab, I['m110'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('cdijk,abcd->abijk', r3_aaaaa, g_aaaa[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('abilm,jklm->abijk', r3_aaaaa, I['m111'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 4, 3, 2)),))
    _t = einsum('abjlm,iklm->abijk', r3_aaaaa, I['m112'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p0 = einsum('cdijk,lacd->aijkl', r3_aaaaa, g_aaaa[o, v, v, v], optimize=True)
    _t = einsum('aijkl,bl->abijk', _p0, t1_aa, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p1 = einsum('cbilm,lmdc->bdi', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bdi,dajk->abijk', _p1, t2_aaaa, optimize=True)
    del _p1
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 3, 2, 4)), (0.5, _t.transpose(1, 0, 2, 3, 4)), (-0.5, _t.transpose(1, 0, 3, 2, 4)),))
    _p2 = einsum('bcilm,lmdc->bdi', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p2, I['m113'], optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 3, 2, 4)),))
    _p3 = einsum('cbklm,lmdc->bdk', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p3, t2_aaaa, optimize=True)
    del _p3
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p4 = einsum('bcklm,lmdc->bdk', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdk,adij->abijk', _p4, I['m114'], optimize=True)
    del _p4
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p5 = einsum('cdijk,lmcd->ijklm', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ijklm,ablm->abijk', _p5, t2_aaaa, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _p10 = einsum('ijklm,am->aijkl', _p5, t1_aa, optimize=True)
    del _p5
    _t = einsum('aijkl,bl->abijk', _p10, t1_aa, optimize=True)
    del _p10
    pacc(sigma, ((-0.5, _t),))
    _p6 = einsum('cdijl,lmcd->ijm', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p6, t2_aaaa, optimize=True)
    del _p6
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    _p7 = einsum('cdijl,mlcd->ijm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p7, I['m115'], optimize=True)
    del _p7
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p8 = einsum('cdjkl,lmcd->jkm', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('jkm,abim->abijk', _p8, t2_aaaa, optimize=True)
    del _p8
    pacc(sigma, ((-0.5, _t),))
    _p9 = einsum('cdjkl,mlcd->jkm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('jkm,abim->abijk', _p9, I['m116'], optimize=True)
    del _p9
    pacc(sigma, ((1, _t),))
    return sigma


def ipeom_ccsdt_sigma33_abaab(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('abijk,->abijk', r3_abaab, I['m117'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abijl,kl->abijk', r3_abaab, I['m118'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abilk,jl->abijk', r3_abaab, I['m119'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abjlk,il->abijk', r3_abaab, I['m120'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbijk,ac->abijk', r3_abaab, I['m121'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acijk,bc->abijk', r3_abaab, I['m122'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abilm,jklm->abijk', r3_abaab, I['m123'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _t = einsum('ablmk,ijlm->abijk', r3_abaab, I['m124'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbijl,ackl->abijk', r3_abaab, I['m125'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('caijl,bckl->abijk', r3_aaaaa, I['m126'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acijl,bckl->abijk', r3_abaab, I['m127'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbilk,acjl->abijk', r3_abaab, I['m128'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbikl,acjl->abijk', r3_bbabb, I['m129'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acilk,bcjl->abijk', r3_abaab, I['m130'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbjlk,acil->abijk', r3_abaab, I['m131'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbjkl,acil->abijk', r3_bbabb, I['m132'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('acjlk,bcil->abijk', r3_abaab, I['m133'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cdijk,abcd->abijk', r3_abaab, g_abab[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('cdijk,abcd->abijk', r3_abaab, g_abab[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('abilm,jklm->abijk', r3_abaab, I['m134'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abjlm,iklm->abijk', r3_abaab, I['m135'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p0 = einsum('cdijk,alcd->aijkl', r3_abaab, g_abab[v, o, v, v], optimize=True)
    _t = einsum('aijkl,bl->abijk', _p0, I['m136'], optimize=True)
    del _p0
    pacc(sigma, ((1, _t),))
    _p1 = einsum('cdijk,lbcd->bijkl', r3_abaab, g_abab[o, v, v, v], optimize=True)
    _t = einsum('bijkl,al->abijk', _p1, I['m137'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t),))
    _p2 = einsum('cbilm,lmcd->bdi', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p2, I['m138'], optimize=True)
    del _p2
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p3 = einsum('cbilm,lmdc->bdi', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 3, 2, 4)),))
    _p4 = einsum('cailm,lmdc->adi', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('adi,dbjk->abijk', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(0, 1, 3, 2, 4)),))
    _p5 = einsum('acilm,lmdc->adi', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('adi,bdjk->abijk', _p5, I['m139'], optimize=True)
    del _p5
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 3, 2, 4)),))
    _p6 = einsum('cblmk,mldc->bdk', r3_abaab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p6, t2_aaaa, optimize=True)
    del _p6
    pacc(sigma, ((0.5, _t),))
    _p7 = einsum('cblkm,lmdc->bdk', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p7, t2_aaaa, optimize=True)
    del _p7
    pacc(sigma, ((0.5, _t),))
    _p8 = einsum('cblmk,lmdc->bdk', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p8, t2_aaaa, optimize=True)
    del _p8
    pacc(sigma, ((-0.5, _t),))
    _p9 = einsum('cdijk,lmcd->ijklm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ijklm,ablm->abijk', _p9, I['m140'], optimize=True)
    pacc(sigma, ((1, _t),))
    _p16 = einsum('ijklm,al->aijkm', _p9, t1_aa, optimize=True)
    del _p9
    _t = einsum('aijkm,bm->abijk', _p16, I['m141'], optimize=True)
    del _p16
    pacc(sigma, ((1, _t),))
    _p10 = einsum('cdijl,lmcd->ijm', r3_aaaaa, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('ijm,abmk->abijk', _p10, t2_abab, optimize=True)
    del _p10
    pacc(sigma, ((0.5, _t),))
    _p11 = einsum('cdijl,mlcd->ijm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p11, I['m142'], optimize=True)
    del _p11
    pacc(sigma, ((1, _t),))
    _p12 = einsum('cdilk,lmcd->ikm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p12, I['m143'], optimize=True)
    del _p12
    pacc(sigma, ((1, _t),))
    _p13 = einsum('cdikl,lmcd->ikm', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ikm,abjm->abijk', _p13, t2_abab, optimize=True)
    del _p13
    pacc(sigma, ((0.5, _t),))
    _p14 = einsum('cdjlk,lmcd->jkm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('jkm,abim->abijk', _p14, I['m144'], optimize=True)
    del _p14
    pacc(sigma, ((1, _t),))
    _p15 = einsum('cdjkl,lmcd->jkm', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('jkm,abim->abijk', _p15, t2_abab, optimize=True)
    del _p15
    pacc(sigma, ((-0.5, _t),))
    return sigma


def ipeom_ccsdt_sigma33_bbabb(r3_aaaaa, r3_abaab, r3_bbabb, t1_aa, t1_bb, t2_aaaa, t2_abab, t2_bbbb, t3_aaaaaa, t3_aabaab, t3_abbabb, t3_bbbbbb, f_aa, f_bb, g_aaaa, g_abab, g_bbbb, o, v, I):
    nv, no = t1_aa.shape
    sigma = np.zeros((nv,nv,no,no,no))
    _t = einsum('abijk,->abijk', r3_bbabb, I['m145'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abijl,kl->abijk', r3_bbabb, I['m146'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ablkj,il->abijk', r3_bbabb, I['m147'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbijk,ac->abijk', r3_bbabb, I['m148'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('abilm,jklm->abijk', r3_bbabb, I['m149'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('abljm,iklm->abijk', r3_bbabb, I['m150'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ablmj,iklm->abijk', r3_bbabb, I['m151'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ablkm,ijlm->abijk', r3_bbabb, I['m152'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('ablmk,ijlm->abijk', r3_bbabb, I['m153'], optimize=True)
    pacc(sigma, ((1, _t),))
    _t = einsum('cbilj,ackl->abijk', r3_abaab, I['m154'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('cbijl,ackl->abijk', r3_bbabb, I['m155'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)), (-1, _t.transpose(1, 0, 2, 3, 4)), (1, _t.transpose(1, 0, 2, 4, 3)),))
    _t = einsum('cblkj,acil->abijk', r3_bbabb, I['m156'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _t = einsum('cdijk,abcd->abijk', r3_bbabb, g_bbbb[v, v, v, v], optimize=True)
    pacc(sigma, ((0.5, _t),))
    _t = einsum('abljm,iklm->abijk', r3_bbabb, I['m157'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _t = einsum('ablmj,iklm->abijk', r3_bbabb, I['m158'], optimize=True)
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p0 = einsum('cdijk,lacd->aijkl', r3_bbabb, g_bbbb[o, v, v, v], optimize=True)
    _t = einsum('aijkl,bl->abijk', _p0, t1_bb, optimize=True)
    del _p0
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p1 = einsum('cbilm,lmcd->bdi', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdi,adjk->abijk', _p1, I['m159'], optimize=True)
    del _p1
    pacc(sigma, ((1, _t), (-1, _t.transpose(1, 0, 2, 3, 4)),))
    _p2 = einsum('cbilm,lmdc->bdi', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('bdi,dajk->abijk', _p2, t2_bbbb, optimize=True)
    del _p2
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p3 = einsum('cblmj,mldc->bdj', r3_abaab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bdj,daik->abijk', _p3, t2_abab, optimize=True)
    del _p3
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p4 = einsum('cbljm,lmdc->bdj', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdj,daik->abijk', _p4, t2_abab, optimize=True)
    del _p4
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p5 = einsum('cblmj,lmdc->bdj', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdj,daik->abijk', _p5, t2_abab, optimize=True)
    del _p5
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p6 = einsum('cblmk,mldc->bdk', r3_abaab, g_aaaa[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p6, t2_abab, optimize=True)
    del _p6
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p7 = einsum('cblkm,lmdc->bdk', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p7, t2_abab, optimize=True)
    del _p7
    pacc(sigma, ((0.5, _t), (-0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p8 = einsum('cblmk,lmdc->bdk', r3_bbabb, g_abab[o, o, v, v], optimize=True)
    _t = einsum('bdk,daij->abijk', _p8, t2_abab, optimize=True)
    del _p8
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(1, 0, 2, 3, 4)),))
    _p9 = einsum('cdijk,lmcd->ijklm', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ijklm,ablm->abijk', _p9, t2_bbbb, optimize=True)
    pacc(sigma, ((0.25, _t),))
    _p12 = einsum('ijklm,am->aijkl', _p9, t1_bb, optimize=True)
    del _p9
    _t = einsum('aijkl,bl->abijk', _p12, t1_bb, optimize=True)
    del _p12
    pacc(sigma, ((-0.5, _t),))
    _p10 = einsum('cdilj,lmcd->ijm', r3_abaab, g_abab[o, o, v, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p10, I['m160'], optimize=True)
    del _p10
    pacc(sigma, ((1, _t), (-1, _t.transpose(0, 1, 2, 4, 3)),))
    _p11 = einsum('cdijl,lmcd->ijm', r3_bbabb, g_bbbb[o, o, v, v], optimize=True)
    _t = einsum('ijm,abkm->abijk', _p11, t2_bbbb, optimize=True)
    del _p11
    pacc(sigma, ((-0.5, _t), (0.5, _t.transpose(0, 1, 2, 4, 3)),))
    return sigma

