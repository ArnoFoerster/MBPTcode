# GENERATED CODE -- do not edit by hand.
# Produced by src/CodeGeneration/generate_eom_ccsdt.py.
# Version: 1 (the emission format of the singles-doubles density functions).
# Inputs: pdaggerq terms of <(1+Lambda)|e^-T e1(p,q) e^T|R>, <L|e^-T e1(p,q) e^T|0> and
# <(1+Lambda)|e^-T e1(p,q) e^T|0>, every term that holds a triples array dropped.
# Arguments: the amplitudes, kd, the o and v slices, then the einsum and the accumulator to use.
import numpy as np


def rho_oo(lam1, lam2, r1, r2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, no))
    _tmp0 = einsum('mn,ai,ia->mn', kd[o, o], r1, lam1, optimize=True)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('am,na->mn', r1, lam1, optimize=True)
    pacc(rho, ((-1, _tmp1),))
    _tmp2 = einsum('mn,abji,jiab->mn', kd[o, o], r2, lam2, optimize=True)
    pacc(rho, ((0.25, _tmp2),))
    _tmp3 = einsum('abim,inab->mn', r2, lam2, optimize=True)
    pacc(rho, ((-0.5, _tmp3),))
    _tmp4 = einsum('bi,am,inab->mn', r1, t1, lam2, optimize=True)
    pacc(rho, ((1, _tmp4),))
    return rho


def rho_vv(lam1, lam2, r1, r2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, nv))
    _tmp0 = einsum('fi,ie->ef', r1, lam1, optimize=True)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('faji,jiea->ef', r2, lam2, optimize=True)
    pacc(rho, ((0.5, _tmp1),))
    _tmp2 = einsum('aj,fi,jiea->ef', r1, t1, lam2, optimize=True)
    pacc(rho, ((-1, _tmp2),))
    return rho


def rho_ov(lam1, lam2, r1, r2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, nv))
    _tmp0 = einsum('em->me', r1)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('eaim,ia->me', r2, lam1, optimize=True)
    pacc(rho, ((-1, _tmp1),))
    _tmp2 = einsum('ia,ai,em->me', lam1, r1, t1, optimize=True)
    pacc(rho, ((1, _tmp2),))
    _tmp3 = einsum('ia,am,ei->me', lam1, r1, t1, optimize=True)
    pacc(rho, ((-1, _tmp3),))
    _tmp4 = einsum('ia,ei,am->me', lam1, r1, t1, optimize=True)
    pacc(rho, ((-1, _tmp4),))
    _tmp5 = einsum('abji,em,jiab->me', r2, t1, lam2, optimize=True)
    pacc(rho, ((0.25, _tmp5),))
    _tmp6 = einsum('ei,jiab,abjm->me', t1, lam2, r2, optimize=True)
    pacc(rho, ((-0.5, _tmp6),))
    _tmp7 = einsum('ebji,am,jiab->me', r2, t1, lam2, optimize=True)
    pacc(rho, ((-0.5, _tmp7),))
    _tmp8 = einsum('eaim,jiab,bj->me', t2, lam2, r1, optimize=True)
    pacc(rho, ((1, _tmp8),))
    _tmp9 = einsum('bm,eaij,ijab->me', r1, t2, lam2, optimize=True)
    pacc(rho, ((0.5, _tmp9),))
    _tmp10 = einsum('ej,baim,jiba->me', r1, t2, lam2, optimize=True)
    pacc(rho, ((0.5, _tmp10),))
    _tmp11 = einsum('jiab,bj,am,ei->me', lam2, r1, t1, t1, optimize=True)
    pacc(rho, ((1, _tmp11),))
    return rho


def rho_vo(lam1, lam2, r1, r2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, no))
    _tmp0 = einsum('ai,imea->em', r1, lam2, optimize=True)
    pacc(rho, ((-1, _tmp0),))
    return rho


def rho_star_oo(l1, l2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, no))
    _tmp0 = einsum('am,na->mn', t1, l1, optimize=True)
    pacc(rho, ((-1, _tmp0),))
    _tmp1 = einsum('baim,inba->mn', t2, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp1),))
    return rho


def rho_star_vv(l1, l2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, nv))
    _tmp0 = einsum('fi,ie->ef', t1, l1, optimize=True)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('faij,ijea->ef', t2, l2, optimize=True)
    pacc(rho, ((0.5, _tmp1),))
    return rho


def rho_star_ov(l1, l2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, nv))
    _tmp0 = einsum('eaim,ia->me', t2, l1, optimize=True)
    pacc(rho, ((-1, _tmp0),))
    _tmp1 = einsum('baim,ej,ijba->me', t2, t1, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp1),))
    _tmp2 = einsum('eaij,bm,ijba->me', t2, t1, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp2),))
    _tmp3 = einsum('am,ei,ia->me', t1, t1, l1, optimize=True)
    pacc(rho, ((-1, _tmp3),))
    return rho


def rho_star_vo(l1, l2, t1, t2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, no))
    _tmp0 = einsum('me->em', l1)
    pacc(rho, ((1, _tmp0),))
    return rho


def d1_oo(t1, t2, l1, l2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, no))
    _tmp0 = einsum('mn->mn', kd[o, o])
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('am,na->mn', t1, l1, optimize=True)
    pacc(rho, ((-1, _tmp1),))
    _tmp2 = einsum('baim,inba->mn', t2, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp2),))
    return rho


def d1_vv(t1, t2, l1, l2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, nv))
    _tmp0 = einsum('fi,ie->ef', t1, l1, optimize=True)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('faij,ijea->ef', t2, l2, optimize=True)
    pacc(rho, ((0.5, _tmp1),))
    return rho


def d1_ov(t1, t2, l1, l2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((no, nv))
    _tmp0 = einsum('em->me', t1)
    pacc(rho, ((1, _tmp0),))
    _tmp1 = einsum('eaim,ia->me', t2, l1, optimize=True)
    pacc(rho, ((-1, _tmp1),))
    _tmp2 = einsum('baim,ej,ijba->me', t2, t1, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp2),))
    _tmp3 = einsum('eaij,bm,ijba->me', t2, t1, l2, optimize=True)
    pacc(rho, ((-0.5, _tmp3),))
    _tmp4 = einsum('am,ei,ia->me', t1, t1, l1, optimize=True)
    pacc(rho, ((-1, _tmp4),))
    return rho


def d1_vo(t1, t2, l1, l2, kd, o, v, einsum, pacc):
    nv, no = t1.shape
    rho = np.zeros((nv, no))
    _tmp0 = einsum('me->em', l1)
    pacc(rho, ((1, _tmp0),))
    return rho

