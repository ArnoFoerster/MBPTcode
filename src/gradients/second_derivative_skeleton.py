"""Second-derivative skeletons: AO densities held fixed, the integrals
differentiated twice. The Hessian's counterpart of `one_electron_skeleton`
and `grad_engine.two_electron_skeleton`.

For a fixed one-electron density gamma, energy-weighted density M and
two-particle density G (all AO),

    E2[A, B, x, y] = sum gamma_ab d2h_ab + sum M_ab d2S_ab
                   + sum G_abcd d2(ab|cd)        (d2 = d/dR_Ax d/dR_By)

in pyscf's layout (natm, natm, 3, 3). Each nuclear derivative is minus the
electronic gradient of the AOs on that atom, so two of them are the product
of two electronic gradients: with G symmetrized over the eight permutations
of (ab|cd),

    sum G d2(ab|cd) = 4 delta_AB sum_{a on A} (grad grad a b|cd) G
                    + 4 sum_{a on A, b on B} (grad a grad b|cd) G
                    + 8 sum_{a on A, c on B} (grad a b|grad c d) G

(pyscf's int2e_ipip1, int2e_ipvip1 and int2e_ip1ip2). The overlap carries the
same structure with int1e_ipipovlp and int1e_ipovlpip; the one-electron
Hamiltonian, whose nuclear attraction moves with the nuclei as well, is
pyscf's own second-derivative generator.

This is the four-index route: one int2e block of (9, nao_A, nao^3) per atom.
"""
import numpy as np
from pyscf import hessian as _pyscf_hessian  # registers mf.Hessian()


def symmetrize_eight(G):
    """G averaged over the eight permutations (ab|cd) is invariant under."""
    g = G + G.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    return 0.125 * (g + g.transpose(2, 3, 0, 1))


def one_electron_second(mol, mf, gamma_ao, M_ao):
    """(natm, natm, 3, 3): sum gamma d2h + sum M d2S, gamma and M symmetric."""
    natm, nao = mol.natm, mol.nao
    hgen = mf.Hessian().hcore_generator(mol)
    s_aa = mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)
    s_ab = mol.intor('int1e_ipovlpip', comp=9).reshape(3, 3, nao, nao)
    sl = mol.aoslice_by_atom()
    out = np.zeros((natm, natm, 3, 3))
    for a in range(natm):
        p0, p1 = sl[a, 2:]
        out[a, a] += 2.0 * np.einsum('xypq,pq->xy', s_aa[:, :, p0:p1],
                                     M_ao[p0:p1])
        for b in range(natm):
            q0, q1 = sl[b, 2:]
            out[a, b] += 2.0 * np.einsum('xypq,pq->xy',
                                         s_ab[:, :, p0:p1, q0:q1],
                                         M_ao[p0:p1, q0:q1])
            out[a, b] += np.einsum('xypq,pq->xy', hgen(a, b), gamma_ao)
    return out


def two_electron_second(mol, G_ao):
    """(natm, natm, 3, 3): sum G_abcd d2(ab|cd)/dR_Ax dR_By (module docstring)."""
    natm, nao, nbas = mol.natm, mol.nao, mol.nbas
    G = symmetrize_eight(np.asarray(G_ao, float))
    sl = mol.aoslice_by_atom()
    atom_of_ao = np.zeros(nao, dtype=int)
    for a in range(natm):
        atom_of_ao[sl[a, 2]:sl[a, 3]] = a
    out = np.zeros((natm, natm, 3, 3))

    def per_atom(t):
        """(3, 3, nao) -> (natm, 3, 3), summing the AOs of each atom."""
        r = np.zeros((natm, 3, 3))
        np.add.at(r, atom_of_ao, t.transpose(2, 0, 1))
        return r

    for a in range(natm):
        sh0, sh1, p0, p1 = sl[a]
        shls = (sh0, sh1, 0, nbas, 0, nbas, 0, nbas)
        Ga = G[p0:p1]
        n = p1 - p0

        def block(name):
            return mol.intor(name, comp=9, shls_slice=shls).reshape(
                3, 3, n, nao, nao, nao)

        out[a, a] += 4.0 * np.einsum('xyabcd,abcd->xy', block('int2e_ipip1'),
                                     Ga, optimize=True)
        out[a] += 4.0 * per_atom(np.einsum('xyabcd,abcd->xyb',
                                           block('int2e_ipvip1'), Ga,
                                           optimize=True))
        out[a] += 8.0 * per_atom(np.einsum('xyabcd,abcd->xyc',
                                           block('int2e_ip1ip2'), Ga,
                                           optimize=True))
    return out
