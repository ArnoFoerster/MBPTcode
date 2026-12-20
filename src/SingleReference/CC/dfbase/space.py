"""The orbital space of the density-fitted EE-CC3 family (CC2, CCSD, CC3, multilevel CC3): what every model of
the family evaluates on, and nothing it solves.

A DFSpace holds one set of DF factors B[Q,p,q] in the MO basis with its core Hamiltonian and orbital energies, one
spin of the excited states (parity s = +1 singlet, -1 triplet: r1_bb = s r1_aa, r2_bbbb = s r2_aaaa,
r2_abab(a,b,i,j) = s r2_abab(b,a,j,i)), the term-list evaluator (dfbase/hamiltonian.py), the device placement of the
term lists, the CC2 kernel and the triples passes, and the current ground-state amplitudes (T1, T2, their
T1-dressed Hamiltonian H^ and the T3 cache). On it:

  - the term lists (evaluate) and the energy;
  - the RI-CC2 kernel of the current amplitudes (cc2_kernel, cc2/kernel.py);
  - the RI-CCSD kernel of the current amplitudes (ccsd.kernel, ccsd/kernel.py): the CCSD ground-state residual
    (ground_rows) and the CCSD-form singles and doubles rows of the Jacobian (right_sd, left_sd, sd_rows);
  - the batched triples pass (triples_pass, cc3.triples.TriplesPass) and the triples-correction kernel
    (correction_kernel);
  - packed singles + doubles vectors (pack, unpack, packed_diagonal) and <L|X> (dot).

Every method that takes a parity `s` uses the space's own spin when s is None: the closed-shell ground state is
singlet-coupled whatever the spin of the excited states, so its solvers ask for s = +1 on a space of either spin.
The models (cc2.model, ccsd.model, cc3.model, mlcc.multilevel) solve ground states and roots on a space; the
driver (drivers.ee.excitation_energies) holds one space per spin.

This folder imports no model folder: the kernels and term lists are the models', and they hand them to the space as
the class attributes of a subclass (TERMS, CC2_KERNEL, CCSD_KERNEL, TRIPLES_PASS, TRIPLES_CORRECTION, T3_CACHE;
cc3.space.EESpace sets all of them, and the spaces of the family are made from it).
"""
import contextvars
import threading
import time

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DF_CC_BLOCK_ELEMENTS, EE_CC3_CCSD_DEVICE_FRACTION,
                                         EE_CC3_T3_HOST_RESERVE_GB)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.memory import host_free_gb
from src.Base.utils.parallel.mpi_grid import current_comm
from src.SingleReference.CC.dfbase.device import (DeviceWatch, array_module, cc2_placement, ccsd_device_bytes,
                                                  device_sharing, free_bytes,
                                                  module_of, on_device, release_pool, t3_cache_budget_gb, to_host)
from src.SingleReference.CC.dfbase.hamiltonian import TermEvaluator, bare, differentiated, dressed, fock
from src.SingleReference.CC.dfbase.packing import SPIN_PARITY, BlockPacker, PairParityPacker
from src.Solvers.folded_davidson import model_root


class EECC3NotConverged(RuntimeWarning):
    """An EE-CC3 ground state, root, left/right pairing or corrected frequency stopped short of its tolerance; the
    last iterate is kept and the run goes on."""


class DFSpace:
    """One orbital space and spin of the DF EE-CC3 family from DF factors b (naux, n, n) in the MO basis, core
    Hamiltonian h1 and orbital energies eps (module docstring); the current ground-state amplitudes once
    set_amplitudes gave them. The kernels and term lists come from a subclass (module docstring)."""

    # the merged singles and doubles term lists ({'E', 'GS', 'R', 'L', ...}, ccsd.model.TERMS) and the kernel classes
    TERMS = None
    CC2_KERNEL = None
    CCSD_KERNEL = None
    TRIPLES_PASS = None
    TRIPLES_CORRECTION = None
    T3_CACHE = None

    def __init__(self, h1, b, eps, no, spin='singlet', verbose=False, numerics=None):
        if spin not in SPIN_PARITY:
            raise ValueError(f"spin must be 'singlet' or 'triplet', not {spin!r}")
        self.h1, self.b, self.eps, self.no = h1, b, np.asarray(eps), no
        self.nv = h1.shape[0] - no
        self.numerics = numerics_or_default(numerics)
        self.spin, self.s, self.verbose, self.occ_block = spin, SPIN_PARITY[spin], verbose, self.numerics.cc3.occ_block
        # the device of the triples passes, refused here (before any work) when CuPy or a GPU is missing
        self.device = self.numerics.cc3.device
        self.xp = array_module(self.device)
        # ranks on one device share its memory (the T3 cache budget is split between them)
        self._sharing = 1 if self.xp is np else device_sharing(current_comm())
        # the array module of the CC2 products and of the T1 dressing: the device's unless cc3.cc2_on_device is off
        self.cc2_xp, self._cc2_resident, why = cc2_placement(self.xp, self.b.shape[0], h1.shape[0], no,
                                                             self.numerics.cc3.cc2_on_device, self._sharing)
        if self.xp is not np:
            self.log(why)
        self._cc2_factors = None
        # ladder blocks of |A| nv^3 near DF_CC_BLOCK_ELEMENTS; triples batches sized in cc3.triples
        vir_block = self.numerics.cc3.vir_block or max(1, DF_CC_BLOCK_ELEMENTS // self.nv ** 3)
        self.ev = TermEvaluator(no, self.nv, vir_block, df_direct=True)
        eo, ev = self.eps[:no], self.eps[no:]
        self.d1 = ev[:, None] - eo[None, :]
        # D2 and the spin blocks of T2 are made on first use (a CC2-only space never needs them)
        self._d2, self._t2, self.t2ab = None, None, None
        self.t1, self.hd, self.triples, self.label = None, None, False, None
        self.bare = bare(h1, b, no)
        self._held = {}
        self._fold, self._sd, self._sd_xp = None, None, None
        self._packers = {}
        # SolverStats that count the triples passes (count_passes), none by default
        self.pass_stats = None
        # the reference energy: the energy terms without T2 (those with it vanish at T2 = 0; dropping them leaves the
        # same bits and makes no doubles-sized zeros)
        if self.TERMS is None:
            raise TypeError('DFSpace holds no kernels or term lists of its own: make the space from a subclass that '
                            'hands them (cc3.space.EESpace)')
        self.e_ref = float(self.evaluate({'out': self.TERMS['E']['out'], 'terms': [
            t for t in self.TERMS['E']['terms'] if all(f[0] != 't2' for f in t[1])]}, self.bare, {}))
        # the bare Hamiltonian's device copy (the DF factors, naux n^2) made by that energy is not kept: the next
        # set_amplitudes would drop it, and a space that waits for its amplitudes (the other spin's) holds it till then
        self.drop_device_copies()
        self.watch = DeviceWatch(self.xp)

    @property
    def d2(self):
        """D2 = e_a + e_b - e_i - e_j (a, b, i, j), made on first use."""
        if self._d2 is None:
            self._d2 = self.d1[:, None, :, None] + self.d1[None, :, None, :]
        return self._d2

    @property
    def t2(self):
        """The ground-state doubles as spin blocks {'t2_aaaa', 't2_abab', 't2_bbbb'} of t2ab, made on first use."""
        if self._t2 is None:
            self._t2 = self.t2_blocks(self.t2ab)
        return self._t2

    def share_t2_blocks(self, t2):
        """Take the T2 spin blocks t2 of another space holding the same t2ab object (the same bits; one copy)."""
        if t2 is not None and t2['t2_abab'] is self.t2ab:
            self._t2 = t2

    def release_t2_blocks(self):
        """Drop the T2 spin blocks (the t2 property makes them again, the same bits, when asked)."""
        self._t2 = None

    def log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    # ---- vectors ------------------------------------------------------------------------------------------------
    @staticmethod
    def t2_blocks(t2ab):
        """The spin blocks {'t2_aaaa', 't2_abab', 't2_bbbb'} of closed-shell doubles t2ab."""
        t2aa = t2ab - t2ab.transpose(1, 0, 2, 3)
        return {'t2_aaaa': t2aa, 't2_abab': t2ab, 't2_bbbb': t2aa}

    def right_vectors(self, r1=None, r2=None, s=None):
        """Right blocks {'r1_aa', 'r1_bb', 'r2_aaaa', 'r2_abab', 'r2_bbbb'} of (r1, (r2 aaaa, abab)) at parity s."""
        s, out = self.s if s is None else s, {}
        if r1 is not None:
            out.update(r1_aa=r1, r1_bb=s * r1)
        if r2 is not None:
            out.update(r2_aaaa=r2[0], r2_abab=r2[1], r2_bbbb=s * r2[0])
        return out

    def left_vectors(self, l1=None, l2=None):
        """Left blocks in pdaggerq's (occ.., vir..) storage from (vir.., occ..) arrays."""
        s, out = self.s, {}
        if l1 is not None:
            out.update(l1_aa=l1.T, l1_bb=s * l1.T)
        if l2 is not None:
            aa, ab = l2[0].transpose(2, 3, 0, 1), l2[1].transpose(2, 3, 0, 1)
            out.update(l2_aaaa=aa, l2_abab=ab, l2_bbbb=s * aa)
        return out

    def t2_operand(self):
        """The ground-state T2 under the name of the triples term lists' doubles operand (r2)."""
        return {k.replace('t2', 'r2'): x for k, x in self.t2.items()}

    @staticmethod
    def dot(l, x):
        """<L|X> over the Ms = 0 determinants of (singles, (doubles aaaa, abab)) pairs; either part may be None."""
        out = 0.0
        if l[0] is not None and x[0] is not None:
            out += 2.0 * float(np.vdot(l[0], x[0]))
        if l[1] is not None and x[1] is not None:
            out += 0.5 * float(np.vdot(l[1][0], x[1][0])) + float(np.vdot(l[1][1], x[1][1]))
        return out

    # ---- term lists ---------------------------------------------------------------------------------------------
    def evaluate(self, key, ham, vectors):
        """A term list on (ham, vectors), on the host; on a device the terms run there (DF factors, amplitudes and
        vectors copied in, the result copied back): the ground-state residuals, the CCSD-form rows of the CC3 and
        EOM-CCSD products and their left actions. The amplitudes and the Hamiltonians of the current amplitudes
        stay on the device until the amplitudes change; trial vectors and derivative Hamiltonians are copied per
        evaluation."""
        ham, vectors = self.operands(ham, vectors)
        out = self.ev.evaluate(key, ham, vectors)
        # the evaluator's contiguous vector slices (doubles-sized) are not kept past the evaluation
        self.ev._slices = {}
        return to_host(out)

    def operands(self, ham, vectors):
        """(ham, vectors) where the term lists run (evaluate): as they are on the host; on a device copied there, the
        amplitudes and the Hamiltonians of the current amplitudes once per amplitude set, the rest per call."""
        if self.xp is np:
            return ham, vectors
        held = self._held
        if ham is self.hd or ham is self.bare:
            ham = on_device(ham, self.xp, held)
        else:
            ham = on_device(ham, self.xp)
        return ham, {k: on_device(v, self.xp, held) if k.startswith('t2_') else on_device(v, self.xp)
                     for k, v in vectors.items()}

    def drop_device_copies(self):
        """Drop the device copies of evaluate (the memo self._held) now: a device Hamiltonian's pairs keep the memo they
        were made with, so a new dict would leave the old one's device blocks and host arrays to whoever still holds
        such a Hamiltonian; emptied in place, they go at once."""
        self._held.clear()

    def release_device_state(self):
        """Hand back every device array this space holds (the held operands, the CC2 and CCSD kernels' arrays, the CC2
        factors, the T3 cache) and the pool's unused blocks: they are made again from the amplitudes if the space is
        used again. Between stages (the multilevel stages start without the earlier spaces' arrays)."""
        self.release_roots_state()
        self.t3_cache = None
        release_pool(self.xp)

    def release_roots_state(self):
        """After the space's roots: hand back its device arrays (the held operands, the CC2 and CCSD kernels' arrays,
        the CC2 factors) and its own kind of arrays in the T3 cache it shares with the other spin's space
        (triples.T3Cache.drop: that space's passes read the other kind only), with the pool's unused blocks; the
        amplitudes and the cache stay."""
        self.drop_device_copies()
        self.release_cc2_kernel()
        self._sd, self._cc2_factors = None, None
        if self.t3_cache is not None:
            self.t3_cache.drop(self.spin)
        release_pool(self.xp)

    def cc2_factors(self):
        """(b, bh) for differentiated(): the DF factors and the T1-dressed factors on the CC2 device when they stay there
        across the products (dfbase.device.cc2_placement), made at the first product of an amplitude set; None otherwise
        (differentiated copies them in at each product)."""
        if not self._cc2_resident:
            return None
        if self._cc2_factors is None:
            self._cc2_factors = (self.cc2_xp.asarray(self.b), self.cc2_xp.asarray(self.hd.pairs['abab'][0][0]))
        return self._cc2_factors

    def differentiated(self, r1):
        """[H^, R1] at the current amplitudes on the dressed factors of H^ (the same bits as its own), on the CC2
        device when there is one."""
        return differentiated(self.h1, self.b, self.t1, r1, self.s, bh=self.hd.pairs['abab'][0][0], xp=self.cc2_xp,
                              resident=self.cc2_factors())

    def _t3_host_cache_gb(self):
        """GB of pinned host memory the T3 cache may take (cc3.t3_host_cache_gb, split between the ranks), made at its first
        batch past the device limit: the host memory the job has free then, less what the root solvers of the
        multimodel Davidson will still take (about 6 vectors per outer and 2 per inner space vector of the cc3 section's
        max_space and inner_max_space, at most
        solver_host_gb; a packed vector counted as 2 x 8 B (o^2 nv^2 + o nv), the triplet's size) and
        EE_CC3_T3_HOST_RESERVE_GB; none where that is unknown or not positive. The decision is logged."""
        want = self.numerics.cc3.t3_host_cache_gb / self._sharing
        free = host_free_gb()
        num = self.numerics.cc3
        vectors = 6 * (num.max_space + 2) + 2 * (num.inner_max_space + num.max_space + 2)
        solver = min(vectors * 16.0 * (self.no ** 2 * self.nv ** 2 + self.no * self.nv), num.solver_host_gb * 1e9) / 1e9
        got = 0.0 if free is None else max(0.0, min(want, free - solver - EE_CC3_T3_HOST_RESERVE_GB))
        self.log(f'T3 host cache: {got:.1f} GB of {want:.1f} GB asked (host free {free if free is None else round(free, 1)} GB, '
                 f'root solvers modelled {solver:.1f} GB, reserve {EE_CC3_T3_HOST_RESERVE_GB:.0f} GB)')
        return got

    # ---- ground-state amplitudes --------------------------------------------------------------------------------
    def set_amplitudes(self, t1, t2ab, triples=False, label='given', hd=None):
        """Ground-state amplitudes; hd: their T1-dressed Hamiltonian when the caller has it already (the same bits,
        e.g. another spin's space of the same orbitals). hd holds host arrays, as dressed() returns them on either
        route: the CC2 products on the device (cc3.cc2_on_device) and differentiated() copy what they need to the
        device themselves; an hd holding device arrays is refused."""
        if hd is not None and any(module_of(x) is not np for x in (hd.f['aa'], hd.pairs['abab'][0][0])):
            raise ValueError('set_amplitudes: hd holds device arrays; pass the host T1-dressed Hamiltonian '
                             '(dressed() returns host arrays on the host and on the device route)')
        self.t1, self.t2ab, self.triples, self.label = t1, t2ab, triples, label
        # T3 batches of these amplitudes, reused by every CC3 Jacobian product
        # on a device sized at its first store from the memory free then (t3_cache_budget_gb)
        self.t3_cache = self.T3_CACHE() if self.xp is np else self.T3_CACHE(
            lambda: t3_cache_budget_gb(self.xp, self._sharing), self._t3_host_cache_gb, self.xp)
        self.hd = dressed(self.h1, self.b, t1, self.cc2_xp) if hd is None else hd
        self._t2, self._fold, self._cc2_factors, self._sd, self._sd_xp = None, None, None, None, None
        # device copies of the amplitudes and of the Hamiltonians of these amplitudes (evaluate), dropped with them
        self.drop_device_copies()
        # the previous amplitudes' device arrays (T3 cache, held copies) are gone: their pool blocks go back
        release_pool(self.xp)

    def share_ground_state(self, other):
        """The ground state of another space of the same orbitals: its amplitudes, triples flag, label and T3 cache;
        its T1-dressed Hamiltonian too when both hold the same core Hamiltonian and factors (the same bits)."""
        same = self.h1 is other.h1 and self.b is other.b
        self.set_amplitudes(other.t1, other.t2ab, other.triples, other.label, hd=other.hd if same else None)
        self.t3_cache = other.t3_cache

    def cc2_kernel(self):
        """The RI-CC2 kernel (cc2.kernel.CC2Fold) of the current amplitudes, made once per amplitude set."""
        if self._fold is None:
            self._fold = self.CC2_KERNEL(self.hd, self.eps, self.no, self.s, self.t2ab, xp=self.cc2_xp)
        return self._fold

    def set_cc2_doubles(self, t2ab):
        """The CC2 doubles t2ab of the current T1 (CC2's T2 follows from T1): the T2 spin blocks and the CC2 kernel of
        the previous doubles are dropped."""
        self.t2ab, self._t2, self._fold, self._sd, self._sd_xp = t2ab, None, None, None, None

    def release_cc2_kernel(self):
        """Drop the CC2 kernel's layouts and ground-state intermediates (cc2_kernel makes them again, the same bits)."""
        self._fold = None

    def energy(self):
        """Correlation energy <0|e^{-T} H e^{T}|0> - E_HF."""
        return float(self.evaluate(self.TERMS['E'], self.hd, self.t2)) - self.e_ref

    def ccsd_kernel(self):
        """The RI-CCSD kernel (ccsd.kernel.CCSDKernel) of the current amplitudes, made once per amplitude set (and again
        after release_ccsd_kernel, the same bits), where ccsd_placement puts it."""
        if self._sd is None:
            xp, sharing = self.ccsd_placement()
            self._sd = self.CCSD_KERNEL(self.hd, self.eps, self.no, self.s, self.t2ab, xp=xp, sharing=sharing)
        return self._sd

    def ccsd_placement(self):
        """(array module, ranks sharing its device) of the RI-CCSD kernels of the current amplitudes: the space's device
        when the kernel's arrays fit there (_ccsd_fits_device), else the host; decided once per amplitude set, so a
        kernel made again (or at shifted amplitudes, cc3.corrections.feedback_term) runs where the first one ran."""
        if self._sd_xp is None:
            self._sd_xp = self.xp if self.xp is not np and self._ccsd_fits_device() else np
        return self._sd_xp, self._sharing

    def release_ccsd_kernel(self):
        """Drop the RI-CCSD kernel (its blocks, caches and kept intermediates; ccsd_kernel makes it again, the same
        bits) and hand its device blocks back: a stage that has finished with it (the EOM-CCSD or CC3 roots of the
        space, the expectation values of a triples correction) leaves the device to the triples passes and to the
        other spaces."""
        self._sd = None
        release_pool(self.xp)

    def _ccsd_fits_device(self):
        """True when the RI-CCSD kernel may run on the device: its arrays besides the kept intermediates
        (dfbase.device.ccsd_device_bytes: T2 and its same-spin block, the integral blocks and caches it keeps, the
        temporaries of one product, the dressed factors and their copies, with a margin) below
        EE_CC3_CCSD_DEVICE_FRACTION of what the device can still give now (dfbase.device.free_bytes), split between
        the ranks sharing it; its kept intermediates take what is left of that (dfbase.device.ccsd_keep_bytes). The
        decision is logged."""
        need = ccsd_device_bytes(self.no, self.nv, self.b.shape[0])
        room = EE_CC3_CCSD_DEVICE_FRACTION * free_bytes(self.xp) / self._sharing
        self.log(f'CCSD kernel on the device: {"yes" if need <= room else "no (host)"}, modelled {need / 1e9:.1f} GB '
                 f'against {room / 1e9:.1f} GB')
        return need <= room

    def solver_free_bytes(self, xp):
        """What the device can still give a root solver's device stacks (cc3.model.InnerSpace): its free memory
        (dfbase.device.free_bytes) less the RI-CCSD kernel's modelled arrays of every rank sharing it
        (dfbase.device.ccsd_device_bytes), which its products take again at each call."""
        need = self._sharing * ccsd_device_bytes(self.no, self.nv, self.b.shape[0])
        return max(0.0, free_bytes(xp) - need)

    def ground_rows(self):
        """(r1, r2_abab) of the CCSD ground-state residual at the current amplitudes (no triples)."""
        r1, r2, _ = self.ccsd_kernel().ground()
        return r1, r2

    # ---- triples ------------------------------------------------------------------------------------------------
    def count_passes(self, stats):
        """Count every later triples pass of this space (number and seconds) into stats (cc3.model.SolverStats);
        None stops counting."""
        self.pass_stats = stats

    def triples_pass(self, t3=None, fold=None, cache=None, comm=None):
        """One batched pass over the triples (cc3.triples.TriplesPass.run) of this space. On a device the RI-CCSD
        kernel's kept intermediates go first (ccsd.kernel.CCSDKernel.release_kept; the next product makes them again,
        the same bits): the pass sizes its batches and caches from the memory free when it starts."""
        if self._sd is not None and self._sd.xp is not np:
            self._sd.release_kept()
            release_pool(self.xp)
        self.watch('before a triples pass', self.log, force=True)
        t = time.time()
        out = self._triples_kernel().run(t3=t3, fold=fold, cache=cache, comm=comm)
        if self.pass_stats is not None:
            self.pass_stats.passes += 1
            self.pass_stats.t_pass += time.time() - t
        return out

    def _triples_kernel(self):
        return self.TRIPLES_PASS(self.no, self.nv, self.eps, block=self.occ_block, device=self.device,
                                 doubles=self.numerics.cc3.device_doubles)

    def ground_images(self):
        """The triples pass of the CC3 ground-state residual: the T3 images {'res': {'aa', 'abab'}} at the current
        amplitudes."""
        return self.triples_pass(t3=(self.hd, self.t2_operand(), [('B1', self.hd, 'res'), ('B2', self.hd, 'res')]))

    def correction_kernel(self):
        """The triples-correction kernel of this space (cc3.triples.TriplesCorrection)."""
        return self.TRIPLES_CORRECTION(self.no, self.nv, self.eps, block=self.occ_block,
                                       numerics=self.numerics, device=self.device,
                                       doubles=self.numerics.cc3.device_doubles)

    def rows_and_pass(self, rows, **job):
        """(rows(), triples_pass(**job)): on the CPU one after the other; on a device the pass runs in a worker
        thread while this thread makes the host rows, so the device is not idle during them (the two share no
        array and neither is changed by the other: the same bits as one after the other). Rows made on the device
        (the RI-CCSD kernel placed there, ccsd_placement) come first and the pass after them: the pass sizes its
        batches and caches from the memory free when it starts, which the rows' temporaries would take."""
        if self.xp is np or self.ccsd_placement()[0] is not np:
            return rows(), self.triples_pass(**job)
        return concurrently(rows, lambda comm: self.triples_pass(comm=comm, **job))

    def triples_row_mask(self, y2):
        """The triples images of the doubles rows as the model keeps them: all of them (mlcc.multilevel's space keeps
        those on its CCSD doubles)."""
        return y2

    # ---- CCSD-form rows -----------------------------------------------------------------------------------------
    def rows(self, kind, keys, ham, vectors):
        return [self.evaluate(self.TERMS[kind][k], ham, vectors) for k in keys]

    def right_sd(self, r1, r2):
        """CCSD-form rows 1, 2 of the CC3 Jacobian (without T3) at the current amplitudes on (r1, r2), from the RI-CCSD
        kernel; a singlet's r2 is singlet-coupled, r2_aaaa = r2_abab - r2_abab^(ab), as unpack gives it."""
        return self.ccsd_kernel().right(r1, r2)

    def left_sd(self, l1, l2):
        """Left action of the same rows: columns (singles, (doubles aaaa, abab)) of L A, from the RI-CCSD kernel."""
        return self.ccsd_kernel().left(l1, l2)

    def sd_rows(self, r1, r2, s=None):
        """right_sd at parity s without the same-spin doubles rows of a singlet, which its packed vectors do not keep
        (y2[0] is None then)."""
        s = self.s if s is None else s
        y1, y2 = self.ccsd_kernel().right(r1, r2, s)
        return y1, [None if s > 0 else y2[0], y2[1]]

    # ---- packed singles + doubles -------------------------------------------------------------------------------
    def _sd_packers(self, s):
        if s not in self._packers:
            self._packers[s] = [BlockPacker('vo', (), self.no, self.nv),
                                BlockPacker('vvoo', ((0, 1), (2, 3)), self.no, self.nv),
                                PairParityPacker(self.no, self.nv, s)]
        return self._packers[s]

    def pack(self, r1, r2, s=None):
        """Packed singles + doubles (one element per determinant pair), projected on antisymmetry and parity s; a
        singlet keeps only its opposite-spin doubles (r2_aaaa = r2_abab - r2_abab(b,a,i,j) follows)."""
        s = self.s if s is None else s
        p1, paa, pab = self._sd_packers(s)
        ab = pab.pack_symmetrized(r2[1])
        if s > 0:
            return np.concatenate([p1.pack(r1), ab])
        aa = r2[0] - r2[0].transpose(1, 0, 2, 3)
        aa = 0.5 * (aa - aa.transpose(0, 1, 3, 2))
        return np.concatenate([p1.pack(r1), paa.pack(0.5 * aa), ab])

    def unpack(self, x, s=None):
        """(r1, [r2 aaaa, r2 abab]) of a packed vector of parity s."""
        s = self.s if s is None else s
        p1, paa, pab = self._sd_packers(s)
        n1 = p1.size
        if s > 0:
            ab = pab.unpack(x[n1:])
            return p1.unpack(x[:n1]), [ab - ab.transpose(1, 0, 2, 3), ab]
        naa = paa.size
        return p1.unpack(x[:n1]), [paa.unpack(x[n1:n1 + naa]), pab.unpack(x[n1 + naa:])]

    def packed_diagonal(self, s=None):
        """The orbital-energy differences of the packed singles + doubles of parity s."""
        s = self.s if s is None else s
        p1, paa, pab = self._sd_packers(s)
        eo, ev = self.eps[:self.no], self.eps[self.no:]
        return np.concatenate([p.diagonal(eo, ev) for p in ((p1, pab) if s > 0 else (p1, paa, pab))])

    def model_root(self, images, wc, x0, diag, avoid, res_tol):
        """(w, x) of one root of the model images (Solvers.folded_davidson.model_root) on this space's packed
        vectors, its subspace past the host budget in the cc3 section's diis_dir; a root left above res_tol is
        flagged (ee_cc3_root_not_converged, the spin named) and kept."""
        w, x, res = model_root(images, wc, x0, diag, avoid, res_tol, self.numerics.cc3.diis_dir, self.numerics)
        if res >= res_tol:
            flag('ee_cc3_root_not_converged', f'{self.spin} Davidson for the root at {w:.10f} not converged in '
                 f'{self.numerics.cc3.max_cycle} cycles (residual {res:.2e}); the last Ritz vector is kept', EECC3NotConverged)
        return w, x


def core_hamiltonian(eps, b, no):
    """Bare one-body h = diag(eps) - G[b]: its DF Fock matrix is the canonical diag(eps) exactly (RI-CC2 convention)."""
    return np.diag(eps) - fock(np.zeros((len(eps),) * 2), [(b, b)], no)


def concurrently(host, device):
    """(host(), device(comm)) with device(comm) in a worker thread and host() in this one; comm: this thread's
    communicator (the worker has none of its own), and the worker runs in a copy of this thread's context (its
    numerical flags reach the same collecting block). An exception of either is raised here after both ended."""
    comm, ctx, box = current_comm(), contextvars.copy_context(), {}

    def work():
        try:
            box['value'] = ctx.run(device, comm)
        except BaseException as exc:          # noqa: BLE001 -- raised again in the calling thread
            box['error'] = exc
    worker = threading.Thread(target=work, name='cc3-device-pass')
    worker.start()
    try:
        out = host()
    finally:
        worker.join()
    if 'error' in box:
        raise box['error']
    return out, box['value']
