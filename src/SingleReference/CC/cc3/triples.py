"""Batched CC3 triples on a density-fitted Hamiltonian: no triples array outlives one occupied batch.

Every block of the closed-shell CC3 Jacobian (and ground state) that touches the triples has the form
<bra| [H', X] |0> with H' the T1-dressed H^, its R1 derivative [H^, R1], or the bare H, and X a doubles or triples
operator. They differ only in their integrals: the term lists of cc3/generated/ee_cc3_triples_terms.py (bare f and
v) evaluated on the integrals of H' (dfbase/hamiltonian.py) give
    W  = <mu_3| [H', X2] |0>,   B1 = <mu_1| [H', X3] |0>,   B2 = <mu_2| [H', X3] |0>,
    L1 = <L1| [H', tau_3] |0>,  L2 = <L2| [H', tau_3] |0>.
The kernels here are the spin-adapted forms of these blocks (SingletTriples, TripletTriples); the term lists themselves,
on whole occupied batches and on single triples, are the reference in tests/cc3_reference_triples.py that
test_cc3_kernels compares them with. Only unique triples are built (I <= J <= K for aaaaaa, I <= J for aabaab, as
occupied indices): a triples array is antisymmetric in its same-spin occupied indices, so the other triples are signed
transposes and v u / (w - D) takes the same values on them (weight = number of distinct permutations).
MPI: the unique triples are dealt round-robin over the ranks; each rank holds the DF factors and the doubles. The
per-triple moment vectors are summed in triple order (the same bits at every rank count), the T3 doubles image by an
all-reduce.

Triples correction (TriplesCorrection): u = A_T,SD R and v = L A_SD,T per triple, accumulated into the moments
    m_n = sum_mu g_mu v_mu u_mu / (w0 - D_mu)^(n+1),   f(w) = sum_mu g v u / (w - D) = sum_n (-1)^n (w - w0)^n m_n,
g_mu the determinants per stored element (2/36 for aaaaaa, 2/4 for aabaab, the 2 for the spin-flip partner). With a
ground-state T3 = -<mu_3|[H^, T2]|0> / D3 (noniterative CC3 triples of given T1, T2), the same loop also adds its
doubles image <mu_2|[[H^, R1], T3]|0>, the only T3 term of A_SD,SD R.

Singlet-coupled passes (TriplesPass with every Hamiltonian and the fold of spin parity +1: the CC3 ground state, the
singlet Jacobian) use SingletTriples: the spin-adapted closed-shell triples t^{abc}_{ijk}, one v^3 array per
i >= j >= k, every term a GEMM over virtual (or one occupied) index (Paul, Myhre, Koch, JCTC 17, 117 (2021)). The
triplet fold (parity -1, the triplet Jacobian) and the triplet triples correction use TripletTriples: the same unique
triples, their aabaab blocks in pair form and their aaaaaa block from them, one back-contraction GEMM per ordering and
doubles spin block, the T3 term of a triplet pass from the singlet T3 through intermediates. A pass or correction the
two do not cover is refused.
"""
from itertools import permutations

import numpy as np

from src.Base.numerics.constants import (CC3_TRIPLES_DENSITY_CHUNK, DF_CC_INTEGRAL_CACHE_GB,
                                         DF_CC_THREADED_ELEMENTS, EE_CC3_IMAGE_DOUBLES_COUNT, EE_CC3_PAIRED_DOUBLES,
                                         EE_CC3_PAIRED_EXTRA_GB, EE_CC3_T3_CACHE_GB,
                                         EE_CC3_T3_HOST_RESERVE_GB, EE_CC3_TRIPLES_ACC_FREE_FRACTION,
                                         EE_CC3_TRIPLES_ACC_WINDOW, EE_CC3_TRIPLES_BATCH,
                                         EE_CC3_TRIPLES_BATCH_FREE_FRACTION)
from src.Base.numerics.numerics import numerics_or_default
from src.Base.utils.parallel.memory import host_free_gb
from src.Base.utils.parallel.mpi_grid import current_comm, grid_comm, ordered_sum, partition, reduce_sum
from src.SingleReference.CC.dfbase.device import (HostDoubles, HostPairs, SliceCache, array_module, free_bytes,
                                                  host_doubles, host_layout, module_of, on_device, release_pinned,
                                                  release_pool, to_host)
from src.SingleReference.CC.cc3.triples_kernels import (add_sum, antisymmetrized_product, combined_powers,
                                                           contravariant_powers, contravariant_powers_batched,
                                                           difference_add, difference_sum, gemm_batched, is_cupy,
                                                           scatter_add)
from src.SingleReference.CC.dfbase.hamiltonian import (DFHamiltonian, accumulate, assemble, contiguous, index_blocks,
                                                       product, reciprocal, threaded)

# determinants per stored element of a full triples block, times 2 for the spin-flip partner block
TRIPLE_WEIGHT = {'aaaaaa': 2.0 / 36.0, 'aabaab': 2.0 / 4.0}
# the six simultaneous permutations of the pairs (a,i), (b,j), (c,k) and their inverses
PAIR_PERMUTATIONS = [(p, tuple(int(x) for x in np.argsort(p))) for p in permutations(range(3))]
# integral slices per occupied index of the unique-triple kernels: (bd|ck) and (db|kc) of up to two Hamiltonians
# each, and in a paired singlet + triplet correction one more (the triplet derivative's (B^|dB) slices)
SINGLET_SLICES = 5
# the cyclic permutations of three virtual axes
CYCLIC = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


class TriplesCorrection:
    """Batched triples part of the CCSDR(3)-type correction (moments in w) and the T3 image in the doubles."""

    def __init__(self, no, nv, eps, block=None, numerics=None, device='cpu', doubles='auto'):
        # the Taylor moments of the fold in a correction: the cc3 section's triples_moments
        self.no, self.nv, self.nmom, self.block = no, nv, numerics_or_default(numerics).cc3.triples_moments, block
        self.xp = array_module(device)
        # the doubles of a device pass in host memory (cc3.device_doubles; HostDoubles layouts and a SliceCache)
        self.host_doubles = host_doubles(doubles, no, nv, self.xp)
        self.eo, self.ev = eps[:no], eps[no:]

    def run(self, right, left, omega0, ground=None, comm=None, singlet=False, release=False, densities=False):
        """Moments m_0..m_{nmom-1} about omega0 of f(w) and, when ground = (H^, T2 vectors, [H^, R1]) is given, the
        doubles image {'aaaa', 'abab'} of the noniterative T3 under [H^, R1].

        right: [(H', doubles vectors)] whose W images sum to u; left: (H^, l1/l2 vectors) for v; singlet: the state
        is a singlet, so its aaaaaa triples follow from the aabaab ones (antisymmetrized). release: the kernels
        set the entries of the list `right` to (H', None) once they hold their own layouts of its doubles, so a
        caller that keeps no other reference frees them for the pass over the triples (the list is changed in
        place). densities (singlet states on the spin-adapted kernel only): a
        third item, the virtual triples densities of SingletTriples.correction ({'ground', 'right', 'left'}, each
        (nv, nv))."""
        # the region's communicator (mpi_grid.distributed); serial without one, and never an MPI probe
        comm = comm if comm is not None else current_comm()
        comm, rank, size = grid_comm(comm) if comm is not None else (None, 0, 1)
        eps = np.concatenate([self.eo, self.ev])
        hams = [h for h, _ in right] + ([ground[0], ground[2]] if ground is not None else [])
        kernel = (SingletTriples if singlet and all(h.parity > 0 for h in hams) else
                  TripletTriples if not singlet and _triplet_correction(right, left, ground) else None)
        if kernel is None:
            raise ValueError('the triples correction runs the spin-adapted singlet and triplet kernels only (spin-free '
                             'Hamiltonians; the right sources of a triplet of parity +1 or triplet derivatives)')
        if release:
            _release_unread(left, ground)
        cache = None
        if self.xp is not np:
            # the pass's inputs on the device once (the doubles stay in host memory with host_doubles);
            # with release the host doubles go as well
            host, (right, left, ground) = right, on_device((list(right), left, ground), self.xp,
                                                           keep_doubles=self.host_doubles)
            if release:
                _release(host)
            cache = SliceCache(self.xp) if self.host_doubles else None
        extra = dict(densities=densities) if kernel is SingletTriples else {}
        return kernel(self.no, self.nv, eps, block=self.block, xp=self.xp, cache=cache).correction(
            right, left, omega0, ground, comm, rank, size, self.nmom, release, **extra)

    def run_pair(self, singlet, triplet, comm=None, release=False, densities=False):
        """run for a singlet and a triplet state at once, singlet = (right, left, omega0, ground) and triplet alike:
        one pass over the unique triples with one set of integral slices, and, when both grounds hold the same H^
        object and equal T2, the ground-state V of each triple built once for both T3 images. Returns ((moments,
        d2) of the singlet, (moments, d2) of the triplet), the same bits as two run calls; states the kernels
        do not cover run as two run calls. release: as in run, for both states' right lists. densities: the
        singlet's result carries its triples densities (run's third item, the same bits as run(..., densities=True)
        of the singlet alone)."""
        sr, sl, sw, sg = singlet
        tr, tl, tw, tg = triplet
        hams = [h for h, _ in sr] + ([sg[0], sg[2]] if sg is not None else [])
        # the pair holds both states' arrays (about EE_CC3_PAIRED_DOUBLES doubles-sized ones more than one state)
        extra_gb = EE_CC3_PAIRED_DOUBLES * 8.0 * self.no ** 2 * self.nv ** 2 / 1e9
        if not (all(h.parity > 0 for h in hams) and _triplet_correction(tr, tl, tg)
                and extra_gb <= EE_CC3_PAIRED_EXTRA_GB):
            return (self.run(sr, sl, sw, sg, comm=comm, singlet=True, release=release, densities=densities),
                    self.run(tr, tl, tw, tg, comm=comm, singlet=False, release=release))
        comm = comm if comm is not None else current_comm()
        comm, rank, size = grid_comm(comm) if comm is not None else (None, 0, 1)
        eps, xp = np.concatenate([self.eo, self.ev]), self.xp
        # decided on the host objects (the device copies keep the sharing: one memo for both states)
        shared = (sg is not None and tg is not None and sg[0] is tg[0]
                  and np.array_equal(sg[1]['r2_abab'], tg[1]['r2_abab']))
        cache = None
        if release:
            _release_unread(sl, sg)
            _release_unread(tl, tg)
        if xp is not np:
            hosts = (sr, tr)
            sr, sl, sg, tr, tl, tg = on_device((list(sr), sl, sg, list(tr), tl, tg), xp,
                                               keep_doubles=self.host_doubles)
            if release:
                for host in hosts:
                    _release(host)
            # one slice cache for both states (their shared ground-state layouts are one HostDoubles pair)
            cache = SliceCache(xp) if self.host_doubles else None
        sk = SingletTriples(self.no, self.nv, eps, block=self.block, xp=xp, cache=cache)
        tk = TripletTriples(self.no, self.nv, eps, block=self.block, xp=xp, cache=cache)
        slices = _Slices(sk.blocks, self.nv)
        memo = {}
        triples = sk.triples()
        ss = sk._correction_setup(sr, sl, sw, sg, self.nmom, memo,
                                  densities=dict(comm=comm, n=len(triples)) if densities else None)
        ts = tk._correction_setup(tr, tl, tw, tg, self.nmom, memo)
        # the setups hold their own layouts: the memo's references to the arrays go, and with release the right
        # sources' doubles too
        memo.clear()
        if release:
            _release(sr)
            _release(tr)
        for index in partition(len(triples), rank, size):
            ijk = triples[index]
            vt3 = sk._v([ss['ground'][:2]], ijk, slices) if shared else None
            sk._correction_triple(ss, index, ijk, slices, vt3)
            tk._correction_triple(ts, index, ijk, slices, vt3)
        # the finishes bring the accumulators to the host: the layouts (host doubles) and slice copies go first
        _drop_layouts(ss, cache)
        _drop_layouts(ts, cache)
        return sk._correction_finish(ss, comm), tk._correction_finish(ts, comm)


def _release_unread(left, ground):
    """With release: the doubles blocks of the left vector and of the ground-state T2 the kernels never read
    (l2_bbbb, a copy s * l2_aaaa; the T2 aaaa and bbbb blocks, the kernels take the abab one) leave the caller's
    dicts (the caller keeps no other reference): one doubles-sized array less per state in host memory, or on the
    device with device doubles."""
    left[1].pop('l2_bbbb', None)
    if ground is not None:
        for name in ('r2_aaaa', 'r2_bbbb'):
            ground[1].pop(name, None)


def _matmul_into(buf, a, b):
    """np.matmul(a, b) of two 2-D operands made in the host work array buf (any C-contiguous array of the product's size)
    and returned with buf's shape: the same GEMM into a work array, so the same bits as the fresh array of np.matmul."""
    np.matmul(a, b, out=buf.reshape(a.shape[0], b.shape[1]))
    return buf


def _work(state, name, like, host=True):
    """The state's work array `name` shaped and typed like `like` (made once, reused by every triple of the run: the
    arrays a triple builds are used up within it); a fresh array where host is False (a device keeps its own)."""
    if not host:
        return np.empty_like(like)
    buf = state.setdefault('scratch', {}).get(name)
    if buf is None or buf.shape != like.shape or buf.dtype != like.dtype:
        buf = state['scratch'][name] = np.empty_like(like)
    return buf


def _drop_layouts(state, cache):
    """After the last triple of a correction: the state's doubles layouts (host or device), left layouts and
    ground-state factors go, with the slice cache's copies and the pinned pool's blocks, so the finish (the
    accumulators on the host and their images) runs beside the rest of the job only; what the finish reads (acc,
    addends, dens, the triplet ground's intermediates and target) stays."""
    for key in ('sources', 'prepared', 'llay', 'scratch'):
        if key in state:
            state[key] = None
    g = state.get('ground')
    if isinstance(g, dict):
        for key in ('layouts', 'factors', 'work'):
            g[key] = None
    elif g is not None:
        state['ground'] = None
    if cache is not None:
        cache.items.clear()
        cache.used = 0
        release_pinned(cache.xp)


def _release(right):
    """Set the entries of a right-sources list to (H', None): the kernels' setups hold their own layouts of the
    doubles (TriplesCorrection.run's release)."""
    right[:] = [(ham, None) for ham, _ in right]


def antisymmetrized(x):
    """aaaaaa block of singlet-coupled triples from their aabaab block (same occupied ranges):
    x_aaa(abc) = 1/2 sum_P sign(P) x_aab(P(abc)) over the permutations of the three virtual indices."""
    y = x - x.transpose(0, 2, 1, 3, 4, 5)
    out = y + y.transpose(1, 2, 0, 3, 4, 5)
    out += y.transpose(2, 0, 1, 3, 4, 5)
    out *= 0.5
    return out


def _signed(x, sign):
    """sign * x, x itself (a view) for sign +1."""
    return x if sign > 0 else -x


def _into(y, c, x):
    """y += c x for a view y: on a device one fused kernel (the bits of the separate scaling and in-place add), else
    numpy's in-place operations as written (y += x, y -= x, y += c * x)."""
    if is_cupy(y):
        accumulate(y, [(c, x)])
    elif c == 1:
        y += x
    elif c == -1:
        y -= x
    else:
        y += c * x


def _sign(p):
    return -1.0 if sum(p[a] > p[b] for a in range(3) for b in range(a + 1, 3)) % 2 else 1.0


class TriplesPass:
    """One pass over the triples batches that adds singles/doubles images (full CC3, batched):

    t3   = (H^, T2 vectors, [(kind, H', key)]): the ground-state T3 = -<mu_3|[H^, T2]|0> / D3 of each batch, contracted
           by the 'B1'/'B2' term lists on H' into out[key] (CC3 residuals: H^; Jacobian T3 term: [H^, R1]);
    fold = ([(H', doubles vectors)], w, s, [(kind, H', key)][, orders]): r3 = sum W(H', X2) / (w - D3) of each batch,
           spin-flip parity s, contracted likewise (the folded triples of A_eff(w)); with orders = m, out[key] is the
           list of the m images of r3_n = sum W / (w - D3)^(n+1), the Taylor coefficients of the fold about w:
           A_SD,T (w' - D3)^-1 A_T,SD = sum_n (w - w')^n A_SD,T (w - D3)^-(n+1) A_T,SD.
    The MPI distribution of the unique triples and the all-reduce are those of TriplesCorrection; singlet-coupled
    triples (T3 always, the fold for s = +1) take their aaaaaa block from the aabaab one.

    space = (ot, vt): the triples confined to the leading ot occupied and vt virtual orbitals (the triples space of
    the multilevel model, mlcc/multilevel.py), every contraction with the doubles, the integrals and the images still
    over all orbitals; the unique triples, their v^3 arrays and the integral slices are those of the space alone, so a
    pass costs about ot^3 vt^3 (v + o) instead of o^3 v^4. Covered by the singlet and triplet kernels (the passes of
    the CC3 ground state and Jacobian); None: every orbital."""

    def __init__(self, no, nv, eps, block=None, device='cpu', doubles='auto', space=None):
        self.no, self.nv, self.eo, self.ev = no, nv, eps[:no], eps[no:]
        self.xp = array_module(device)
        # the doubles of a device pass in host memory (cc3.device_doubles; 'auto' past EE_CC3_IMAGE_DOUBLES_COUNT
        # doubles-sized arrays): HostDoubles layouts read through a SliceCache, and the T3 term without the o v^3
        # intermediates (contracted with r1 per ordering)
        self.host_doubles = host_doubles(doubles, no, nv, self.xp, count=EE_CC3_IMAGE_DOUBLES_COUNT)
        self.singlet = SingletTriples(no, nv, eps, block=block, xp=self.xp, space=space)
        self.block, self.space = block, space

    def run(self, t3=None, fold=None, comm=None, cache=None):
        """cache: a T3Cache of this rank's ground-state T3 batches (fixed amplitudes), filled and reused."""
        comm = comm if comm is not None else current_comm()
        comm, rank, size = grid_comm(comm) if comm is not None else (None, 0, 1)
        kernel = _kernel(t3, fold)
        if kernel is None:
            raise ValueError('the triples pass runs the spin-adapted singlet and triplet kernels only (every '
                             'Hamiltonian of parity +1, or a triplet fold of spin-free Hamiltonians)')
        if self.xp is not np:
            # the blocks CuPy's pool keeps but no array uses go back to the device first: the pool's high-water mark
            # climbs over the outer iterations (stacks regrown, slice caches of earlier passes), and cuBLAS allocates
            # its own workspace outside the pool, so a pool holding the free memory refuses it
            # (CUBLAS_STATUS_ALLOC_FAILED) where CuPy's own allocations would have freed the cached blocks and retried
            release_pool(self.xp)
            # the pass's inputs on the device once (the doubles stay in host memory with host_doubles)
            t3, fold = on_device((t3, fold), self.xp, keep_doubles=self.host_doubles)
            self.singlet.cache = SliceCache(self.xp) if self.host_doubles else None
        try:
            if kernel == 'singlet':
                return self.singlet.run(t3, fold, comm, rank, size, cache)
            triplet = TripletTriples(self.no, self.nv, np.concatenate([self.eo, self.ev]), block=self.block,
                                     xp=self.xp, cache=self.singlet.cache, space=self.space)
            out = {} if t3 is None else triplet.t3_term(t3, comm, rank, size, cache)
            out.update(triplet.run(fold, comm, rank, size))
            return out
        finally:
            # the slice cache is the pass's own: its device copies go with it, not with the next pass
            self.singlet.cache = None


class T3Cache:
    """Ground-state T3 batches {index: {spin: array}} of one rank, kept while they fit in limit_gb (the batches past
    the limit are rebuilt on every pass); keep: arrays stored whatever the limit (the T3 term's intermediates, o^3 v
    and v^3 o, which save a full contraction per pass), plain batches dropped to make room for them (they are rebuilt
    per pass with the same bits). limit_gb may be a function, called at the first store (a device budget sized from
    the memory free then: dfbase.device.t3_cache_budget_gb).

    host_gb (a device cache only; xp the array module; a number of GB or a function giving it at the first batch
    past the device limit): the batches past the device limit go to page-locked host
    memory instead, at most host_gb of them in all, shared equally by the kinds of batch (the first element of a
    tuple index: 'singlet', 'triplet'), and none while the job's free host memory
    (Base.utils.parallel.memory.host_free_gb) is below EE_CC3_T3_HOST_RESERVE_GB or unknown; a read copies them to the device (the same values as the batch kept)."""

    def __init__(self, limit_gb=EE_CC3_T3_CACHE_GB, host_gb=0.0, xp=np):
        self.limit_gb, self.limit, self.bytes, self.store, self.kept = limit_gb, None, 0, {}, set()
        self.host_gb, self.xp, self.host, self.host_bytes, self.host_checks, self.host_ok = host_gb, xp, {}, {}, 0, True

    def get(self, index):
        got = self.store.get(index)
        if got is None and index in self.host:
            got = {k: self.xp.asarray(h) for k, h in self.host[index][1].items()}
        return got

    def put(self, index, arrays, keep=False):
        if self.limit is None:
            self.limit = (self.limit_gb() if callable(self.limit_gb) else self.limit_gb) * 1e9
        size = self._bytes(arrays)
        if keep:
            for key in [k for k in self.store if k not in self.kept]:
                if self.bytes + size <= self.limit:
                    break
                self.bytes -= self._bytes(self.store.pop(key))
            self.kept.add(index)
        if keep or self.bytes + size <= self.limit:
            self.store[index] = arrays
            self.bytes += size
        elif self.host_gb and self.xp is not np:
            self._spill(index, arrays, size)

    def drop(self, kind):
        """Drop every array of one kind (the first element of a tuple index: 'singlet', 'triplet'), the kept ones too,
        on the device and in host memory: a spin's roots are done, and the other spin's passes read the other kind
        only. The limit stays as it was set; a pass that needs that kind again rebuilds it (the same bits)."""
        for key in [k for k in self.store if isinstance(k, tuple) and k[0] == kind]:
            self.bytes -= self._bytes(self.store.pop(key))
            self.kept.discard(key)
        for key in [k for k, (c, _) in self.host.items() if c == kind]:
            del self.host[key]
        self.host_bytes.pop(kind, None)

    def _bytes(self, arrays):
        """The bytes of arrays against the limit: on a device the device arrays only (a kept intermediate may be in
        host memory, _RowWindow's)."""
        return sum(x.nbytes for x in arrays.values() if self.xp is np or not isinstance(x, np.ndarray))

    def _spill(self, index, arrays, size):
        """arrays (device) kept in pinned host memory, within the budget and while the host has room."""
        if callable(self.host_gb):
            # sized at the first batch past the device limit, from the host memory free then (the driver's model)
            self.host_gb = self.host_gb()
        kind = index[0] if isinstance(index, tuple) else 'ground'
        if index in self.host or self.host_bytes.get(kind, 0) + size > 0.5 * self.host_gb * 1e9:
            return
        if self.host_checks % 16 == 0:
            free = host_free_gb()
            self.host_ok = free is not None and free - size * 16 / 1e9 > EE_CC3_T3_HOST_RESERVE_GB
        self.host_checks += 1
        if not self.host_ok:
            return
        pinned = {}
        for k, x in arrays.items():
            if getattr(self.xp, '__name__', '') == 'cupy':
                import cupyx   # noqa: PLC0415 -- only a device run has CuPy
                h = cupyx.empty_pinned(x.shape, dtype=x.dtype)
                x.get(out=h)
            else:
                h = np.array(to_host(x))
            pinned[k] = h
        self.host[index] = (kind, pinned)
        self.host_bytes[kind] = self.host_bytes.get(kind, 0) + size


class UniqueTriples:
    """Unique occupied triples i >= j >= k with full virtual ranges, grouped by blocks of occupied indices (the
    integral slices of three blocks serve a run of triples), and their distinct orderings. space = (ot, vt): only the
    triples of the leading ot occupied and vt virtual orbitals (TriplesPass), self.ot, self.vt; None: all (ot = no,
    vt = nv). The v^3 arrays of a triple are (vt, vt, vt); the summed doubles and integral indices run over all
    orbitals."""

    def __init__(self, no, nv, eps, block=None, xp=np, cache=None, space=None):
        # cache: the pass's SliceCache when the doubles stay in host memory (HostDoubles layouts), else None
        self.no, self.nv, self.xp, self.cache = no, nv, xp, cache
        self.space = None if space is None else (int(space[0]), int(space[1]))
        self.ot, self.vt = (no, nv) if space is None else self.space
        if not (0 <= self.ot <= no and 0 <= self.vt <= nv):
            raise ValueError(f'triples space {space} outside the {no} occupied and {nv} virtual orbitals')
        self.eo, self.ev = eps[:no], eps[no:]
        self.blocks = index_blocks(self.ot, block or singlet_block(self.ot, nv, self.vt))
        ev = self.ev[:self.vt]
        self.dabc = xp.asarray(ev[:, None, None] + ev[None, :, None] + ev[None, None, :])

    def _full_space(self, what):
        """Refuse a computation the triples-space kernels do not cover."""
        if self.space is not None:
            raise ValueError(f'{what} runs on every orbital: no triples space')

    def triples(self):
        """Unique (i, j, k), i >= j >= k, grouped by occupied blocks (I >= J >= K)."""
        out = []
        for bi in range(len(self.blocks)):
            for bj in range(bi + 1):
                for bk in range(bj + 1):
                    for i in range(self.blocks[bi].start, self.blocks[bi].stop):
                        for j in range(self.blocks[bj].start, min(self.blocks[bj].stop, i + 1)):
                            for k in range(self.blocks[bk].start, min(self.blocks[bk].stop, j + 1)):
                                out.append((i, j, k))
        return out

    def inverse_gap(self, w, ijk):
        """1 / (w - D3) of one triple, D3 = e_a + e_b + e_c - e_i - e_j - e_k, axes (a, b, c); w = 0 gives -1/D3."""
        return reciprocal(np.empty_like(self.dabc), w + sum(self.eo[x] for x in ijk), self.dabc)

    def _orderings(self, ijk):
        """{(p, q, r): pair permutation} over the distinct orderings of a triple."""
        out = {}
        for perm, _ in PAIR_PERMUTATIONS:
            out.setdefault(tuple(ijk[x] for x in perm), perm)
        return out

    def _v(self, sources, ijk, slices):
        """V^{abc}_{ijk} summed over the sources (H', doubles layouts)."""
        nv, no, vt = self.nv, self.no, self.vt
        # on the device the permuted parts are summed in one fused pass at the end (0 + x = x: the same sums)
        device = self.xp is not np
        out, parts = (self.xp.empty if device else self.xp.zeros)((vt, vt, vt)), []
        # on the host the two products of an ordering are consumed before the next one: two work arrays for all of them
        work = None if device else (np.empty((vt, vt, vt)), np.empty((vt, vt, vt)))
        for ham, (xpq, xo) in sources:
            wv, wo = slices.get(ham, 'w_vvvo', ijk), slices.oo(ham, 'w_vooo')
            for perm, inv in PAIR_PERMUTATIONS:
                p, q, r = (ijk[x] for x in perm)
                # sum_d X^{ad}_{pq} (bd|cr) - sum_l X^{ab}_{pl} (lq|cr), axes (a, b, c) of the permuted labels
                if device:
                    f = np.matmul(xpq[p, q], wv[r].reshape(nv, vt * vt)).reshape(vt, vt, vt)
                    g = np.matmul(xo[p].reshape(vt * vt, no), wo[q, r]).reshape(vt, vt, vt)
                else:
                    f = _matmul_into(work[0], xpq[p, q], wv[r].reshape(nv, vt * vt))
                    g = _matmul_into(work[1], xo[p].reshape(vt * vt, no), wo[q, r])
                if device:
                    parts.append((f, g, inv))
                else:
                    # f - g in the GEMMs' layout first: one transposed (strided) pass instead of two
                    accumulate(f, [(-1.0, g)])
                    accumulate(out, [(1.0, f.transpose(inv))])
        # on the device every f - g and their transposed sum in one kernel (the same operations per element)
        return difference_sum(out, parts) if device else out

    def _batch_size(self, per_triple):
        """Unique triples per batch of a device pass: EE_CC3_TRIPLES_BATCH, fewer where per_triple v_t^3 arrays each
        would pass EE_CC3_TRIPLES_BATCH_FREE_FRACTION of the device memory free now; 1 on the host (one triple at a
        time, the reference path)."""
        if self.xp is np or EE_CC3_TRIPLES_BATCH <= 1:
            return 1
        try:
            free = free_bytes(self.xp)
        except AttributeError:
            # an array module without a device to ask (the tests' stand-in)
            return int(EE_CC3_TRIPLES_BATCH)
        fit = int(EE_CC3_TRIPLES_BATCH_FREE_FRACTION * free // (per_triple * 8.0 * self.vt ** 3))
        return max(1, min(int(EE_CC3_TRIPLES_BATCH), fit))

    def _owner(self):
        """The occupied block of each triples-space occupied index."""
        owner = np.empty(self.ot, dtype=int)
        for b, blk in enumerate(self.blocks):
            owner[blk] = b
        return owner

    def _window_slots(self, total, nrows):
        """Occupied blocks of a device window (_RowWindow) for arrays of total bytes over nrows occupied rows, or None
        when they stay whole on the device: on the host, with EE_CC3_TRIPLES_ACC_WINDOW False, or (auto) while they take
        at most EE_CC3_TRIPLES_ACC_FREE_FRACTION of the device memory free now."""
        if self.xp is np or EE_CC3_TRIPLES_ACC_WINDOW is False or not self.blocks:
            return None
        try:
            budget = EE_CC3_TRIPLES_ACC_FREE_FRACTION * free_bytes(self.xp)
        except AttributeError:
            # an array module without a device to ask (the tests' stand-in): the smallest window
            budget = 0.0
        if EE_CC3_TRIPLES_ACC_WINDOW == 'auto' and total <= budget:
            return None
        rows = max(blk.stop - blk.start for blk in self.blocks)
        fit = int(budget // (total / nrows * rows))
        return max(3, min(len(self.blocks), fit))

    def _kept_rows(self, shape, count=1):
        """A zero T3-term intermediate (ot, ...) whose rows are added per triple (Xo): a device array, or (count of
        them past the device room, _window_slots) a _RowWindow over its leading axis in page-locked host memory."""
        slots = self._window_slots(count * 8.0 * np.prod(shape, dtype=float), shape[0])
        return self.xp.zeros(shape) if slots is None else _RowWindow(shape, self.blocks, slots, self.xp, axis=0)

    def _triple_batches(self, indices, triples, size):
        """Runs of consecutive entries of indices (into triples) of one block triple and one pattern of equal indices
        (the same integral slices and the same orderings), at most size each, one run at a time. size is a number, or
        a callable read when each run starts (the device memory free then: _batch_limit), so a pass whose other
        arrays grew (T3 cache, windows, slice cache) shrinks its batches instead of running out of memory; the runs
        of a constant size are the same as before, and the triples keep their order."""
        owner = self._owner()
        run, key, limit = [], None, 0
        for index in indices:
            i, j, k = triples[index]
            now = (owner[i], owner[j], owner[k], i == j, j == k)
            if run and (now != key or len(run) >= limit):
                yield run
                run = []
            if not run:
                limit = size() if callable(size) else size
            run.append(int(index))
            key = now
        if run:
            yield run

    def _batch_limit(self, per_triple):
        """The size of the next run of a device pass as a callable for _triple_batches: _batch_size on the memory the
        device can give at that moment (its free memory, outside CuPy's pool too, plus the pool's unused blocks)."""
        return lambda: self._batch_size(per_triple)

    def _v_batched(self, sources, ijks, slices):
        """_v of a batch of triples (one block triple, one pattern), stacked (m, vt, vt, vt): per source and pair
        permutation one batched product of each kind, its f - g added to the stack (difference_add: the sums of _v)."""
        nv, no, vt, xp, m = self.nv, self.no, self.vt, self.xp, len(ijks)
        out = xp.empty((m, vt, vt, vt))
        fold = _folds(out)
        f = xp.empty((m, vt, vt * vt))
        g = None if fold else xp.empty((m, vt * vt, vt))
        first = True
        for ham, (xpq, xo) in sources:
            wv, wo = slices.get(ham, 'w_vvvo', ijks[0]), slices.oo(ham, 'w_vooo')
            for perm, inv in PAIR_PERMUTATIONS:
                pqr = [tuple(ijk[x] for x in perm) for ijk in ijks]
                gemm_batched(f, [xpq[p, q] for p, q, _ in pqr], [wv[r].reshape(nv, vt * vt) for _, _, r in pqr])
                axes = (0,) + tuple(1 + x for x in inv)
                if fold:
                    # device: f - g within the second GEMM (beta = 1 into f; g and its pass are not made), then the
                    # transposed add; the same sums, the GEMM's rounding of f - g
                    gemm_batched(f.reshape(m, vt * vt, vt), [xo[p].reshape(vt * vt, no) for p, _, _ in pqr],
                                 [wo[q, r] for _, q, r in pqr], alpha=-1.0, beta=1.0)
                    (assemble if first else accumulate)(out, [(1.0, f.reshape(m, vt, vt, vt).transpose(axes))])
                else:
                    gemm_batched(g, [xo[p].reshape(vt * vt, no) for p, _, _ in pqr], [wo[q, r] for _, q, r in pqr])
                    difference_add(out, f.reshape(m, vt, vt, vt), g.reshape(m, vt, vt, vt), axes, first)
                first = False
        if first:
            out.fill(0.0)
        return out

    def _t3_batch(self, batch, ijks, sources, slices, cache):
        """The ground-state T3 (_t3) of a batch, (m, 1, vt, vt, vt): from the cache where kept (key ('singlet',
        index), as the one-triple path), the others built together and stored."""
        m, vt, xp = len(batch), self.vt, self.xp
        out = xp.empty((m, 1, vt, vt, vt))
        got = [cache.get(('singlet', i)) if cache is not None else None for i in batch]
        miss = [t for t, g in enumerate(got) if g is None]
        if miss:
            sub = [ijks[t] for t in miss]
            shifts = [0.0 + sum(self.eo[x] for x in ijk) for ijk in sub]
            if len(miss) == m:
                contravariant_powers_batched(out, self._v_batched(sources, sub, slices), shifts, self.dabc)
            else:
                part = contravariant_powers_batched(xp.empty((len(miss), 1, vt, vt, vt)),
                                                    self._v_batched(sources, sub, slices), shifts, self.dabc)
                for n, t in enumerate(miss):
                    out[t] = part[n]
        for t, g in enumerate(got):
            if g is not None:
                out[t, 0] = g['u']
            elif cache is not None:
                cache.put(('singlet', batch[t]), {'u': out[t, 0].copy()})
        return out

    def _t3(self, sources, ijk, slices):
        """-u(V)/D3 of one triple (u the contravariant form): the ground-state T3 as the singlet back-contractions
        take it."""
        v = self._v(sources, ijk, slices)
        if self.xp is not np:
            # contravariant form, 1/(0 - D3) and their product in one kernel (the same operations per element)
            return contravariant_powers(self.xp.empty((1,) + v.shape), v, 0.0 + sum(self.eo[x] for x in ijk),
                                        self.dabc)[0]
        u = contravariant(v)
        return product(u, u, self.inverse_gap(0.0, ijk))


class SingletTriples(UniqueTriples):
    """Singlet-coupled closed-shell triples in spin-adapted form, one v^3 array per i >= j >= k (Paul, Myhre, Koch,
    JCTC 17, 117 (2021)). With X the opposite-spin doubles of each source (H', X),
        V^{abc}_{ijk} = P^{abc}_{ijk} [sum_d X^{ad}_{ij} (bd|ck) - sum_l X^{ab}_{il} (lj|ck)],
    P the sum over the six simultaneous permutations of (a,i), (b,j), (c,k); the spin blocks are aabaab = V - V^{bac}
    and aaaaaa = its antisymmetrization. The images of triples t (fold: V (w - D3)^-(n+1); T3: -V/D3) on H' follow
    from u = 4 t_abc - 2 (t_acb + t_cba + t_bac) + t_bca + t_cab, summed over all ordered ijk (the distinct orderings
    of each unique triple, u^{abc}_{pqr} a transpose of u^{abc}_{ijk}):
        B1:  y1_ai = 1/2 sum u^{abc}_{ijk} (jb|kc),
        B2:  Y^{ab}_{ij} = 1/2 sum_ck u^{abc}_{ijk} f_kc + sum_bck u^{dbc}_{ijk} (ab|kc) (as Y^{ad}),
             Y^{ab}_{lj} -= sum_cik u^{abc}_{ijk} (il|kc),
             y2_abab = (2 S + S^{ba}) / 3,  S^{ab}_{ij} = Y^{ab}_{ij} + Y^{ba}_{ji},   y2_aaaa = y2_abab - y2_abab^{ba},
    every term a GEMM on one unique triple (equal to the generated spin-block terms). The integral slices per occupied
    index ((bd|ck), (db|kc), o v^3 each) are kept per block of occupied indices within DF_CC_INTEGRAL_CACHE_GB."""

    def run(self, t3, fold, comm, rank, size, cache):
        """TriplesPass.run on singlet-coupled triples (same arguments and output)."""
        no, nv, ot, vt = self.no, self.nv, self.ot, self.vt
        slices = _Slices(self.blocks, nv, self.space)
        acc, orders = {}, 1

        def target_arrays(n, targets):
            # y1 (n, a, i) and Y (n, i, j, a, b) per output key, n the Taylor orders
            for _, _, key in targets:
                acc.setdefault(key, {'n': n, 'y1': self.xp.zeros((n, nv, no)),
                                     'y2': self.xp.zeros((n, no, no, nv, nv))})
        if t3 is not None:
            target_arrays(1, t3[2])
        if fold is not None:
            orders = fold[4] if len(fold) > 4 else 1
            target_arrays(orders, fold[3])
        # one layout per doubles array (T2 is both a fold source and the T3 operand); in host memory with a SliceCache
        memo = {}
        if fold is not None:
            sources = [(ham, _doubles_layouts(vec['r2_abab'], memo, self.cache, self.space)) for ham, vec in fold[0]]
        if t3 is not None:
            t2 = _doubles_layouts(t3[1]['r2_abab'], memo, self.cache, self.space)
        inter, build = None, False
        if t3 is not None:
            hd, _, targets = t3
            # T3 term on [H^, R1]: rank one in r1, contracted through intermediates of T3 (built on the first pass,
            # kept in the cache; partial sums of this rank's triples); with the doubles in host memory (large
            # molecules) the rank-one factors are read from host memory while building, and the o v^3 intermediate
            # Xo is kept in page-locked host memory once it would not fit the device (_kept_rows)
            rank_one = [t for t in targets if t[0] == 'B2' and t[1].rank_one is not None]
            keep = cache is not None
            inter = cache.get(('singlet', 'X')) if keep and rank_one else None
            build = bool(rank_one) and inter is None and keep
            if build:
                built = _held_factors(rank_one[0][1].rank_one, self.space, self.cache) + (
                    self.xp.zeros((vt, no, ot, ot)), self._kept_rows((ot, vt, vt, nv)))
                windows = [built[3]] if isinstance(built[3], _RowWindow) else []
                owner = self._owner()
            direct = targets if inter is None else [t for t in targets if t not in rank_one]
        triples = self.triples()
        ufold = self.xp.empty((orders, vt, vt, vt)) if fold is not None else None
        mine = partition(len(triples), rank, size)
        nb = self._batch_size(9 + 2 * orders)
        for batch in (self._triple_batches(mine, triples, self._batch_limit(9 + 2 * orders)) if nb > 1 else ()):
            # several triples per launch (device): the same terms, the images added in batch order
            ijks = [triples[i] for i in batch]
            if t3 is not None:
                u3 = self._t3_batch(batch, ijks, [(hd, t2)], slices, cache)
                self._contract_batched(u3, ijks, direct, slices, acc)
                if inter is not None:
                    self._contract_batched(u3, ijks, [('F', ham, key) for _, ham, key in rank_one], slices, acc)
                if build:
                    for x in windows:
                        x.need({owner[q] for q in ijks[0]})
                    for t, ijk in enumerate(ijks):
                        self._intermediates(u3[t, 0], ijk, *built)
            if fold is not None:
                w, targets = fold[1], fold[3]
                uf = self.xp.empty((len(batch), orders, vt, vt, vt))
                contravariant_powers_batched(uf, self._v_batched(sources, ijks, slices),
                                             [w + sum(self.eo[x] for x in ijk) for ijk in ijks], self.dabc)
                self._contract_batched(uf, ijks, targets, slices, acc)
                del uf
        for index in (mine if nb == 1 else ()):
            ijk = triples[index]
            if t3 is not None:
                u = cache.get(('singlet', int(index))) if cache is not None else None
                if u is None:
                    u = {'u': self._t3([(hd, t2)], ijk, slices)}
                    if cache is not None:
                        cache.put(('singlet', int(index)), u)
                self._contract(u['u'][None], ijk, direct, slices, acc)
                if inter is not None:
                    for _, ham, key in rank_one:
                        self._fock(u['u'], ijk, slices.fov(ham), acc[key]['y2'][0])
                if build:
                    for x in windows:
                        x.need({owner[q] for q in ijk})
                    self._intermediates(u['u'], ijk, *built)
            if fold is not None:
                w, targets = fold[1], fold[3]
                if self.xp is not np:
                    # u (w - D3)^-(n+1) of every order in one kernel (the same operations per element)
                    contravariant_powers(ufold, self._v(sources, ijk, slices), w + sum(self.eo[x] for x in ijk),
                                         self.dabc)
                else:
                    dinv = self.inverse_gap(w, ijk)
                    contravariant(self._v(sources, ijk, slices), out=ufold[0])
                    product(ufold[0], ufold[0], dinv)
                    for n in range(1, orders):
                        product(ufold[n], ufold[n - 1], dinv)
                self._contract(ufold, ijk, targets, slices, acc)
        if t3 is not None and inter is not None:
            for _, ham, key in rank_one:
                r1 = ham.rank_one['r1']
                y2 = acc[key]['y2'][0]
                # Y^{ad}_{ij} -= sum_l r_dl Xv^a_{lij},  Y^{ab}_{lj} -= sum_e Xo_j^{abe} r_el (i, j and a, b in the
                # triples space; Xo one occupied row at a time, from host memory where it is kept there)
                y2[:ot, :ot, :vt] -= np.einsum('alij,dl->ijad', inter['v'], r1, optimize=True)
                for j in range(ot):
                    y2[:, j, :vt, :vt] -= np.einsum('abe,el->lab', self.xp.asarray(inter['o'][j]), r1, optimize=True)
        if build:
            cache.put(('singlet', 'X'), {'v': built[2], 'o': _finished(built[3])}, keep=True)
        out = {}
        for key, a in acc.items():
            y1, y2 = _reduced(a['y1'], comm), _reduced(a['y2'], comm)
            out[key] = [_singlet_images(y1[n], y2[n]) for n in range(a['n'])]
        single = ({key for _, _, key in t3[2]} if t3 is not None else set()) | (
            {key for _, _, key in fold[3]} if fold is not None and orders == 1 else set())
        return {key: value[0] if key in single else value for key, value in out.items()}

    def correction(self, right, left, omega0, ground, comm, rank, size, nmom, release=False, densities=False):
        """TriplesCorrection.run for a singlet state (same arguments and output): per unique triple i >= j >= k,
        u from the spin-adapted V and v from the spin-adapted left V_L (_v_left), the aabaab blocks of both for every
        ordering with i < j as transposes and aaaaaa by antisymmetrization, their moments summed per triple in order,
        and the T3 doubles image by the singlet back-contractions.

        densities: also return the virtual triples densities
            D[x]_ab = sum over every ordered (i, j, k) of sum_cd X_ijk^acd X_ijk^bcd,
        X the full spin-adapted array (X of an ordering = the unique triple's array transposed with it) of
        x = 'right' (V / (w0 - D3)), 'left' (V_L / (w0 - D3)) and 'ground' (the contravariant T3 the back-contractions
        take; zero without a ground state): one stacked v x v^2 x v GEMM per distinct virtual position and x, about a
        quarter of the pass. Summed in triple order over chunks of CC3_TRIPLES_DENSITY_CHUNK triples (one
        ordered_sum per chunk), the same bits at any rank count; memory: the chunk's 3 v^2 arrays per triple (on
        every rank while it is summed) and the 3 v^2 totals; V, V_L are not kept past their triple. On a device each
        triple's densities are made there, kept there until their chunk is summed, and summed on the host in the
        same order."""
        slices = _Slices(self.blocks, self.nv)
        triples = self.triples()
        state = self._correction_setup(right, left, omega0, ground, nmom,
                                       densities=dict(comm=comm, n=len(triples)) if densities else None)
        if release:
            _release(right)
        for index in partition(len(triples), rank, size):
            self._correction_triple(state, index, triples[index], slices)
        _drop_layouts(state, self.cache)
        return self._correction_finish(state, comm)

    def _correction_setup(self, right, left, omega0, ground, nmom, memo=None, densities=None):
        """The per-run state of correction (sources, left layouts, accumulators); memo: shared doubles layouts;
        densities: {'comm', 'n' (the number of unique triples)} to accumulate the triples densities."""
        self._full_space('the triples correction')
        no, nv = self.no, self.nv
        lham, lvec = left
        cache = self.cache
        state = dict(sources=[(ham, _doubles_layouts(vec['r2_abab'], memo, cache)) for ham, vec in right],
                     lham=lham,
                     llay=(lvec['l1_aa'], *_left_layouts(lvec['l2_abab'], cache)),
                     omega0=omega0, nmom=nmom, ground=None, acc=None, addends=[], dens=None)
        if densities is not None:
            state['dens'] = dict(densities, chunk=CC3_TRIPLES_DENSITY_CHUNK, next=0, pending=[],
                                 total=np.zeros((3, nv, nv)))
        if ground is not None:
            hd, t2, hr = ground
            state['ground'] = (hd, _doubles_layouts(t2['r2_abab'], memo, cache), hr)
            state['acc'] = {'d2': {'n': 1, 'y1': self.xp.zeros((1, nv, no)), 'y2': self.xp.zeros((1, no, no, nv, nv))}}
        return state

    def _correction_triple(self, state, index, ijk, slices, vt3=None):
        """One unique triple of correction; vt3: the ground-state V of the triple (unscaled, not changed) when the
        caller shares it with the triplet correction (TriplesCorrection.run_pair), else built here."""
        dens = state['dens']
        if dens is not None:
            self._flush_densities(dens, index)
        host = self.xp is np
        dinv = self.inverse_gap(state['omega0'], ijk)
        v3, vl = self._v(state['sources'], ijk, slices), self._v_left(state['lham'], state['llay'], ijk, slices)
        # every block pair (aabaab of each ordering with i < j, aaaaaa) is a sum over the virtuals of V x a signed
        # transpose of V_L; the denominator is symmetric in (a, b, c), so the moments are those of V x W
        weights = _singlet_moment_weights(ijk)
        pairs = []
        if weights:
            w = _work(state, 'w', vl, host)
            pairs.append((1.0, v3, assemble(w, [(c, vl.transpose(rel)) for rel, c in weights])))
        state['addends'].append((int(index), _moments(pairs, dinv, state['nmom'])))
        u = None
        if state['ground'] is not None:
            hd, t2, hr = state['ground']
            if vt3 is None:
                u = self._t3([(hd, t2)], ijk, slices)
            else:
                u = contravariant(vt3)
                product(u, u, self.inverse_gap(0.0, ijk))
            self._contract(u[None], ijk, [('B2', hr, 'd2')], slices, state['acc'])
        if dens is not None and weights:
            d = self.xp.zeros((3, self.nv, self.nv))
            xr, xl = _work(state, 'xr', v3, host), _work(state, 'xl', vl, host)
            for n, x in enumerate((u, product(xr, v3, dinv), product(xl, vl, dinv))):
                if x is not None:
                    d[n] = self._position_density(x, ijk)
            dens['pending'].append((int(index), d))

    def _correction_finish(self, state, comm):
        """(moments, T3 doubles image) of correction from the ranks' partial results, and the triples densities
        {'ground', 'right', 'left'} when they were asked for."""
        d2, acc, dens = None, state['acc'], state['dens']
        if dens is not None:
            # every chunk, the last (partial) one included, before any other collective: the ranks flushed different
            # numbers of chunks inside their loops, and every rank must make the same sequence of calls
            self._flush_densities(dens, -(-dens['n'] // dens['chunk']) * dens['chunk'])
        if acc is not None:
            y2 = _reduced(acc['d2']['y2'], comm)
            img = _singlet_images(to_host(acc['d2']['y1'][0]), y2[0])
            d2 = {spin: img[spin] for spin in ('aaaa', 'abab')}
        moments = ordered_sum(_host_addends(state['addends']), comm, shape=(state['nmom'],))
        if dens is None:
            return moments, d2
        return moments, d2, dict(zip(('ground', 'right', 'left'), dens['total']))

    def _position_density(self, x, ijk):
        """sum over the distinct orderings of the triple of sum_cd X^acd X^bcd, X = x transposed with the ordering:
        the contraction over the virtual position each ordering puts first, one GEMM per distinct position."""
        nv = self.nv
        count = [0, 0, 0]
        for perm in self._orderings(ijk).values():
            count[perm[0]] += 1
        out = self.xp.zeros((nv, nv))
        for pos, m in enumerate(count):
            if m:
                y = contiguous(x.transpose((pos,) + tuple(k for k in range(3) if k != pos))).reshape(nv, nv * nv)
                out += m * (y @ y.T)
        # kept where it was made until its chunk is summed (on the host, in triple order): no sync per triple
        return out

    def _flush_densities(self, dens, index):
        """Sum the pending densities of every chunk of triples that ends at or before index (one ordered_sum per
        chunk on every rank, in chunk order) onto the totals."""
        while dens['next'] * dens['chunk'] < dens['n'] and index >= (dens['next'] + 1) * dens['chunk']:
            hi = (dens['next'] + 1) * dens['chunk']
            mine = [(i, to_host(d)) for i, d in dens['pending'] if i < hi]
            dens['pending'] = [p for p in dens['pending'] if p[0] >= hi]
            dens['total'] += ordered_sum(mine, dens['comm'], onto=np.zeros_like(dens['total']))
            dens['next'] += 1

    def _v_left(self, ham, lay, ijk, slices):
        """V_L^{abc}_{ijk} of a singlet left vector (l1, l2) on H^, the left triples <L1 + L2| [H^, tau_3] |0> in the
        spin-adapted form of V (aabaab = V_L - V_L^{bac}): with L the opposite-spin l2,
            V_L = P^{abc}_{ijk} [1/2 l_ai (jb|kc) + 1/2 f_jb L^{ac}_{ik} + sum_d L^{ad}_{ik} (dc|jb)
                                 - sum_l L^{ac}_{il} (kl|jb)],
        P the six simultaneous permutations of (a,i), (b,j), (c,k); lay = (l1 (occ, vir), l2_abab (i, k, a, c),
        l2_abab as [i](a, c, l)). One v^4 and one o v^3 GEMM per ordering (equal to the spin-block left lists)."""
        nv, no = self.nv, self.no
        l1, l2, l2o = lay
        vvov, ooov, ovov, fov = (slices.get(ham, 'c_vvov', ijk), slices.oo(ham, 'c_ooov'), slices.oo(ham, 'c_ovov'),
                                 slices.fov(ham))
        device = self.xp is not np
        out, parts = (self.xp.empty if device else self.xp.zeros)((nv, nv, nv)), []
        outer = self.xp.empty((nv, nv, nv))
        # on the host h and the second product are consumed within their ordering: work arrays for all six
        work = None if device else (np.empty((nv, nv, nv)), np.empty((nv, nv, nv)))
        for perm, inv in PAIR_PERMUTATIONS:
            i, j, k = (ijk[x] for x in perm)
            # sum_d L^{ad}_{ik} (dc|jb) - sum_l L^{ac}_{il} (kl|jb) + 1/2 l_ai (jb|kc) + 1/2 f_jb L^{ac}_{ik}, all in
            # the GEMMs' axes (a, c, b), then one transposed (strided) pass
            if device:
                h = np.matmul(l2[i, k], vvov[j].T).reshape(nv, nv, nv)
                h -= np.matmul(l2o[i].reshape(nv * nv, no), ooov[k, j].T).reshape(nv, nv, nv)
            else:
                h = _matmul_into(work[0], l2[i, k], vvov[j].T)
                h -= _matmul_into(work[1], l2o[i].reshape(nv * nv, no), ooov[k, j].T)
            np.multiply(l1[i][:, None, None], ovov[j, k].T[None], out=outer)
            outer += l2[i, k][:, :, None] * fov[j][None, None, :]
            accumulate(h, [(0.5, outer)])
            if device:
                parts.append((1.0, h.transpose(0, 2, 1).transpose(inv)))
            else:
                accumulate(out, [(1.0, h.transpose(0, 2, 1).transpose(inv))])
        if device and not parts:
            out.fill(0.0)
        return assemble(out, parts) if parts else out

    def _fock(self, u, ijk, fov, y2):
        """Y^{ab}_{pq} += 1/2 sum_c u^{abc}_{pqr} f_rc (the Fock part of B2) over the orderings of one triple."""
        vt = self.vt
        up = np.empty_like(u)
        for (p, q, r), perm in self._orderings(ijk).items():
            assemble(up, [(1.0, u.transpose(perm))])
            _into(y2[p, q, :vt, :vt], 0.5, np.matmul(up.reshape(vt * vt, vt), fov[r]).reshape(vt, vt))

    def _intermediates(self, u, ijk, a1, a2, xv, xo):
        """Xv^a_{lpq} += sum_bc u^{abc}_{pqr} (lb|rc)~ and Xo_q^{abe} += sum_c u^{abc}_{pqr} (pe|rc)^ (the T3 term's
        intermediates; Xo [q](a, b, e), an array or a _RowWindow) over the orderings of one triple."""
        nv, vt = self.nv, self.vt
        up = np.empty_like(u)
        for (p, q, r), perm in self._orderings(ijk).items():
            assemble(up, [(1.0, u.transpose(perm))])
            xv[:, :, p, q] += np.matmul(up.reshape(vt, vt * vt), a1[r])
            _into(xo[q], 1.0, np.matmul(up.reshape(vt * vt, vt), a2[p, r]).reshape(vt, vt, nv))

    def _contract(self, u, ijk, targets, slices, acc):
        """Add the B1/B2 images of u (stacked over the Taylor orders) for every distinct ordering of ijk (u on the
        triples space; the images' free doubles index over every orbital)."""
        nv, no, vt, n = self.nv, self.no, self.vt, u.shape[0]
        orderings = self._orderings(ijk)
        up = np.empty_like(u)
        for kind, ham, key in targets:
            y1, y2 = acc[key]['y1'], acc[key]['y2']
            if kind == 'B1':
                ovov = slices.oo(ham, 'c_ovov')
            else:
                vvov, ooov, fov = slices.get(ham, 'c_vvov', ijk), slices.oo(ham, 'c_ooov'), slices.fov(ham)
            for (p, q, r), perm in orderings.items():
                # u^{abc}_{pqr}
                assemble(up, [(1.0, u.transpose(0, *(1 + x for x in perm)))], axis=1)
                if kind == 'B1':
                    _into(y1[:, :vt, p], 0.5, np.matmul(up.reshape(n, vt, vt * vt), ovov[q, r].reshape(vt * vt)))
                    continue
                _into(y2[:, p, q, :vt], 1.0, np.matmul(up.reshape(n * vt, vt * vt), vvov[r]).reshape(n, vt, nv))
                _into(y2[:, p, q, :vt, :vt], 0.5, np.matmul(up.reshape(n, vt * vt, vt), fov[r]).reshape(n, vt, vt))
                _into(y2[:, :, q, :vt, :vt], -1.0, np.matmul(up.reshape(n * vt * vt, vt), ooov[p, r]).reshape(
                    n, vt, vt, no).transpose(0, 3, 1, 2))


    def _contract_batched(self, u, ijks, targets, slices, acc):
        """_contract for a batch: u (m, n, vt, vt, vt) of the triples ijks (one pattern: the same orderings); per
        ordering one transposed copy of the stack, per target and term one batched product, the images added by
        scatter_add in batch order. Kind 'F': the Fock part of 'B2' alone (_fock's term)."""
        if not targets:
            return
        nv, no, vt, xp = self.nv, self.no, self.vt, self.xp
        m, n = u.shape[:2]
        up = None
        for perm in self._orderings(ijks[0]).values():
            if tuple(perm) == (0, 1, 2) and u.flags.c_contiguous:
                # the identity ordering: u itself (the copy would hold the same numbers in the same layout)
                up_now = u
            else:
                up = np.empty_like(u) if up is None else up
                up_now = assemble(up, [(1.0, u.transpose(0, 1, *(2 + x for x in perm)))])
            pqr = [tuple(ijk[x] for x in perm) for ijk in ijks]
            for kind, ham, key in targets:
                # the first n Taylor orders (n = 1 for the T3 term's Fock part on its own key)
                y1, y2 = acc[key]['y1'][:n], acc[key]['y2'][:n]
                if kind == 'B1':
                    ovov = slices.oo(ham, 'c_ovov')
                    out = gemm_batched(xp.empty((m, n * vt, 1)),
                                       [up_now[t].reshape(n * vt, vt * vt) for t in range(m)],
                                       [ovov[q, r].reshape(vt * vt, 1) for _, q, r in pqr])
                    scatter_add(acc[key]['y1'], [y1[:, :vt, p] for p, _, _ in pqr], 0.5, out.reshape(m, n, vt))
                    continue
                fov = slices.fov(ham)
                if kind == 'B2':
                    vvov = slices.get(ham, 'c_vvov', ijks[0])
                    out = gemm_batched(xp.empty((m, n * vt, nv)),
                                       [up_now[t].reshape(n * vt, vt * vt) for t in range(m)],
                                       [vvov[r] for _, _, r in pqr])
                    scatter_add(acc[key]['y2'], [y2[:, p, q, :vt] for p, q, _ in pqr], 1.0, out.reshape(m, n, vt, nv))
                out = gemm_batched(xp.empty((m, n * vt * vt, 1)),
                                   [up_now[t].reshape(n * vt * vt, vt) for t in range(m)],
                                   [fov[r].reshape(vt, 1) for _, _, r in pqr])
                scatter_add(acc[key]['y2'], [y2[:, p, q, :vt, :vt] for p, q, _ in pqr], 0.5, out.reshape(m, n, vt, vt))
                if kind == 'B2':
                    ooov = slices.oo(ham, 'c_ooov')
                    out = gemm_batched(xp.empty((m, n * vt * vt, no)),
                                       [up_now[t].reshape(n * vt * vt, vt) for t in range(m)],
                                       [ooov[p, r] for p, _, r in pqr])
                    scatter_add(acc[key]['y2'], [y2[:, :, q, :vt, :vt].transpose(0, 2, 3, 1) for _, q, _ in pqr], -1.0,
                                out.reshape(m, n, vt, vt, no))


class TripletTriples(UniqueTriples):
    """Folded triplet triples (spin-flip parity -1) on unique triples i >= j >= k, spin-adapted. Pair form: with
    X2(s1 s2)^{ab}_{ij} the doubles of a source on the pairs (a,i,s1), (b,j,s2) (opposite spins: X_abab, alike:
    X_aaaa / 2, or X_abab for a singlet source; beta first: times the source's parity) and g(s2 s3) its integrals
    ((dB|B^) + (B^|dB) of a triplet derivative, dB carrying the parity on a beta electron),
        X3(s1 s2 s3)^{abc}_{ijk} = P [sum_d X2(s1 s2)^{ad}_{ij} g(s2 s3)(bd|ck)
                                      - sum_l X2(s1 s2)^{ab}_{il} g(s2 s3)(lj|ck)],
    P the six simultaneous permutations of (a,i,s1), (b,j,s2), (c,k,s3); per ordering of the triple two GEMMs per
    source give every spin pattern. t_aab^{abc}_{ijk} (beta at k) = X3(aab) - X3(aab)^{bac} for the beta electron at
    each index of the triple, and for a pure triplet t_aaa^{abc}_{ijk} = C(t_aab_ijk) + C(t_aab_jki) + C(t_aab_kij),
    C(x)^{abc} = x^{abc} + x^{bca} + x^{cab}. Per ordering (i, j, k), on a spin-free H^ (spin-orbital B1/B2 summed
    over the spins of the third pair),
        U1^{acd} = t_aab^{adc}_{ikj} + s t_aab^{cda}_{jki},   U0^{acd} = t_aaa^{acd}_{ijk} + t_aab^{acd}_{ijk},
        B1:  y1_ai += 1/2 sum (U0 + U1)^{abc} (jb|kc),
        B2:  Y^{ab}_{ij} += sum_cd U1^{acd} (bc|kd) + 1/2 sum_c U1^{abc} f_kc,   Y^{ab}_{im} -= sum_c U1^{abc} (jm|kc),
             F^{ab}_{ij} += sum_cd U0^{acd} (bc|kd) + 1/2 sum_c U0^{abc} f_kc (i < j),
             H^{ab}_{im} += sum_c U0^{abc} (jm|kc),
        y2_abab = Y + s Y^{(ab)(ij)},   y2_aaaa = P(ab) (F - F^{(ij)}) - P(ij) H,
    one v^4 GEMM per ordering for the opposite-spin and one per ordering with i < j for the same-spin doubles."""

    def run(self, fold, comm, rank, size):
        """The fold part of TriplesPass.run (same arguments and output) for parity -1 and spin-free targets."""
        no, nv, vt = self.no, self.nv, self.vt
        sources, w, s, targets = fold[:4]
        orders = fold[4] if len(fold) > 4 else 1
        slices = _Slices(self.blocks, nv, self.space)
        # in host memory with a SliceCache (one layout per doubles array)
        memo = {}
        prepared = [_PairSource(ham, vec, s, memo, self.cache, self.space) for ham, vec in sources]
        keys = list(dict.fromkeys(key for _, _, key in targets))
        # the doubles accumulators whole on the device, or in host memory with a device window of occupied blocks
        # (every add of this pass goes to rows of the triple's first index of the ordering)
        slots = self._window_slots(3 * len(keys) * orders * no * no * nv * nv * 8.0, no)
        acc = {}
        for key in keys:
            acc[key] = {'y1': self.xp.zeros((orders, nv, no))} | {
                name: (self.xp.zeros((orders, no, no, nv, nv)) if slots is None else
                       _RowWindow((orders, no, no, nv, nv), self.blocks, slots, self.xp)) for name in ('ab', 'f', 'h')}
        windows = [x for a in acc.values() for x in a.values() if isinstance(x, _RowWindow)]
        owner = self._owner()
        u = self.xp.empty((2, orders, vt, vt, vt))
        triples = self.triples()
        mine = [i for i in partition(len(triples), rank, size) if triples[i][0] != triples[i][2]]
        nb = self._batch_size(20 + 2 * orders)
        for batch in (self._triple_batches(mine, triples, self._batch_limit(20 + 2 * orders)) if nb > 1 else ()):
            # several triples per launch (device): the same terms, the images added in batch order
            ijks = [triples[i] for i in batch]
            m, ijk0 = len(batch), ijks[0]
            for x in windows:
                x.need({owner[q] for q in ijk0})
            dinv = self._inverse_gaps([w + sum(self.eo[x] for x in ijk) for ijk in ijks])
            t = self._aabaab_batched(prepared, ijks, slices, gap=dinv)
            aaa = _aaaaaa(t, ijk0, s, lead=1) if len(set(ijk0)) == 3 else None
            ub = self.xp.empty((2, m, orders, vt, vt, vt))
            for (i, j, k), perm in self._orderings(ijk0).items():
                # each stack's combination and its Taylor orders (x d per order) in one pass (combined_powers)
                live1 = _combined_orders(ub[0], [(_aab(t, i, k, j), (0, 2, 1)), (_aab(t, j, k, i), (2, 0, 1), s)],
                                         dinv)
                parts = [(_aab(t, i, j, k), (0, 1, 2))]
                if aaa is not None:
                    parts.append(((aaa, _sign(perm)), (0, 1, 2)))
                live0 = _combined_orders(ub[1], parts, dinv)
                self._contract_batched(ub, [tuple(x[q] for q in perm) for x in ijks], i < j, live1, live0, targets,
                                       slices, acc)
            del ub, t, aaa, dinv
        for index in (mine if nb == 1 else ()):
            ijk = triples[index]
            for x in windows:
                x.need({owner[q] for q in ijk})
            dinv = self.inverse_gap(w, ijk)
            t = self._aabaab(prepared, ijk, slices)
            for x in t.values():
                product(x, x, dinv)
            aaa = _aaaaaa(t, ijk, s) if len(set(ijk)) == 3 else None
            for (i, j, k), perm in self._orderings(ijk).items():
                live1 = _combine(u[0, 0], [(_aab(t, i, k, j), (0, 2, 1)), (_aab(t, j, k, i), (2, 0, 1), s)])
                parts = [(_aab(t, i, j, k), (0, 1, 2))]
                if aaa is not None:
                    parts.append(((aaa, _sign(perm)), (0, 1, 2)))
                live0 = _combine(u[1, 0], parts)
                for n in range(1, orders):
                    for c, live in enumerate((live1, live0)):
                        if live:
                            product(u[c, n], u[c, n - 1], dinv)
                self._contract(u, (i, j, k), live1, live0, targets, slices, acc)
        out = {}
        for key, a in acc.items():
            out[key] = _doubles_images({name: _reduced(_finished(x), comm) for name, x in a.items()}, s)
        return {key: value[0] if orders == 1 else value for key, value in out.items()}

    def t3_term(self, t3, comm, rank, size, cache):
        """The T3 part of TriplesPass.run on a triplet pass: <mu_2|[[H^, R1], T3]|0> of the singlet ground-state T3
        (kept per unique triple as -V/D3, one v^3 array, in the cache) on triplet derivatives [H^, R1]. On their
        (vv|ov) and (oo|ov) integrals dB is (vv) or (oo) only, so G+ = G- = (dB|B^), rank one in r1: the
        two-electron part goes through intermediates of T3 built once per ground state (kept in the cache; partial
        sums of this rank's triples),
            Xv^a_{l,ij} = sum_k sum_cd U^{acd}_{ijk} (lc|kd)~,   Xo^{ab}_{e,i} = sum_jk sum_c U^{abc}_{ijk} (je|kc)^,
        for U1 (opposite-spin doubles) and U0 (same-spin, Xv for i < j), and the Fock part per pass."""
        no, nv, vt = self.no, self.nv, self.vt
        hd, t2, targets = t3
        slices = _Slices(self.blocks, nv, self.space)
        layouts = [(hd, _doubles_layouts(t2['r2_abab'], None, self.cache, self.space))]
        signed = {key: _SignedTarget(ham) for _, ham, key in targets}
        acc = {key: {name: self.xp.zeros((1, no, no, nv, nv)) for name in ('ab', 'f', 'h')} for key in signed}
        # with the doubles in host memory (large molecules) and no cache to keep intermediates in, no o v^3
        # intermediates: per ordering the Fock part, the Xv share (o^3 v, rebuilt per pass) and the Xo part contracted
        # with r1 at once (_t3_ordering, as the triples correction); the rank-one factors in host memory as well
        direct = None
        if self.cache is not None and cache is None:
            direct = {key: dict(factors=_held_factors(ham.rank_one, self.space, self.cache),
                                built=_intermediate_arrays(no, nv, 'v', xp=self.xp, space=self.space), a2r={})
                      for _, ham, key in targets}
            work = self.xp.empty((4, vt, vt, vt))
        inter = cache.get(('triplet', 'X')) if cache is not None and direct is None else None
        build = inter is None and cache is not None and direct is None
        windows = []
        if build:
            # the rank-one factors from host memory with host doubles; Xo whole on the device or in page-locked host
            # memory with a device window (_kept_rows)
            a1, a2 = _held_factors(targets[0][1].rank_one, self.space, self.cache)
            ot = self.ot
            built = _intermediate_arrays(no, nv, 'v', xp=self.xp, space=self.space) | {
                'o' + n: self._kept_rows((ot, vt, vt, nv), 2) for n in '10'}
            windows = [x for x in built.values() if isinstance(x, _RowWindow)]
            owner = self._owner()
        fock_only = inter is not None or build
        u = self.xp.empty((2, vt, vt, vt))
        triples = self.triples()
        mine = [i for i in partition(len(triples), rank, size) if triples[i][0] != triples[i][2]]
        # batched once the intermediates are kept (the Fock part alone per pass); the pass that builds them and the
        # direct contraction (doubles in host memory) go one triple at a time
        nb = self._batch_size(10) if inter is not None else 1
        for batch in (self._triple_batches(mine, triples, self._batch_limit(10)) if nb > 1 else ()):
            ijks = [triples[i] for i in batch]
            ijk0 = ijks[0]
            v3 = self._triplet_t3_batch(batch, ijks, layouts, slices, cache)
            t = {}
            for order, perm in self._orderings(ijk0).items():
                if order[0] > order[1] and order not in t:
                    x = v3.transpose(0, *(1 + q for q in perm))
                    t[order] = assemble(np.empty_like(v3), [(1.0, x), (-1.0, x.transpose(0, 2, 1, 3))])
            aaa = _aaaaaa(t, ijk0, 1.0, lead=1) if len(set(ijk0)) == 3 else None
            for (i, j, k), perm in self._orderings(ijk0).items():
                ords = [tuple(x[q] for q in perm) for x in ijks]
                for key, target in signed.items():
                    self._fock_signed_batched(t, aaa, perm, (i, j, k), ords, target, acc[key])
            del v3, t, aaa
        for index in (mine if nb == 1 else ()):
            ijk = triples[index]
            for x in windows:
                x.need({owner[q] for q in ijk})
            kept = cache.get(('triplet', int(index))) if cache is not None else None
            v3 = None if kept is None else kept['t']
            if v3 is None:
                v3 = self._v(layouts, ijk, slices)
                product(v3, v3, self.inverse_gap(0.0, ijk))
                if cache is not None:
                    cache.put(('triplet', int(index)), {'t': v3})
            t = {}
            for order, perm in self._orderings(ijk).items():
                if order[0] > order[1] and order not in t:
                    x = v3.transpose(perm)
                    t[order] = assemble(np.empty_like(v3), [(1.0, x), (-1.0, x.transpose(1, 0, 2))])
            aaa = _aaaaaa(t, ijk, 1.0) if len(set(ijk)) == 3 else None
            for (i, j, k), perm in self._orderings(ijk).items():
                for key, target in signed.items():
                    if direct is not None:
                        g = direct[key]
                        self._t3_ordering(t, aaa, perm, (i, j, k), target, *g['factors'], g['built'], acc[key], work,
                                          g['a2r'])
                    else:
                        self._contract_signed(t, aaa, perm, (i, j, k), 1.0, target, slices, acc[key], fock_only)
                if build:
                    self._intermediates(t, aaa, perm, (i, j, k), a1, a2, built, u)
        if build:
            inter = {name: _finished(x) for name, x in built.items()}
            cache.put(('triplet', 'X'), inter, keep=True)
        out = {}
        for key, a in acc.items():
            if inter is not None:
                _apply_intermediates(a, inter, signed[key], self.xp)
            if direct is not None:
                _apply_intermediates(a, direct[key]['built'], signed[key])
            img = _doubles_images({name: _reduced(x, comm) for name, x in a.items()}, -1.0)[0]
            out[key] = {'aa': np.zeros((nv, no)), 'aaaa': img['aaaa'], 'abab': img['abab']}
        return out

    def _inverse_gaps(self, shifts):
        """1 / (shift_t - D3) of a batch (m, vt, vt, vt), the bits of inverse_gap per triple."""
        m = len(shifts)
        sh = self.xp.asarray(np.asarray(shifts, dtype=float)).reshape(m, 1, 1, 1)
        return reciprocal(self.xp.empty((m,) + self.dabc.shape), sh, self.dabc)

    def _triplet_t3_batch(self, batch, ijks, layouts, slices, cache):
        """The singlet ground-state -V/D3 of a batch (t3_term's v3), (m, vt, vt, vt): kept ones from the cache (key
        ('triplet', index)), the others built together and stored."""
        m, vt, xp = len(batch), self.vt, self.xp
        got = [cache.get(('triplet', i)) if cache is not None else None for i in batch]
        miss = [t for t, g in enumerate(got) if g is None]
        out = xp.empty((m, vt, vt, vt))
        if miss:
            sub = [ijks[t] for t in miss]
            v = self._v_batched(layouts, sub, slices)
            product(v, v, self._inverse_gaps([0.0 + sum(self.eo[x] for x in ijk) for ijk in sub]))
            if len(miss) == m:
                out = v
            else:
                for n, t in enumerate(miss):
                    out[t] = v[n]
        for t, g in enumerate(got):
            if g is not None:
                out[t] = g['t']
            elif cache is not None:
                cache.put(('triplet', batch[t]), {'t': out[t].copy()})
        return out

    def _aabaab_batched(self, sources, ijks, slices, gap=None):
        """_aabaab of a batch (one block triple, one pattern), stacks (m, vt, vt, vt) keyed as for the batch's first
        triple: the matches of orderings and permutations decided on it (the same for every triple of the pattern), the
        pair-form products of all the batch's triples in one batched call per kind; times gap (m, vt, vt, vt) when
        given (the antisymmetrization and the product in one pass on a device)."""
        vt, m, ijk = self.vt, len(ijks), ijks[0]
        x3 = {}
        for z in range(3):
            x, y = (ijk[q] for q in range(3) if q != z)
            if x != y:
                x3.setdefault((x, y, ijk[z]), self.xp.zeros((m,) + (vt,) * 3))
        for pqr, operm in self._orderings(ijk).items():
            pqrs = [tuple(t[q] for q in operm) for t in ijks]
            made = {}
            for target, out in x3.items():
                for perm, inv in PAIR_PERMUTATIONS:
                    if tuple(target[q] for q in perm) != pqr:
                        continue
                    spins = tuple((0, 0, 1)[q] for q in perm)
                    terms = []
                    for n, src in enumerate(sources):
                        xk, gk, sign = src.choice(spins)
                        if (n, xk, gk) not in made:
                            made[(n, xk, gk)] = src.difference_batched(xk, gk, pqrs, ijks, slices)
                        terms.append((sign, made[(n, xk, gk)]))
                    # out += (sum of the terms)^T: one kernel on a device, no combined array (the same bits)
                    add_sum(out, terms, (0, *(1 + q for q in inv)))
        if gap is None:
            return {o: assemble(np.empty_like(x), [(1.0, x), (-1.0, x.transpose(0, 2, 1, 3))]) for o, x in x3.items()}
        return {o: antisymmetrized_product(np.empty_like(x), x, (0, 2, 1, 3), gap) for o, x in x3.items()}

    def _contract_batched(self, u, ords, less, live1, live0, targets, slices, acc):
        """_contract for a batch: u (2, m, n, vt, vt, vt) holds U1, U0 of one ordering per triple, ords the ordering
        (i, j, k) of each triple, less whether i < j (the same for the batch); the images added by scatter_add in batch
        order."""
        nv, no, vt = self.nv, self.no, self.vt
        m, n = u.shape[1], u.shape[2]
        for kind, ham, key in targets:
            a = acc[key]
            if kind == 'B1':
                ovov = slices.oo(ham, 'c_ovov')
                for live, x in ((live1, u[0]), (live0, u[1])):
                    if live:
                        out = gemm_batched(np.empty_like(x, shape=(m, n * vt, 1)),
                                           [x[t].reshape(n * vt, vt * vt) for t in range(m)],
                                           [ovov[j, k].reshape(vt * vt, 1) for _, j, k in ords])
                        scatter_add(a['y1'], [a['y1'][:, :vt, i] for i, _, _ in ords], 0.5, out.reshape(m, n, vt))
                continue
            vvov, ooov, fov = slices.get(ham, 'c_vvov', ords[0]), slices.oo(ham, 'c_ooov'), slices.fov(ham)
            for live, x, name, sign, vir in ((live1, u[0], 'ab', -1.0, True), (live0, u[1], 'h', 1.0, less)):
                if not live:
                    continue
                y = a['ab'] if name == 'ab' else a['f']
                rows = [x[t].reshape(n * vt * vt, vt) for t in range(m)]
                if vir:
                    out = gemm_batched(np.empty_like(x, shape=(m, n * vt, nv)),
                                       [x[t].reshape(n * vt, vt * vt) for t in range(m)], [vvov[k] for _, _, k in ords])
                    scatter_add(_device(y), [y[:, i, j, :vt] for i, j, _ in ords], 1.0, out.reshape(m, n, vt, nv))
                    out = gemm_batched(np.empty_like(x, shape=(m, n * vt * vt, 1)), rows,
                                       [fov[k].reshape(vt, 1) for _, _, k in ords])
                    scatter_add(_device(y), [y[:, i, j, :vt, :vt] for i, j, _ in ords], 0.5, out.reshape(m, n, vt, vt))
                out = gemm_batched(np.empty_like(x, shape=(m, n * vt * vt, no)), rows, [ooov[j, k] for _, j, k in ords])
                scatter_add(_device(a[name]), [a[name][:, i, :, :vt, :vt].transpose(0, 2, 3, 1) for i, _, _ in ords],
                            sign, out.reshape(m, n, vt, vt, no))

    def _fock_signed_batched(self, t, aaa, perm, ijk, ords, target, acc):
        """The Fock part of _contract_signed (fock_only, parity +1) for a batch: t, aaa stacks keyed as for the
        batch's first triple, ijk its ordering, ords the ordering of every triple."""
        vt = self.vt
        i, j, k = ijk
        sh = target.parity
        m = len(ords)
        x = self.xp.empty((m,) + (vt,) * 3)
        a_aaa = None if aaa is None else (aaa, _sign(perm))
        for name, item, axes, factor, cf in (('ab', _aab(t, i, k, j), (0, 2, 1), 1.0, 1.0),
                                             ('ab', _aab(t, j, k, i), (2, 0, 1), 1.0, sh),
                                             ('h', a_aaa, (0, 1, 2), 1.0, 1.0),
                                             ('h', _aab(t, i, j, k), (0, 1, 2), 1.0, sh)):
            same = name == 'h'
            if (same and not i < j) or not _combine(x, [(item, axes, factor)], lead=1):
                continue
            y = acc['f'] if same else acc['ab']
            fov = target.fov
            out = gemm_batched(np.empty_like(x, shape=(m, vt * vt, 1)), [x[e].reshape(vt * vt, vt) for e in range(m)],
                               [fov[c][:vt].reshape(vt, 1) for _, _, c in ords])
            scatter_add(y, [y[0, a, b, :vt, :vt] for a, b, _ in ords], 0.5 * cf, out.reshape(m, vt, vt))

    def _intermediates(self, t, aaa, perm, ijk, a1, a2, built, u):
        """Add one ordering (i, j, k) of the singlet ground-state T3 (aabaab arrays t, aaaaaa aaa) to the T3 term's
        intermediates Xv^a_{l,ij} += sum_cd U^{acd} (lc|kd)~, Xo^{ab}_{e,i} += sum_c U^{abc} (je|kc)^ of U1 and U0
        (Xv for U0 only at i < j); u a (2, vt, vt, vt) work array."""
        nv, vt = self.nv, self.vt
        i, j, k = ijk
        live1 = _combine(u[0], [(_aab(t, i, k, j), (0, 2, 1)), (_aab(t, j, k, i), (2, 0, 1))])
        parts = [(_aab(t, i, j, k), (0, 1, 2))] + ([((aaa, _sign(perm)), (0, 1, 2))] if aaa is not None else [])
        live0 = _combine(u[1], parts)
        for live, x, name, vir in ((live1, u[0], '1', True), (live0, u[1], '0', i < j)):
            if not live:
                continue
            if vir:
                built['v' + name][i, j] += np.matmul(x.reshape(vt, vt * vt), a1[k])
            _into(built['o' + name][i], 1.0, np.matmul(x.reshape(vt * vt, vt), a2[j, k]).reshape(vt, vt, nv))

    def _t3_ordering(self, t, aaa, perm, ijk, target, a1, a2, built, acc, work, a2r):
        """One ordering (i, j, k) of the singlet ground-state T3 on a triplet [H^, R1]: the Fock part of its B2 image
        (_contract_signed's, fock_only), its share of the rank-one intermediates Xv (_intermediates'), and its Xo part
        contracted with r1 at once, sum_e (U a2[j, k])_{ab,e} r_em = U (a2[j, k] r1) (no o v^3 intermediates), from
        the four pieces A = t_aab^{acb}_{ikj}, B = t_aab^{cab}_{jki} (U1 = A + B), C = t_aab_{ijk}, D = t_aaa
        (U0 = C + D), each made once; work a (4, vt, vt, vt) array, a2r a cache of a2[j, k] r1. With a triples space
        the triple's indices run over it, the free doubles index over every orbital."""
        vt = self.vt
        i, j, k = ijk
        sh, fov = target.parity, target.fov[k][:vt]
        pieces = []
        for n, (item, axes) in enumerate(((_aab(t, i, k, j), (0, 2, 1)), (_aab(t, j, k, i), (2, 0, 1)),
                                          (_aab(t, i, j, k), (0, 1, 2)),
                                          (None if aaa is None else (aaa, _sign(perm)), (0, 1, 2)))):
            pieces.append(work[n] if _combine(work[n], [(item, axes)]) else None)
        a, b, c, d = pieces
        # Fock part: opposite spins 1/2 (A + sh B) f_k, same spins (i < j) 1/2 (D + sh C) f_k
        for x, factor, name, use in ((a, 1.0, 'ab', True), (b, sh, 'ab', True), (d, 1.0, 'f', i < j),
                                     (c, sh, 'f', i < j)):
            if x is not None and use:
                _into(acc[name][0, i, j, :vt, :vt], 0.5 * factor,
                      np.matmul(x.reshape(vt * vt, vt), fov).reshape(vt, vt))
        for x, y, name, vir in ((a, b, '1', True), (c, d, '0', i < j)):
            if x is None and y is None:
                continue
            if x is None or y is None:
                u = x if y is None else y
            else:
                u = accumulate(x, [(1.0, y)])
            if vir:
                built['v' + name][i, j] += np.matmul(u.reshape(vt, vt * vt), a1[k])
            if (j, k) not in a2r:
                a2r[(j, k)] = np.matmul(a2[j, k], target.r1)
            y = np.matmul(u.reshape(vt * vt, vt), a2r[(j, k)]).reshape(vt, vt, -1).transpose(2, 0, 1)
            # opposite spins: -sh Xo1 r1 into Y; same spins: +Xo0 r1 into H (_apply_intermediates' signs)
            if name == '1':
                _into(acc['ab'][0, i, :, :vt, :vt], -sh, y)
            else:
                _into(acc['h'][0, i, :, :vt, :vt], 1.0, y)

    def _aabaab(self, sources, ijk, slices):
        """{(x, y, z): t_aab^{abc}_{xyz}} of W summed over the sources, the beta electron at each index of the triple
        (x, y the other two in triple order); the pair-form products are made per ordering and added at once."""
        vt = self.vt
        x3 = {}
        for z in range(3):
            x, y = (ijk[q] for q in range(3) if q != z)
            if x != y:
                x3.setdefault((x, y, ijk[z]), self.xp.zeros((vt,) * 3))
        combined = self.xp.empty((vt,) * 3)
        for pqr in self._orderings(ijk):
            made = {}
            for target, out in x3.items():
                for perm, inv in PAIR_PERMUTATIONS:
                    if tuple(target[q] for q in perm) != pqr:
                        continue
                    spins = tuple((0, 0, 1)[q] for q in perm)
                    terms = []
                    for n, src in enumerate(sources):
                        xk, gk, sign = src.choice(spins)
                        if (n, xk, gk) not in made:
                            # f - g of each product once, in the GEMMs' layout
                            f, g = src.product(xk, gk, pqr, ijk, slices)
                            made[(n, xk, gk)] = accumulate(f, [(-1.0, g)])
                        terms.append((sign, made[(n, xk, gk)]))
                    # the sources added in the products' layout, then one transposed (strided) pass
                    accumulate(out, [(1.0, assemble(combined, terms).transpose(inv))])
        return {o: assemble(np.empty_like(x), [(1.0, x), (-1.0, x.transpose(1, 0, 2))]) for o, x in x3.items()}

    def _left_aabaab(self, ham, lay, s, ijk, keys, slices):
        """{(x, y, z): v_aab^{abc}_{xyz}} of a left vector of parity s on H^ (the left triples <L1 + L2| [H^, tau_3]|0>,
        alpha at x, y and beta at z) for the keys of _aabaab, in pair form: v_aab = Y(aab) - Y(aab)^{bac},
            Y(s1 s2 s3)^{abc}_{ijk} = P [1/2 l(s1)_ai (jb|kc) + 1/2 f_jb L2(s1 s3)^{ac}_{ik}
                                         + sum_d L2(s1 s3)^{ad}_{ik} (dc|jb) - sum_l L2(s1 s3)^{ac}_{il} (kl|jb)],
        P the six simultaneous permutations of (a,i,s1), (b,j,s2), (c,k,s3); l(beta) = s l1, L2 alike = l2_aaaa / 2
        (beta: times s), opposite = l2_abab (beta first: times s). lay = (l1 (occ, vir), {'aa', 'ab'}: l2 (i, k, a, c),
        the same as [i](a, c, l)). Per ordering of the triple one v^4 and one o v^3 GEMM for each of l2_aaaa and
        l2_abab, made once and added to every key (equal to the spin-block left lists)."""
        nv, no = self.nv, self.no
        l1, l2, l2o = lay
        vvov, ooov, ovov, fov = (slices.get(ham, 'c_vvov', ijk), slices.oo(ham, 'c_ooov'), slices.oo(ham, 'c_ovov'),
                                 slices.fov(ham))
        spins = (0, 0, 1)
        out = {key: self.xp.zeros((nv,) * 3) for key in keys}
        combined = self.xp.empty((nv,) * 3)
        for pqr in self._orderings(ijk):
            made = None
            for key, acc in out.items():
                for perm, inv in PAIR_PERMUTATIONS:
                    if tuple(key[x] for x in perm) != pqr:
                        continue
                    if made is None:
                        made = self._left_products(l1, l2, l2o, pqr, vvov, ooov, ovov, fov)
                    sx, sz = spins[perm[0]], spins[perm[2]]
                    t = 'aa' if sx == sz else 'ab'
                    f = (s if sx else 1.0) * (0.5 if sx == sz else 1.0)
                    # added in the products' layout, then one transposed (strided) pass
                    assemble(combined, [(f, made[t]), (0.5 * (s if sx else 1.0), made['l1'])])
                    accumulate(acc, [(1.0, combined.transpose(inv))])
        return {key: assemble(np.empty_like(x), [(1.0, x), (-1.0, x.transpose(1, 0, 2))]) for key, x in out.items()}

    def _left_products(self, l1, l2, l2o, pqr, vvov, ooov, ovov, fov):
        """The left pair-form pieces of one ordering (i, j, k) = pqr, axes (a, b, c): for each l2 block t,
        1/2 f_jb L^{ac}_{ik} + sum_d L^{ad}_{ik} (dc|jb) - sum_l L^{ac}_{il} (kl|jb), and l_ai (jb|kc)."""
        nv, no = self.nv, self.no
        i, j, k = pqr
        made = {'l1': l1[i][:, None, None] * ovov[j, k][None]}
        # work arrays on the host; a device keeps fresh arrays
        work = (np.empty((nv, nv, nv)), np.empty((nv, nv, nv))) if self.xp is np else None
        for t in ('aa', 'ab'):
            if work is None:
                h = np.matmul(l2[t][i, k], vvov[j].T).reshape(nv, nv, nv)
                h -= np.matmul(l2o[t][i].reshape(nv * nv, no), ooov[k, j].T).reshape(nv, nv, nv)
            else:
                h = _matmul_into(work[0], l2[t][i, k], vvov[j].T)
                h -= _matmul_into(work[1], l2o[t][i].reshape(nv * nv, no), ooov[k, j].T)
            outer = l2[t][i, k][:, None, :] * fov[j][None, :, None]
            made[t] = assemble(outer, [(0.5, outer), (1.0, h.transpose(0, 2, 1))])
        return made

    def _contract(self, u, ijk, live1, live0, targets, slices, acc):
        """B1/B2 images of U1 = u[0], U0 = u[1] (stacked orders) of one ordering (i, j, k) (on the triples space; the
        images' free doubles index over every orbital)."""
        nv, no, vt, n = self.nv, self.no, self.vt, u.shape[1]
        i, j, k = ijk
        for kind, ham, key in targets:
            a = acc[key]
            if kind == 'B1':
                ovov = slices.oo(ham, 'c_ovov')[j, k].reshape(vt * vt)
                for live, x in ((live1, u[0]), (live0, u[1])):
                    if live:
                        _into(a['y1'][:, :vt, i], 0.5, np.matmul(x.reshape(n, vt, vt * vt), ovov))
                continue
            vvov, ooov, fov = slices.get(ham, 'c_vvov', ijk)[k], slices.oo(ham, 'c_ooov')[j, k], slices.fov(ham)[k]
            for live, x, name, sign, vir in ((live1, u[0], 'ab', -1.0, True), (live0, u[1], 'h', 1.0, i < j)):
                if not live:
                    continue
                y = a['ab'] if name == 'ab' else a['f']
                if vir:
                    _into(y[:, i, j, :vt], 1.0, np.matmul(x.reshape(n * vt, vt * vt), vvov).reshape(n, vt, nv))
                    _into(y[:, i, j, :vt, :vt], 0.5, np.matmul(x.reshape(n, vt * vt, vt), fov).reshape(n, vt, vt))
                _into(a[name][:, i, :, :vt, :vt], sign, np.matmul(x.reshape(n * vt * vt, vt), ooov).reshape(
                    n, vt, vt, no).transpose(0, 3, 1, 2))

    def correction(self, right, left, omega0, ground, comm, rank, size, nmom, release=False):
        """TriplesCorrection.run for a triplet state (same arguments and output): per unique triple, u from the pair
        form of the right sources, v from the pair form of the left vector (_left_aabaab), the aaaaaa blocks of both
        from their aabaab ones, their moments summed per triple in order, and the doubles image of the singlet T3
        under the triplet [H^, R1]."""
        slices = _Slices(self.blocks, self.nv)
        state = self._correction_setup(right, left, omega0, ground, nmom)
        if release:
            _release(right)
        triples = self.triples()
        for index in partition(len(triples), rank, size):
            self._correction_triple(state, index, triples[index], slices)
        _drop_layouts(state, self.cache)
        return self._correction_finish(state, comm)

    def _correction_setup(self, right, left, omega0, ground, nmom, memo=None):
        """The per-run state of correction (pair sources, left layouts, accumulators and T3 intermediates); memo:
        shared doubles layouts."""
        self._full_space('the triples correction')
        nv, no = self.nv, self.no
        lham, lvec = left
        cache = self.cache
        lay = {t: _left_layouts(lvec[f'l2_{b}'], cache) for t, b in (('aa', 'aaaa'), ('ab', 'abab'))}
        state = dict(prepared=[_PairSource(ham, vec, -1.0, memo, cache) for ham, vec in right], lham=lham,
                     llay=(lvec['l1_aa'], {t: v[0] for t, v in lay.items()}, {t: v[1] for t, v in lay.items()}),
                     omega0=omega0, nmom=nmom, ground=None, acc=None, addends=[])
        if ground is not None:
            # the singlet ground-state T3 from its spin-adapted V; its doubles image under the triplet [H^, R1]: the
            # Fock part per triple, the two-electron part through the rank-one intermediates (t3_term's)
            hd, t2, hr = ground
            # the (vir vir|occ vir) part of the T3 image is contracted with r1 per ordering (no o v^3 intermediates)
            built = _intermediate_arrays(no, nv, 'v', xp=self.xp)
            state['ground'] = dict(layouts=[(hd, _doubles_layouts(t2['r2_abab'], memo, cache))],
                                   target=_SignedTarget(hr),
                                   factors=_held_factors(hr.rank_one, None, cache), built=built, a2r={},
                                   work=self.xp.empty((4, nv, nv, nv)))
            state['acc'] = {name: self.xp.zeros((1, no, no, nv, nv)) for name in ('ab', 'f', 'h')}
        return state

    def _correction_triple(self, state, index, ijk, slices, vt3=None):
        """One unique triple of correction; vt3: the ground-state V of the triple (unscaled, not changed) when the
        caller shares it with the singlet correction (TriplesCorrection.run_pair), else built here."""
        if ijk[0] == ijk[2]:
            return
        weight = {'aabaab': 2 * TRIPLE_WEIGHT['aabaab'], 'aaaaaa': 6 * TRIPLE_WEIGHT['aaaaaa']}
        dinv = self.inverse_gap(state['omega0'], ijk)
        u = self._aabaab(state['prepared'], ijk, slices)
        v = self._left_aabaab(state['lham'], state['llay'], -1.0, ijk, list(u), slices)
        if len(set(ijk)) == 3:
            # the aaaaaa block A = sum_o sign_o C(t_o) is invariant under cyclic virtual permutations and the
            # denominator symmetric, so sum A(u) A(v) f = 3 sum_o sign_o sum u_o A(v) f: no A(u)
            av = _aaaaaa(v, ijk, -1.0)
            sign = {}
            for x, y, z in (ijk, ijk[1:] + ijk[:1], ijk[2:] + ijk[:2]):
                sign[(x, y, z) if (x, y, z) in u else (y, x, z)] = 1.0 if (x, y, z) in u else -1.0
            pairs = [(1.0, u[o], assemble(np.empty_like(av), [(weight['aabaab'], v[o]),
                                                             (3 * weight['aaaaaa'] * sign[o], av)]))
                     for o in u]
        else:
            pairs = [(weight['aabaab'], u[o], v[o]) for o in u]
        state['addends'].append((int(index), _moments(pairs, dinv, state['nmom'])))
        g = state['ground']
        if g is not None:
            gap = self.inverse_gap(0.0, ijk)
            if vt3 is None:
                v3 = self._v(g['layouts'], ijk, slices)
                product(v3, v3, gap)
            else:
                v3 = product(np.empty_like(vt3), vt3, gap)
            t = {}
            for order, perm in self._orderings(ijk).items():
                if order[0] > order[1] and order not in t:
                    x = v3.transpose(perm)
                    t[order] = assemble(np.empty_like(v3), [(1.0, x), (-1.0, x.transpose(1, 0, 2))])
            aaa = _aaaaaa(t, ijk, 1.0) if len(set(ijk)) == 3 else None
            a1, a2 = g['factors']
            for (i, j, k), perm in self._orderings(ijk).items():
                self._t3_ordering(t, aaa, perm, (i, j, k), g['target'], a1, a2, g['built'], state['acc'], g['work'],
                                  g['a2r'])

    def _correction_finish(self, state, comm):
        """(moments, T3 doubles image) of correction from the ranks' partial results."""
        d2, acc = None, state['acc']
        if acc is not None:
            _apply_intermediates(acc, state['ground']['built'], state['ground']['target'])
            img = _doubles_images({name: _reduced(x, comm) for name, x in acc.items()}, -1.0)[0]
            d2 = {spin: img[spin] for spin in ('aaaa', 'abab')}
        return ordered_sum(_host_addends(state['addends']), comm, shape=(state['nmom'],)), d2

    def _contract_signed(self, t, aaa, perm, ijk, s, target, slices, acc, fock_only=False):
        """B2 image of one ordering (i, j, k) of a triple of parity s on a triplet derivative [H^, R1] (its Fock part
        alone with fock_only): its integrals g(s2 s3) = (dB|B^) e2 + (B^|dB) e3 (e = the parity on a beta electron)
        take G+ = (dB|B^) + (B^|dB) or G- = (dB|B^) - (B^|dB) per spin pattern of the third pair, so the parts of U1
        and U0 are contracted apart (the triple on the triples space, the free doubles index over every orbital)."""
        nv, no, vt = self.nv, self.no, self.vt
        i, j, k = ijk
        sh = target.parity
        x = self.xp.empty((vt,) * 3)
        fov = target.fov[k][:vt]
        # (part, axes, factor, integrals, integral sign, Fock sign): U1 = A + B (third pair alpha, beta), U0 = D + C
        a_aaa = None if aaa is None else (aaa, _sign(perm))
        for name, item, axes, factor, gk, cg, cf in (('ab', _aab(t, i, k, j), (0, 2, 1), 1.0, '-', sh, 1.0),
                                                      ('ab', _aab(t, j, k, i), (2, 0, 1), s, '+', sh, sh),
                                                      ('h', a_aaa, (0, 1, 2), 1.0, '+', 1.0, 1.0),
                                                      ('h', _aab(t, i, j, k), (0, 1, 2), 1.0, '-', 1.0, sh)):
            if not _combine(x, [(item, axes, factor)]):
                continue
            same = name == 'h'
            if not same or i < j:
                y = acc['f'] if same else acc['ab']
                _into(y[0, i, j, :vt, :vt], 0.5 * cf, np.matmul(x.reshape(vt * vt, vt), fov).reshape(vt, vt))
            if fock_only:
                continue
            ham = target.g[gk]
            vvov, ooov = slices.get(ham, 'c_vvov', ijk)[k], slices.oo(ham, 'c_ooov')[j, k]
            if not same or i < j:
                _into(y[0, i, j, :vt], cg, np.matmul(x.reshape(vt, vt * vt), vvov))
            sign = cg if same else -cg
            _into(acc[name][0, i, :, :vt, :vt], sign, np.matmul(x.reshape(vt * vt, vt), ooov).reshape(
                vt, vt, no).transpose(2, 0, 1))


class _PairSource:
    """One source (H', X2) of the folded triples in pair form (TripletTriples): X2(s1 s2) and g(s2 s3) per spin
    pattern, and their products per ordering of a triple; space: the triples space (TriplesPass), None for all."""

    def __init__(self, ham, vec, s, memo=None, cache=None, space=None):
        self.parity = s / ham.parity
        ab = _doubles_layouts(vec['r2_abab'], memo, cache, space)
        # alike spins: any X with X - X^{ba} = X_aaaa (a singlet's X_abab, else X_aaaa / 2)
        self.x = {'ab': ab, 'aa': ab if self.parity > 0 else _doubles_layouts(0.5 * vec['r2_aaaa'], None, cache,
                                                                                    space)}
        self.signed = ham.parity < 0
        if self.signed:
            if ham.rank_one is None:
                raise ValueError('a Hamiltonian of parity -1 must be the derivative along a triplet R1')
            self.g = _signed_integrals(ham)
            # G+- = (dB|B^) +- (B^|dB): the first is rank one in r1 on the (vir vir|vir occ) slices (dB_bd =
            # -sum_l r_bl B_ld), the second gets its own slices; both are made once per ordering for both signs
            db, bh = ham.pairs['aaaa'][0]
            no = ham.no
            self.second = DFHamiltonian(ham.f, {'abab': [(bh, db)]}, no)
            self.r1, self.bov = ham.rank_one['r1'], ham.rank_one['vv']
            self.bvo = contiguous(bh[:, no:, :no])
            self.z, self.parts = {}, (None, None)
        else:
            self.g = {None: ham}

    def choice(self, spins):
        """(doubles kind, integral kind, sign) of X2(s1 s2) g(s2 s3) for spins (s1, s2, s3), beta = 1."""
        s1, s2, s3 = spins
        xk = 'aa' if (s1 == s2 and self.parity < 0) else 'ab'
        sign = self.parity if s1 else 1.0
        if not self.signed:
            return xk, None, sign
        e2, e3 = (-1.0 if s2 else 1.0), (-1.0 if s3 else 1.0)
        return xk, ('+' if e2 == e3 else '-'), sign * e2

    def product(self, xk, gk, pqr, ijk, slices):
        """(sum_d X^{ad}_{pq} (bd|cr), sum_l X^{ab}_{pl} (lq|cr)), axes (a, b, c); W takes their difference."""
        p, q, r = pqr
        xpq, xo = self.x[xk]
        vt, nv, no = xpq.shape[-2], xpq.shape[-1], xo.shape[-1]
        ham = self.g[gk]
        wo = slices.oo(ham, 'w_vooo')
        g = np.matmul(xo[p].reshape(vt * vt, no), wo[q, r]).reshape(vt, vt, vt)
        if not self.signed:
            wv = slices.get(ham, 'w_vvvo', ijk)
            return np.matmul(xpq[p, q], wv[r].reshape(nv, vt * vt)).reshape(vt, vt, vt), g
        p1, p2 = self.parts[1] if self.parts[0] == (xk, pqr) else (None, None)
        if p1 is None:
            p1, p2 = self._parts(xpq[p, q], r, ijk, slices)
            self.parts = ((xk, pqr), (p1, p2))
        return assemble(np.empty_like(p1), [(1.0, p1), (1.0 if gk == '+' else -1.0, p2)]), g

    def product_batched(self, xk, gk, pqrs, ijks, slices):
        """product for a batch: the orderings pqrs of the triples ijks (one block triple), stacks (m, vt, vt, vt)."""
        xpq, xo = self.x[xk]
        vt, nv, no = xpq.shape[-2], xpq.shape[-1], xo.shape[-1]
        ham = self.g[gk]
        m = len(pqrs)
        wo = slices.oo(ham, 'w_vooo')
        g = gemm_batched(np.empty_like(wo, shape=(m, vt * vt, vt)), [xo[p].reshape(vt * vt, no) for p, _, _ in pqrs],
                         [wo[q, r] for _, q, r in pqrs]).reshape(m, vt, vt, vt)
        if not self.signed:
            wv = slices.get(ham, 'w_vvvo', ijks[0])
            f = gemm_batched(np.empty_like(wo, shape=(m, vt, vt * vt)), [xpq[p, q] for p, q, _ in pqrs],
                             [wv[r].reshape(nv, vt * vt) for _, _, r in pqrs]).reshape(m, vt, vt, vt)
            return f, g
        key = (xk, tuple(pqrs))
        p1, p2 = self.parts[1] if self.parts[0] == key else (None, None)
        if p1 is None:
            p1, p2 = self._parts_batched([xpq[p, q] for p, q, _ in pqrs], [r for _, _, r in pqrs], ijks, slices)
            self.parts = (key, (p1, p2))
        return assemble(np.empty_like(p1), [(1.0, p1), (1.0 if gk == '+' else -1.0, p2)]), g

    def difference_batched(self, xk, gk, pqrs, ijks, slices):
        """f - g of product_batched, one stack (m, vt, vt, vt): the bits of accumulate(f, [(-1, g)]) off a device; on a
        device g is taken from f within its GEMM (beta = 1; the GEMM's rounding of f - g, no g array and no pass)."""
        xpq, xo = self.x[xk]
        if not _folds(xpq):
            f, g = self.product_batched(xk, gk, pqrs, ijks, slices)
            return accumulate(f, [(-1.0, g)])
        vt, nv, no = xpq.shape[-2], xpq.shape[-1], xo.shape[-1]
        ham = self.g[gk]
        m = len(pqrs)
        wo = slices.oo(ham, 'w_vooo')
        if not self.signed:
            wv = slices.get(ham, 'w_vvvo', ijks[0])
            f = gemm_batched(np.empty_like(wo, shape=(m, vt, vt * vt)), [xpq[p, q] for p, q, _ in pqrs],
                             [wv[r].reshape(nv, vt * vt) for _, _, r in pqrs])
        else:
            key = (xk, tuple(pqrs))
            p1, p2 = self.parts[1] if self.parts[0] == key else (None, None)
            if p1 is None:
                p1, p2 = self._parts_batched([xpq[p, q] for p, q, _ in pqrs], [r for _, _, r in pqrs], ijks, slices)
                self.parts = (key, (p1, p2))
            f = assemble(np.empty_like(p1), [(1.0, p1), (1.0 if gk == '+' else -1.0, p2)])
        gemm_batched(f.reshape(m, vt * vt, vt), [xo[p].reshape(vt * vt, no) for p, _, _ in pqrs],
                     [wo[q, r] for _, q, r in pqrs], alpha=-1.0, beta=1.0)
        return f.reshape(m, vt, vt, vt)

    def _parts_batched(self, xs, rs, ijks, slices):
        """_parts for a batch: xs the X^{ad} of each triple, rs its r; stacks (m, vt, vt, vt)."""
        (vt, nv), no, m = xs[0].shape, self.r1.shape[1], len(xs)
        for r in rs:
            if r not in self.z:
                self.z[r] = contiguous(np.tensordot(self.bov, self.bvo[:, :vt, r], axes=(0, 0)).transpose(
                    1, 0, 2)).reshape(nv, no * vt)
        t = gemm_batched(np.empty_like(xs[0], shape=(m, vt, no * vt)), xs, [self.z[r] for r in rs])
        p1 = np.matmul(self.r1[:vt], t.reshape(m * vt, no, vt)).reshape(m, vt, vt, vt)
        p1 *= -1.0
        wv = slices.get(self.second, 'w_vvvo', ijks[0])
        p2 = gemm_batched(np.empty_like(xs[0], shape=(m, vt, vt * vt)), xs,
                          [wv[r].reshape(nv, vt * vt) for r in rs]).reshape(m, vt, vt, vt)
        return p1, p2

    def _parts(self, x, r, ijk, slices):
        """(P1, P2) of sum_d X^{ad} G(bd|cr) for G = (dB|B^) + e (B^|dB): P1 = -sum_l r_bl sum_d X^{ad} Z_r^{dlc},
        Z_r^{dlc} = sum_Q B^Q_ld B^^Q_cr (two o v^3 GEMMs), P2 the (B^|dB) GEMM; x (a, d): a on the triples space."""
        (vt, nv), no = x.shape, self.r1.shape[1]
        if r not in self.z:
            # kept for every r (o^2 v^2 in all): each costs o v^2 naux, about one v^4 GEMM
            self.z[r] = contiguous(np.tensordot(self.bov, self.bvo[:, :vt, r], axes=(0, 0)).transpose(
                1, 0, 2)).reshape(nv, no * vt)
        t = np.matmul(x, self.z[r]).reshape(vt, no, vt)
        p1 = np.matmul(self.r1[:vt], t)
        p1 *= -1.0
        wv = slices.get(self.second, 'w_vvvo', ijk)
        p2 = np.matmul(x, wv[r].reshape(nv, vt * vt)).reshape(vt, vt, vt)
        return p1, p2


class _SignedTarget:
    """A triplet derivative [H^, R1] as a target of the pair-form back-contractions: G+ = (dB|B^) + (B^|dB),
    G- = (dB|B^) - (B^|dB) (its opposite-spin block), the alpha Fock block, the parity on a beta electron and r1."""

    def __init__(self, ham):
        if ham.rank_one is None or ham.parity > 0:
            raise ValueError('a signed target is the derivative along a triplet R1')
        self.parity, self.r1 = ham.parity, ham.rank_one['r1']
        self.g = _signed_integrals(ham)
        self.fov = ham.f['aa'][:ham.no, ham.no:]


class _Slices:
    """Integral slices of the singlet kernel per Hamiltonian: per occupied index k (by block, the blocks of the
    current triple kept) 'w_vvvo'[k] = (bd|ck) as (d, bc) and 'c_vvov'[k] = (db|kc) as (bc, d); whole (o^3 v, o^2 v^2)
    'w_vooo'[j, k] = (lj|ck) as (l, c), 'c_ooov'[i, k] = (il|kc) as (c, l), 'c_ovov'[j, k] = (jb|kc) as (b, c). With
    a triples space (ot, vt) the indices of the triple (j, k above; b, c except the summed d of 'w_vvvo' and 'c_vvov')
    run over the space, the summed l, d over every orbital."""

    def __init__(self, blocks, nv, space=None):
        self.blocks, self.nv, self.store, self.space = blocks, nv, {}, space
        self.vt = nv if space is None else space[1]
        self.owner = np.empty(blocks[-1].stop if blocks else 0, dtype=int)
        for b, blk in enumerate(blocks):
            self.owner[blk] = b

    def get(self, ham, kind, ijk):
        """{k: slice} of the blocks holding ijk (blocks of other triples dropped)."""
        need = {int(self.owner[x]) for x in ijk}
        for key in [key for key in self.store if key[1] == kind and key[0] is ham and key[2] not in need]:
            del self.store[key]
        out = {}
        for b in need:
            key = (ham, kind, b)
            if key not in self.store:
                self.store[key] = _block_slices(ham, kind, self.blocks[b], self.nv, self.vt)
            blk = self.blocks[b]
            out.update({k: self.store[key][k - blk.start] for k in range(blk.start, blk.stop)})
        return out

    def oo(self, ham, kind):
        key = (ham, kind, None)
        if key not in self.store:
            self.store[key] = _occupied_slices(ham, kind, self.nv, self.space)
        return self.store[key]

    def fov(self, ham):
        o = slice(0, ham.no if self.space is None else self.space[0])
        return ham.f['aa'][o, ham.no:ham.no + self.vt]


def series(moments, omega, omega0):
    """f(w) and f'(w) from the moments about w0."""
    x = omega - omega0
    f = sum(m * (-x) ** n for n, m in enumerate(moments))
    df = sum(-n * m * (-x) ** (n - 1) for n, m in enumerate(moments) if n)
    return f, df


def singlet_block(no, nv, nt=None):
    """Occupied indices per integral block of the singlet kernel: the slices of three blocks (the indices of one
    triple) for SINGLET_SLICES kinds within DF_CC_INTEGRAL_CACHE_GB; nt: the virtuals of a triples space (slices of
    nv nt^2 per index), None for nv."""
    size = nv ** 3 if nt is None else max(1, nv * nt * nt)
    return max(1, min(no, int(DF_CC_INTEGRAL_CACHE_GB * 1e9 / (3 * SINGLET_SLICES * 8 * size))))


def contravariant(t, out=None):
    """u = 4 t_abc - 2 (t_acb + t_cba + t_bac) + t_bca + t_cab of one v^3 triples array."""
    return assemble(np.empty_like(t) if out is None else out,
                    [(4.0, t), (-2.0, t.transpose(0, 2, 1)), (-2.0, t.transpose(2, 1, 0)), (-2.0, t.transpose(1, 0, 2)),
                     (1.0, t.transpose(1, 2, 0)), (1.0, t.transpose(2, 0, 1))])


def _aabaab_orderings(ijk):
    """[((i, j, k), pair permutation)]: the distinct orderings of a triple with i < j (the aabaab triples it holds),
    each with the permutation that takes the triple's V to that ordering (V_(i,j,k) = V.transpose(perm))."""
    out = {}
    for perm, _ in PAIR_PERMUTATIONS:
        order = tuple(ijk[x] for x in perm)
        if order[0] < order[1]:
            out.setdefault(order, perm)
    return list(out.items())


def _aab(t, x, y, z):
    """(t_aab^{abc}_{xyz}, sign) from the aabaab arrays of one triple (beta at z), or None (x = y)."""
    if (x, y, z) in t:
        return t[(x, y, z)], 1.0
    return (t[(y, x, z)], -1.0) if (y, x, z) in t else None


def _aaaaaa(t, ijk, s, lead=0):
    """t_aaa^{abc}_{ijk} of three distinct indices from the aabaab arrays of the triple: C(t_ijk) for a singlet,
    C(t_ijk) + C(t_jki) + C(t_kij) for a triplet (no septet part), C the cyclic sum over the virtuals; lead: leading
    (batch) axes before the virtual ones."""
    i, j, k = ijk
    orders = [(i, j, k)] if s > 0 else [(i, j, k), (j, k, i), (k, i, j)]
    front = tuple(range(lead))
    terms = [(sign, x.transpose(front + tuple(lead + q for q in p))) for x, sign in (_aab(t, *o) for o in orders)
             for p in CYCLIC]
    return assemble(np.empty_like(terms[0][1]), terms)


def _intermediate_arrays(no, nv, kinds='vo', xp=np, space=None):
    """Zero T3-term intermediates of the triplet kernels, the occupied indices leading (each triple ordering adds a
    contiguous block): Xv ('v') as [i, j](a, l), Xo ('o') as [i](a, b, e), for U1 ('1') and U0 ('0'); xp: the array
    module (numpy, or cupy on a device); with a triples space (ot, vt) the indices i, j, a, b on it."""
    ot, vt = (no, nv) if space is None else space
    shapes = {'v': (ot, ot, vt, no), 'o': (ot, vt, vt, nv)}
    return {k + n: xp.zeros(shapes[k]) for k in kinds for n in '10'}


def _apply_intermediates(a, inter, target, xp=np):
    """The two-electron T3 term of a triplet [H^, R1] (target: _SignedTarget) from the intermediates of T3 into the
    accumulators a {'ab', 'f', 'h'}: opposite spins sh (dB on the beta electron of (bc|kd)' and (jm|kc)'), F and H 1.
    The Xo parts one occupied row at a time (copied to the device, xp, where kept in host memory)."""
    r1, sh = target.r1, target.parity
    # the intermediates' triples space (_intermediate_arrays)
    ot, _, vt, _ = inter['v1'].shape
    a['ab'][0, :ot, :ot, :vt] -= sh * np.einsum('ijal,bl->ijab', inter['v1'], r1, optimize=True)
    a['f'][0, :ot, :ot, :vt] -= np.einsum('ijal,bl->ijab', inter['v0'], r1, optimize=True)
    # the Xo parts, unless they were contracted with r1 per ordering already (the triples correction)
    if 'o1' in inter:
        for i in range(ot):
            a['ab'][0, i, :, :vt, :vt] -= sh * np.einsum('abe,em->mab', xp.asarray(inter['o1'][i]), r1, optimize=True)
            a['h'][0, i, :, :vt, :vt] += np.einsum('abe,em->mab', xp.asarray(inter['o0'][i]), r1, optimize=True)


def _doubles_images(a, s):
    """[{'aa', 'aaaa', 'abab'}] per Taylor order from the pair-form accumulators of TripletTriples: y1, Y ('ab'),
    F ('f', i < j) and H ('h'); y2_abab = Y + s Y^{(ab)(ij)}, y2_aaaa = P(ab) (F - F^{(ij)}) - P(ij) H."""
    yab = a['ab'] + s * a['ab'].transpose(0, 2, 1, 4, 3)
    f = a['f'] - a['f'].transpose(0, 2, 1, 3, 4)
    yaa = f - f.transpose(0, 1, 2, 4, 3) - a['h'] + a['h'].transpose(0, 2, 1, 3, 4)
    return [{'aa': a['y1'][n] if 'y1' in a else None, 'aaaa': yaa[n].transpose(2, 3, 0, 1),
             'abab': yab[n].transpose(2, 3, 0, 1)} for n in range(yab.shape[0])]


def _signed_integrals(ham):
    """{'+': (dB|B^) + (B^|dB), '-': (dB|B^) - (B^|dB)} of a triplet derivative [H^, R1] (its 'aaaa' and 'abab'
    factor pairs)."""
    return {'+': DFHamiltonian(ham.f, {'abab': ham.pairs['aaaa']}, ham.no), '-': ham}


def _combine(out, parts, lead=0):
    """out = sum of sign * factor * x.transpose(axes) over parts ((x, sign) or None, axes[, factor]); False when
    every part is None (out untouched); lead: leading (batch) axes before the axes of the parts."""
    front = tuple(range(lead))
    live = [(part[0][1] * (part[2] if len(part) > 2 else 1.0),
             part[0][0].transpose(front + tuple(lead + q for q in part[1])))
            for part in parts if part[0] is not None]
    if not live:
        return False
    assemble(out, live)
    return True


def _folds(x):
    """Whether a batched V build takes g from f within the second GEMM (beta = 1): on a CuPy array, where cuBLAS adds
    into its output; elsewhere the reference sequence (product, then difference) keeps the host bits."""
    return is_cupy(x)


def _combined_orders(stack, parts, d):
    """_combine into stack[:, 0] (lead 1) and stack[:, n] = stack[:, n-1] * d for the further Taylor orders, one pass
    on a device (triples_kernels.combined_powers, the same bits); False when every part is None (stack untouched).
    stack (m, orders, ...)."""
    live = [(part[0][1] * (part[2] if len(part) > 2 else 1.0),
             part[0][0].transpose((0,) + tuple(1 + q for q in part[1])))
            for part in parts if part[0] is not None]
    if not live:
        return False
    combined_powers(stack, live, d)
    return True


def _moments(pairs, dinv, nmom):
    """sum_abc q dinv^(n+1), n < nmom, q = sum over [(g, x, y)] of g x y (the pairs share the denominator, so their
    products are added first); from DF_CC_THREADED_ELEMENTS elements on as sums over (b, c) per a (threaded), then
    over a in order (the same bits at any thread count). On a device the sums stay there (one array per triple,
    fetched with the pass's others) in one kernel per moment."""
    def combined(ix):
        (g, x, y), rest = pairs[0], pairs[1:]
        q = x[ix] * y[ix]
        q *= g
        for g, x, y in rest:
            p = x[ix] * y[ix]
            p *= g
            q += p
        return q
    if not pairs:
        return np.zeros(nmom)
    if dinv.size < DF_CC_THREADED_ELEMENTS or not isinstance(dinv, np.ndarray):
        out = module_of(dinv).zeros(nmom)
        q = combined((slice(None),))
        for n in range(nmom):
            q *= dinv
            out[n] = q.sum()
        return out
    rows = np.zeros((nmom, dinv.shape[0]))

    def work(ix):
        q = combined(ix)
        for n in range(nmom):
            q *= dinv[ix]
            rows[n, ix[0]] = q.reshape(q.shape[0], -1).sum(axis=1)
    threaded(work, dinv, 0)
    return rows.sum(axis=1)


_MOMENT_WEIGHTS = {}


def _singlet_moment_weights(ijk):
    """[(rel, c)]: the singlet correction's block pairs of one unique triple, sum over the aabaab orderings with
    i < j of 2 W_aab u w and, for three distinct indices, 6 W_aaa A(u) A(w) (u, w those blocks of V, V_L; A the
    antisymmetrizer), as sum_abc V x sum c V_L^rel f for any f symmetric in (a, b, c). Depends only on which indices
    coincide."""
    key = tuple(ijk[x] == ijk[y] for x, y in ((0, 1), (1, 2)))
    if key not in _MOMENT_WEIGHTS:
        acc = {}

        def add(c, a, b):
            # sum V^a V_L^b f = sum V V_L^rel f, rel[m] = b[a^-1[m]]
            ainv = tuple(int(x) for x in np.argsort(a))
            rel = tuple(b[ainv[m]] for m in range(3))
            acc[rel] = acc.get(rel, 0.0) + c
        anti = [(0.5 * c, tuple(q[k] for k in p)) for p in CYCLIC for c, q in ((1.0, (0, 1, 2)), (-1.0, (0, 2, 1)))]
        for order, perm in _aabaab_orderings(ijk):
            # u = V^pa - V^pb (the aabaab block, pb its a <-> b swap), w likewise from V_L
            pa = tuple(perm)
            parts = [(1.0, pa), (-1.0, (pa[1], pa[0], pa[2]))]
            for ca, a in parts:
                for cb, b in parts:
                    add(2 * TRIPLE_WEIGHT['aabaab'] * ca * cb, a, b)
            if order[2] > order[1]:
                # A(x) = sum_k alpha_k x^{P_k}: compose each part with each antisymmetrizer term
                anti_parts = [(ca * ak, tuple(a[q] for q in pk)) for ca, a in parts for ak, pk in anti]
                for ca, a in anti_parts:
                    for cb, b in anti_parts:
                        add(6 * TRIPLE_WEIGHT['aaaaaa'] * ca * cb, a, b)
        # the weights are multiples of 1/72 (block weights 1/2 and 1/18, antisymmetrizer 1/2): exact after rounding
        _MOMENT_WEIGHTS[key] = [(rel, round(c * 72) / 72) for rel, c in sorted(acc.items()) if round(c * 72)]
    return _MOMENT_WEIGHTS[key]


class _RowWindow:
    """An array kept in page-locked host memory with its rows of one occupied axis (axis 1 of a doubles accumulator
    (n, o, o, v, v), axis 0 of an intermediate (o, v, v, v)) on the device for at most `slots` occupied blocks at a
    time: need(blocks) puts those blocks on the device (zeros at the first use, else the host rows), writing back the
    least recently used ones to make room; x[..., i, ...] (i at the axis) is the device view of row i (one of the
    blocks needed last); finish() writes every block back and returns the host array. The adds go to the device rows
    as they would to a whole device array: the same operations in the same order, the same bits."""

    def __init__(self, shape, blocks, slots, xp, axis=1):
        self.shape, self.blocks, self.xp, self.axis = tuple(shape), list(blocks), xp, axis
        self.rows = max(blk.stop - blk.start for blk in self.blocks)
        self.dev = xp.zeros(self.shape[:axis] + (slots * self.rows,) + self.shape[axis + 1:])
        self.host = _pinned_empty(self.shape, xp)
        self.row = np.full(self.shape[axis], -1, dtype=np.int64)
        self.slot, self.free, self.seen = {}, list(range(slots)), set()
        # the leading indices before the axis: one contiguous copy per block each
        self.lead = [()] if axis == 0 else [(n,) for n in range(self.shape[0])]

    def need(self, wanted):
        for b in wanted:
            if b in self.slot:
                # most recently used last
                self.slot[b] = self.slot.pop(b)
        for b in wanted:
            if b not in self.slot:
                if not self.free:
                    self._write_back(next(x for x in self.slot if x not in wanted))
                self._load(b, self.free.pop(0))

    def _span(self, b):
        blk, start = self.blocks[b], self.slot[b] * self.rows
        return slice(blk.start, blk.stop), slice(start, start + blk.stop - blk.start)

    def _load(self, b, slot):
        self.slot[b] = slot
        h, d = self._span(b)
        for lead in self.lead:
            if b in self.seen:
                _host_to_device(self.dev[lead + (d,)], self.host[lead + (h,)], self.xp)
            else:
                self.dev[lead + (d,)].fill(0.0)
        self.seen.add(b)
        self.row[h] = np.arange(d.start, d.stop)

    def _write_back(self, b):
        h, d = self._span(b)
        for lead in self.lead:
            _device_to_host(self.host[lead + (h,)], self.dev[lead + (d,)], self.xp)
        self.row[h] = -1
        self.free.append(self.slot.pop(b))

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        row = int(self.row[key[self.axis]])
        if row < 0:
            raise IndexError(f'occupied row {key[self.axis]} is not on the device (its block was not needed)')
        return self.dev[key[:self.axis] + (row,) + key[self.axis + 1:]]

    def finish(self):
        for b in list(self.slot):
            self._write_back(b)
        # the rows no triple of this rank added to (past the triples space, blocks of other ranks) are zero
        touched = np.zeros(self.shape[self.axis], dtype=bool)
        for b in self.seen:
            touched[self.blocks[b]] = True
        for lead in self.lead:
            self.host[lead + (~touched,)] = 0.0
        self.dev = None
        return self.host


def _finished(x):
    """A _RowWindow's host array (every block written back), anything else as it is."""
    return x.finish() if isinstance(x, _RowWindow) else x


def _device(x):
    """The device array an accumulator's views point into (a _RowWindow's window, else x)."""
    return x.dev if isinstance(x, _RowWindow) else x


def _pinned_empty(shape, xp):
    """An empty host array, page-locked when xp is CuPy (fast and asynchronous copies)."""
    if getattr(xp, '__name__', '') == 'cupy':
        import cupyx   # noqa: PLC0415 -- only a device run has CuPy
        return cupyx.empty_pinned(shape, dtype=np.float64)
    return np.empty(shape)


def _host_to_device(dst, src, xp):
    """Copy host rows into a contiguous device view."""
    if getattr(xp, '__name__', '') == 'cupy':
        dst.set(src)
    else:
        dst[...] = xp.asarray(src)


def _device_to_host(dst, src, xp):
    """Copy a contiguous device view into host rows."""
    if getattr(xp, '__name__', '') == 'cupy':
        src.get(out=dst)
    else:
        np.copyto(dst, xp.asnumpy(src))


def _reduced(x, comm):
    """x on the host, summed over the ranks (in place for a host array)."""
    x = to_host(x)
    reduce_sum(x, comm)
    return x


def _host_addends(addends):
    """[(index, moments)] with the moments on the host."""
    return [(index, to_host(m)) for index, m in addends]


def _kernel(t3, fold):
    """'singlet' when the pass is singlet-coupled, 'triplet' for a triplet Jacobian pass, else None."""
    if _singlet_coupled(t3, fold):
        return 'singlet'
    return 'triplet' if _triplet_pass(t3, fold) else None


def _triplet_correction(right, left, ground):
    """A triplet state's correction whose right sources are of parity +1 or triplet derivatives, its left and T3
    Hamiltonians spin-free and its T3 image on a triplet derivative."""
    spin_free = [left[0]] + ([ground[0]] if ground is not None else [])
    derivative = [h for h, _ in right if h.parity < 0] + ([ground[2]] if ground is not None else [])
    return (all(h.parity > 0 and h.rank_one is None for h in spin_free)
            and all(h.parity < 0 and h.rank_one is not None for h in derivative))


def _triplet_pass(t3, fold):
    """A fold of parity -1 from sources of parity +1 or triplet derivatives, contracted on spin-free Hamiltonians,
    and a T3 term (if any) of H^ whose B2 images on triplet derivatives go into keys the fold does not use."""
    if fold is None or fold[2] > 0:
        return False
    if t3 is not None:
        if {key for _, _, key in t3[2]} & {key for _, _, key in fold[3]}:
            return False
        if not (t3[0].parity > 0 and t3[0].rank_one is None
                and all(kind == 'B2' and h.parity < 0 and h.rank_one is not None for kind, h, _ in t3[2])):
            return False
    return (all(h.parity > 0 and h.rank_one is None for _, h, _ in fold[3])
            and all(h.parity > 0 or h.rank_one is not None for h, _ in fold[0]))


def _singlet_coupled(t3, fold):
    """Every Hamiltonian of the pass and the fold (if any) of spin parity +1."""
    hams = []
    if t3 is not None:
        hams += [t3[0]] + [h for _, h, _ in t3[2]]
    if fold is not None:
        if fold[2] < 0:
            return False
        hams += [h for h, _ in fold[0]] + [h for _, h, _ in fold[3]]
    return all(h.parity > 0 for h in hams)


def _rank_one_factors(f, space=None):
    """(lb|kc)~ = sum_Q B(1+T)_lb B^_kc as [k](bc, l) and (ie|kc)^ = sum_Q (1-T)B_ie B^_kc as [i, k](c, e) from the
    factors of a rank-one derivative Hamiltonian; space (ot, vt): k, i and b, c on the triples space."""
    ov = f['ov']
    no, nv = ov.shape[1], ov.shape[2]
    ot, vt = (no, nv) if space is None else space
    a1 = np.tensordot(f['vv'][:, :, :vt], ov[:, :ot, :vt], axes=(0, 0))
    a2 = np.tensordot(f['oo'][:, :ot], ov[:, :ot, :vt], axes=(0, 0))
    return (contiguous(a1.transpose(2, 1, 3, 0)).reshape(ot, vt * vt, no),
            contiguous(a2.transpose(0, 2, 3, 1)))


def _held_factors(f, space=None, cache=None):
    """The rank-one factors of f (_rank_one_factors) as a pass reads them: as made (on f's device), or, with the doubles
    in host memory (a SliceCache), made in host memory from host copies of f's three-index factors and held as
    HostDoubles (_held), so that no doubles-sized array and no cuBLAS work of theirs lands on the device (a device
    near full refused the cuBLAS workspace of the device build, CUBLAS_STATUS_ALLOC_FAILED). The same formulas; the
    host BLAS sums in another order than cuBLAS, so the factors differ from a device build at rounding."""
    if cache is None:
        return _rank_one_factors(f, space)
    return _held(_rank_one_factors({key: to_host(f[key]) for key in ('vv', 'oo', 'ov')}, space), cache)


def _held(arrays, cache=None):
    """Device arrays as they are, or with doubles in host memory (a SliceCache) as HostDoubles in host memory (the
    rank-one factors [k](bc, l) and [i, k](c, e): read one slice at a time, the same values)."""
    if cache is None:
        return arrays
    return tuple(host_layout(h, tuple(range(h.ndim)), cache) for h in (to_host(x) for x in arrays))


def _doubles_layouts(x, memo=None, cache=None, space=None):
    """X^{ab}_{ij} (a, b, i, j) as [i, j](a, b) and [i](a, b, j); with a memo dict, made once per array (the paired
    correction's states share their ground-state T2); with a SliceCache and a host x, as HostDoubles (the doubles in
    host memory, slices copied to the device as the kernels read them; the [i, j] slices cut out of the one [i]
    layout, HostPairs). space (ot, vt): the parts a triples kernel takes, [i, j](a, b) with i, j, a on the triples
    space and [i](a, b, j) with i, a, b on it (two layouts: the [i, j] one is not cut out of the [i] one, whose b is
    confined to the space)."""
    if memo is not None and id(x) in memo:
        return memo[id(x)][1]
    if space is None:
        one = _layout(x, (2, 0, 1, 3), cache)
        out = (_pairs(one, x, (2, 3, 0, 1)), one)
    else:
        ot, vt = space
        out = (_layout(x[:vt, :, :ot, :ot], (2, 3, 0, 1), cache), _layout(x[:vt, :vt, :ot], (2, 0, 1, 3), cache))
    if memo is not None:
        memo[id(x)] = (x, out)
    return out


def _left_layouts(l2, cache=None):
    """L^{ab}_{ij} (i, j, a, b) as [i, j](a, b) (l2 itself) and [i](a, b, j); with doubles in host memory the [i, j]
    slices are cut out of the [i] layout (one host copy)."""
    one = _layout(l2, (0, 2, 3, 1), cache)
    return (HostPairs(one) if isinstance(one, HostDoubles) else l2), one


def _pairs(one, x, axes):
    """The [p, q](a, b) layout of x: from its [p](a, b, q) layout `one` when that is in host memory (no second
    copy), else contiguous(x.transpose(axes))."""
    return HostPairs(one) if isinstance(one, HostDoubles) else contiguous(x.transpose(axes))


def _layout(x, axes, cache=None):
    """contiguous(x.transpose(axes)), or the same values as a HostDoubles when a SliceCache is given and x is on the
    host."""
    if cache is not None and isinstance(x, np.ndarray):
        return host_layout(x, axes, cache)
    return contiguous(x.transpose(axes))


def _singlet_images(y1, y):
    """Spin blocks {'aa', 'aaaa', 'abab'} of the singles and doubles images from y1 and Y (i, j, a, b)."""
    x = y.transpose(2, 3, 0, 1)
    s = x + x.transpose(1, 0, 3, 2)
    ab = (2.0 * s + s.transpose(1, 0, 2, 3)) / 3.0
    return {'aa': y1, 'aaaa': ab - ab.transpose(1, 0, 2, 3), 'abab': ab}


def _block_slices(ham, kind, blk, nv, vt=None):
    """(bd|ck) as [k](d, b, c) ('w_vvvo') or (db|kc) as [k](bc, d) ('c_vvov') for k in the occupied block; vt: b, c
    on the leading vt virtuals (a triples space), d over all."""
    no = ham.no
    vt = nv if vt is None else vt
    v, t, k = slice(no, no + nv), slice(no, no + vt), slice(blk.start, blk.stop)
    out = 0.0
    for left, right in ham.pairs['abab']:
        if kind == 'w_vvvo':
            out = out + np.tensordot(left[:, t, v], right[:, t, k], axes=(0, 0)).transpose(3, 1, 0, 2)
        else:
            out = out + np.tensordot(left[:, v, t], right[:, k, t], axes=(0, 0)).transpose(2, 1, 3, 0)
    out = contiguous(out)
    return out if kind == 'w_vvvo' else out.reshape(out.shape[0], vt * vt, nv)


def _occupied_slices(ham, kind, nv, space=None):
    """(lj|ck) as [j, k](l, c) ('w_vooo'), (il|kc) as [i, k](c, l) ('c_ooov'), (jb|kc) as [j, k](b, c) ('c_ovov');
    space (ot, vt): every index but the summed l on the triples space."""
    no = ham.no
    ot, vt = (no, nv) if space is None else space
    o, ob, t = slice(0, no), slice(0, ot), slice(no, no + vt)
    spec = {'w_vooo': ((o, ob), (t, ob), (1, 3, 0, 2)), 'c_ooov': ((ob, o), (ob, t), (0, 2, 3, 1)),
            'c_ovov': ((ob, t), (ob, t), (0, 2, 1, 3))}[kind]
    out = 0.0
    for left, right in ham.pairs['abab']:
        out = out + np.tensordot(left[:, spec[0][0], spec[0][1]], right[:, spec[1][0], spec[1][1]],
                                 axes=(0, 0)).transpose(spec[2])
    return contiguous(out)


