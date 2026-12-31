"""Everything that is computed FROM a potential-energy surface rather than by
one: geometries, vibronic spectra, state labels and couplings.

The layer knows one interface, `src.gradients.surface.PotentialEnergySurface`
-- a total energy over the nuclei, its gradient, and the method's own way of
rebuilding what it froze at a reference geometry -- and the ingredients a
surface declares beyond it (`src.gradients.surface.INGREDIENT_DOCS`), and nothing
about how that energy is obtained. A BSE@GW excitation, a dRPA ground state
and an ADC(2) state are the same object here, and a surface that has no
analytic gradient is driven through `FiniteDifferenceGradient` instead of
being excluded.

    optimize    Cartesian RFO/BFGS with the rigid-body directions projected
                out, geomeTRIC when it is installed, and the refreeze outer
                loop that measures the frozen conventions' own drift
    vibronic    normal modes, Huang-Rhys factors by two independent routes,
                adiabatic gaps and the Marcus reorganization energy
    curvilinear Huang-Rhys factors in curvilinear normal coordinates
    band_shape  the vibronic band shape of a transition, for any model on
                its `VibronicModel` protocol
    duschinsky  the band with each state on its own modes and frequencies:
                the Duschinsky matrix and displacement from two supplied
                Hessians, and the thermal correlation function
    herzberg_teller
                the transition dipole's derivative along the modes (given or
                by finite differences, the phase of a BSE state tracked
                between displaced solves) and the intensity it lends a band
    state_moments
                transition dipoles between two excited states of one singles
                solve, for excited-state absorption
    ring_conformers
                ring-pucker and nitrogen-inversion starts for the search
    conformer_weights
                populations from free energies (vibrations, rotation,
                symmetry number, mirror degeneracy)
    torsion_scan
                relaxed torsion scans under a restraint: barriers, and one
                state followed through a large twist
    conformers  the torsional minima a soft emitter has, their Boltzmann
                populations, and a property averaged over them
    characters  the whole spectrum at one geometry and its charge-transfer
                weights, for labelling roots; the fragment character of a
                quasiparticle orbital (Pipek-Mezey) and whether it is the
                lowest-energy process (following an orbital or a state across
                geometries is `src.gradients.state_identity`)
    franck_condon
                the Franck-Condon weighted density of states of displaced
                oscillators, which the golden-rule rates of the physics layer
                (`src.photophysics.rates`) multiply by the squared coupling
    spin_orbit  <S_I|H_SO|T_J> over any solver's Casida vectors, or over any
                method's spin transition densities -- the coupling
                `photophysics.rates` receives
    transition_moments
                transition dipoles and oscillator strengths of any method's
                charge transition densities
    spin_vibronic
                the nuclear derivative of one <S|H_SO|T> element through the
                higher states, for the Herzberg-Teller term of the rates
    mode_hessian
                force constants along chosen normal modes by differencing the
                analytic gradient: excited-state frequencies of local modes
    nonadiabatic
                <Psi_I|d/dR Psi_J> from overlaps of those same vectors at
                displaced geometries -- the other coupling the rates need, and
                the only one here that costs a gradient rather than a property
    vcd         atomic polar and axial tensors, infrared intensities and
                vibrational circular dichroism, on the magnetic response of a
                mean field, a BSE or the direct-RPA energy
    excitations the vertical, emission and adiabatic energies of a state, with
                BOTH surfaces of every difference built from one `SurfaceSpec`
                -- so the functional under the excited state and the functional
                under the ground state cannot be two functionals
    hessian     the nuclear Hessian by central differences of the analytic
                gradient, for a route pyscf's own analytic Hessian cannot serve
"""
