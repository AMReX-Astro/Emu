/*
    Emu Copyright (c) 2021, The Regents of the University of California,
    through Lawrence Berkeley National Laboratory (subject to receipt of
    any required approvals from the U.S. Dept. of Energy) and University
    of California, Berkeley.  All rights reserved.

    If you have questions about your rights to use or distribute this software,
    please contact Berkeley Lab's Intellectual Property Office at
    IPO@lbl.gov.

    NOTICE.  This Software was developed under funding from the U.S. Department
    of Energy and the U.S. Government consequently retains certain rights.  As
    such, the U.S. Government has been granted for itself and others acting on
    its behalf a paid-up, nonexclusive, irrevocable, worldwide license in the
    Software to reproduce, distribute copies to the public, prepare derivative
    works, and perform publicly and display publicly, and to permit others to do so.
*/

#include <cfenv>
#include <ctime>
#include <iostream>
#include <memory>

#include "hdf5.h"

#include <AMReX.H>
#include <AMReX_BCRec.H>
#include <AMReX_BCUtil.H>
#include <AMReX_BC_TYPES.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_TimeIntegrator.H>

#include "Constants.H"
#include "DataReducer.H"
#include "EosTable.H"
#include "Evolve.H"
#include "FlavoredNeutrinoContainer.H"
#include "IO.H"
#include "NuLibTable.H"
#include "ReadInput_RhoTempYe.H"

using namespace amrex;

// Sort particles to optimize grid-particle interactions. Particles are laid out
// grouped by cell at initialization but advect out of that order, and
// Redistribute moves them between grids without reordering within a tile. Only
// valid once particles are already on their correct grids.
static void sort_particles(FlavoredNeutrinoContainer& neutrinos,
                           const TestParams* parms) {
    BL_PROFILE("sort_particles()");
    if (parms->particle_sort_method == 1) {
        neutrinos.SortParticlesByCell();
    } else if (parms->particle_sort_method == 2) {
        neutrinos.SortParticlesForDeposition(
            amrex::IntVect(AMREX_D_DECL(0, 0, 0)));
    }
}

void evolve_flavor(const TestParams* parms) {
    // Per-face boundary conditions are read into parms->boundary_condition,
    // indexed as 2*dim+side (side 0=lo, 1=hi).
    // AMReX periodicity is a per-axis property, so an axis is periodic only when
    // BOTH of its faces wrap (periodic or periodic_empty). Mixing a wrapping
    // face with reflecting/outflow on the same axis is not allowed. Mixing
    // periodic with periodic_empty on one axis is allowed: both wrap, and only
    // the periodic_empty face zeroes the number matrices.
    auto wraps = [](int mode) {
        return mode == BoundaryCondition::periodic ||
               mode == BoundaryCondition::periodic_empty;
    };
    Vector<int> is_periodic(AMREX_SPACEDIM, 0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const int lo_mode = parms->boundary_condition[2 * d + 0];
        const int hi_mode = parms->boundary_condition[2 * d + 1];
        const bool lo_wraps = wraps(lo_mode);
        const bool hi_wraps = wraps(hi_mode);
        if (lo_wraps != hi_wraps)
            amrex::Abort(
                "Wrapping boundary conditions (periodic or periodic_empty) "
                "must be applied to both faces of an axis.");
        is_periodic[d] = lo_wraps ? 1 : 0;
    }

    // Require the translation step to cross at most one cell so a particle moves at
    // most one domain length per step (needed for the single-reflection boundary fold
    // to land it back inside, and for the deposit/interpolate ghost stencil to stay valid).
    if (!(parms->cfl_factor <= 1.0)) amrex::Abort("cfl_factor must be <= 1.");

    // Define the index space of the domain

    const IntVect domain_lo(AMREX_D_DECL(0, 0, 0));
    const IntVect domain_hi(AMREX_D_DECL(
        parms->ncell[0] - 1, parms->ncell[1] - 1, parms->ncell[2] - 1));
    const Box domain(domain_lo, domain_hi);

    // Initialize the boxarray "ba" from the single box "domain"
    BoxArray ba(domain);

    // Break up boxarray "ba" into chunks no larger than "max_grid_size" along a direction
    const IntVect mgs(parms->max_grid_size_x, parms->max_grid_size_y,
                      parms->max_grid_size_z);
    ba.maxSize(mgs);
    amrex::Print() << "Number of boxes created: " << ba.size() << std::endl;

    // This defines the physical box, [0,1] in each dimension
    RealBox real_box({AMREX_D_DECL(0.0, 0.0, 0.0)},
                     {AMREX_D_DECL(parms->Lx, parms->Ly, parms->Lz)});

    // This defines the domain Geometry
    Geometry geom(domain, &real_box, CoordSys::cartesian, is_periodic.data());

    // Create the DistributionMapping from the BoxArray
    DistributionMapping dm(ba);

    // We want ghost cells according to size of particle shape stencil (grids are "grown" by ngrow ghost cells in each direction)
    const IntVect shape_factor_order_vec(
        AMREX_D_DECL(parms->ncell[0] == 1 ? 0 : SHAPE_FACTOR_ORDER,
                     parms->ncell[1] == 1 ? 0 : SHAPE_FACTOR_ORDER,
                     parms->ncell[2] == 1 ? 0 : SHAPE_FACTOR_ORDER));
    const IntVect ngrow(1 + (1 + shape_factor_order_vec) / 2);
    for (int i = 0; i < AMREX_SPACEDIM; i++)
        AMREX_ASSERT(parms->ncell[i] >= ngrow[i]);

    // HDF5 tables are required when IMFP_method is 2. Load them before
    // allocating the mesh so C_in_scat can be sized by NuLib ngroup.
    if (parms->IMFP_method == 2) {
        amrex::Print() << "Reading EoS table... " << std::endl;
        ReadEosTable(parms->nuceos_table_name);

        amrex::Print() << "Reading NuLib table... " << std::endl;
        ReadNuLibTable(parms->nulib_table_name);

        using namespace nulib_private;
        GIdx::number_of_c_in_scat_energies = NULIBVAR_INT(ngroup);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            GIdx::number_of_c_in_scat_energies > 0,
            "NuLib table ngroup must be > 0 to size C_in_scat");
    } else {
        GIdx::number_of_c_in_scat_energies = 1;
    }

    const int ncomp = GIdx::ncomp();

    // Create a MultiFab to hold our grid state data and initialize to 0.0
    MultiFab state(ba, dm, ncomp, ngrow);

    // initialize with NaNs ...
    state.setVal(0.0);

    //If reading from table, call function "set_rho_T_Ye".
    //Else set rho, T and Ye to constant value throughout the grid using values from parameter file.
    if (parms->read_rho_T_Ye_from_table) {
        set_rho_T_Ye(state, geom, parms);

    } else {
        state.setVal(parms->rho_in, GIdx::rho, 1);  // g/ccm
        state.setVal(parms->Ye_in, GIdx::Ye, 1);
        state.setVal(parms->kT_in, GIdx::T, 1);       // erg/s
        state.setVal(parms->vupx_in, GIdx::vupx, 1);  // cm/s
        state.setVal(parms->vupy_in, GIdx::vupy, 1);  // cm/s
        state.setVal(parms->vupz_in, GIdx::vupz, 1);  // cm/s
    }

    // Build per-component boundary conditions for the grid MultiFab.
    // Scalars and tangential vector components reflect even; the vector component
    // normal to a reflecting face reflects odd, so the normal flux vanishes at the
    // wall (e.g. the radial flux at an r=0 boundary). Outflow faces extrapolate
    // (zero-gradient) from the interior. Periodic faces are handled by
    // FillBoundary(geom.periodicity()) and left as int_dir here.
    Vector<BCRec> grid_bcs(ncomp);
    {
        // A component flips sign (reflect_odd) under a reflection across a face normal
        // to dimension d iff it carries an odd number of d-momentum factors: the matter
        // velocity vup[d], the flux block F[d], and (for NUM_MOMENTS==3) the off-diagonal
        // pressure blocks P[d][e!=d]. Everything else (scalars, tangential fluxes, and
        // the diagonal pressures Pxx/Pyy/Pzz) reflects even. Each moment block is one
        // flavor-vector wide with stride (Fx00_Re - N00_Re), which is robust to NUM_FLAVORS.
        const int flavor_block_size = GIdx::Fx00_Re - GIdx::N00_Re;
        const int flux_start[AMREX_SPACEDIM] = {GIdx::Fx00_Re, GIdx::Fy00_Re,
                                                GIdx::Fz00_Re};
        const int vup[AMREX_SPACEDIM] = {GIdx::vupx, GIdx::vupy, GIdx::vupz};
#if NUM_MOMENTS == 3
        const int press_odd_start[AMREX_SPACEDIM][2] = {
            {GIdx::Pxy00_Re, GIdx::Pxz00_Re},   // odd in x
            {GIdx::Pxy00_Re, GIdx::Pyz00_Re},   // odd in y
            {GIdx::Pxz00_Re, GIdx::Pyz00_Re}};  // odd in z
#endif
        for (int n = 0; n < ncomp; ++n) {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                bool odd_parity =
                    (n == vup[d]) || (n >= flux_start[d] &&
                                      n < flux_start[d] + flavor_block_size);
#if NUM_MOMENTS == 3
                for (int e = 0; e < 2; ++e)
                    odd_parity = odd_parity || (n >= press_odd_start[d][e] &&
                                                n < press_odd_start[d][e] +
                                                        flavor_block_size);
#endif
                for (int side = 0; side < 2; ++side) {
                    int bc_type;
                    switch (parms->boundary_condition[2 * d + side]) {
                        case BoundaryCondition::periodic:
                        case BoundaryCondition::periodic_empty:
                            bc_type = BCType::int_dir;
                            break;
                        case BoundaryCondition::reflecting:
                            bc_type = odd_parity ? BCType::reflect_odd
                                                 : BCType::reflect_even;
                            break;
                        case BoundaryCondition::outflow:
                            bc_type = BCType::foextrap;
                            break;
                        default:
                            bc_type = BCType::int_dir;
                            break;
                    }
                    if (side == 0)
                        grid_bcs[n].setLo(d, bc_type);
                    else
                        grid_bcs[n].setHi(d, bc_type);
                }
            }
        }
    }

    state.FillBoundary(geom.periodicity());
    FillDomainBoundary(state, geom, grid_bcs);

    // initialize the grid variable names
    GIdx::Initialize();

    // Initialize particles on the domain
    amrex::Print() << "Initializing particles... " << std::endl;

    // We store old-time and new-time data
    FlavoredNeutrinoContainer neutrinos_old(geom, dm, ba);
    FlavoredNeutrinoContainer neutrinos_new(geom, dm, ba);

    // Track the Figure of Merit for the simulation
    // defined as number of particles advanced per microsecond of walltime
    Real run_fom = 0.0;

    Real initial_time = 0.0;
    int initial_step = 0;

    if (parms->do_restart) {
        // get particle data from file
        RecoverParticles(parms->restart_dir, neutrinos_old, initial_time,
                         initial_step);
    } else {
        // Initialize old particles
        neutrinos_old.InitParticles(parms);
        neutrinos_old.ApplyPerturbations(parms);
    }

    // Sort before the copy and the initial deposit, so the pre-loop deposit and
    // the first timestep see cell-major data too. Matters for restarts, where the
    // ordering is whatever the run that wrote the checkpoint happened to have.
    sort_particles(neutrinos_old, parms);

    // Copy particles from old data to new data
    // (the second argument is true to indicate particle container data is local
    //  and we can skip calling Redistribute() after copying the particles)
    neutrinos_new.copyParticles(neutrinos_old, true);

    // Interpolate background rho, T, Ye onto particle attributes before the
    // initial deposit so NuLib/EoS opacity interpolation sees hydro, and so
    // the initial plotfile and first RHS copy have hydro on the particles.
    interpolate_hydro_to_particles(neutrinos_old, state, geom);

    // Deposit particles to grid
    deposit_to_mesh(neutrinos_old, state, geom, parms, !parms->do_restart);

    // Write plotfile after initialization
    DataReducer rd;
    if (not parms->do_restart) {
        // If we have just initialized, then always save the particle data for reference
        const int write_particles_after_init =
            (parms->write_plot_particles_every > 0);
        WritePlotFile(state, neutrinos_old, geom, initial_time, initial_step,
                      write_particles_after_init);
        rd.InitializeFiles();
    }

    TimeIntegrator<FlavoredNeutrinoContainer> integrator(neutrinos_old);

    auto plot_output_required_at_step = [&](int step) {
        const bool write_plotfile =
            parms->write_plot_every > 0 && step % parms->write_plot_every == 0;
        const bool write_plot_particles =
            parms->write_plot_particles_every > 0 &&
            step % parms->write_plot_particles_every == 0;
        return write_plotfile || write_plot_particles;
    };

    int step = initial_step;

    // Create a RHS source function we will integrate
    auto source_fun = [&](FlavoredNeutrinoContainer& neutrinos_rhs,
                          FlavoredNeutrinoContainer& neutrinos,
                          Real /* time */) {
        /* Evaluate the neutrino distribution matrix RHS */
        BL_PROFILE("Emu::RHS()");

        // Step 0: Publish this stage's integrated coordinates as the particle
        // positions, so the deposit and interpolation see where the particles
        // actually are at this stage rather than at the start of the step.
        // This is a per-particle field copy: it reorders nothing, so the RK
        // stage containers stay index-aligned.
        neutrinos.SyncLocation(Sync::CoordinateToPosition);

        // Interpolate background hydro (rho, T, Ye) onto particles
        interpolate_hydro_to_particles(neutrinos, state, geom);

        // Step 1: Deposit Particle Data to Mesh & fill domain boundaries/ghost cells
        deposit_to_mesh(neutrinos, state, geom, parms,
                        plot_output_required_at_step(step + 1));
        {
            BL_PROFILE("Emu::RHS::fill_boundaries()");
            state.FillBoundary(geom.periodicity());
            FillDomainBoundary(state, geom, grid_bcs);
        }

        // Step 2: Copy Particles and their F from neutrino state to neutrino RHS ParticleContainer
        //
        // This is necessary for two reasons:
        //
        // A) We evaluate the Hamiltonians in the interpolation step for efficiency. This requires
        //    us to know F for each particle so we can calculate its RHS.
        // B) We only Redistribute the integrator new data at the end of the timestep, not all the RHS data.
        //    Thus, this copy clears the old RHS particles and creates particles in the RHS container corresponding
        //    to the current particles in neutrinos.

        {
            BL_PROFILE("Emu::RHS::copy_particles()");
            neutrinos_rhs.copyParticles(neutrinos, true);
        }
        // Step 3: Interpolate Mesh to construct the neutrino RHS in place
        interpolate_rhs_from_mesh(neutrinos_rhs, state, geom, parms);
    };

    // Create a function to call after every integrator timestep.
    auto post_timestep_fun = [&](FlavoredNeutrinoContainer& neutrinos,
                                 amrex::Real time) {
        /* Post-timestep function. The integrator new-time data is the latest data available. */
        BL_PROFILE("Emu::post_timestep()");

        // If a black hole is present, set N=0 and Nbar=0 for all particles inside
        // the black hole so it absorbs the neutrinos that fall into it.
        if (parms->do_blackhole == 1) {
            empty_particles_inside_blackhole(neutrinos, parms);
        }

        // Update the new time particle locations in the domain with their
        // integrated coordinates.
        neutrinos.SyncLocation(Sync::CoordinateToPosition);

        // Apply reflecting/outflow/periodic_empty boundary conditions before
        // RedistributeLocal. Reflecting and outflow fold the position into the
        // domain and flip the normal momentum so the particle is inside for
        // redistribution. Outflow also zeroes the density matrix.
        // periodic_empty zeroes N and Nbar but leaves the particle outside so
        // RedistributeLocal can wrap it; the physical exit must still be visible.
        neutrinos.ApplyBoundaryConditions(parms, geom);

        // Now Redistribute the new time particles to their new grids.
        {
            BL_PROFILE("Emu::RedistributeLocal()");
            neutrinos.RedistributeLocal();
        }

        // Sort particles to optimize grid-particle interactions
        sort_particles(neutrinos, parms);

        // Update the integrated coordinates with the new particle locations
        // since Redistribute() applies periodic boundary conditions.
        neutrinos.SyncLocation(Sync::PositionToCoordinate);

        // Grid moments are not deposited when attenuation_hamiltonians is 0
        // and this step writes no plotfile, so the reduction would be stale.
        const bool plot_output_required =
            plot_output_required_at_step(step + 1);
        if (parms->attenuation_hamiltonians != 0.0 || plot_output_required) {
            rd.WriteReducedData0D(geom, state, neutrinos, time, step + 1,
                                  integrator.get_previous_time_step(),
                                  integrator.get_scaled_error());
        } else {
            // Keep a light per-step heartbeat when the full reduction is skipped.
            amrex::Print() << "step=" << (step + 1) << ", time=" << time
                           << ", dt=" << integrator.get_previous_time_step()
                           << std::endl;
        }

        run_fom += neutrinos.TotalNumberOfParticles();

        // Write the Mesh Data to Plotfile if required
        if (plot_output_required) {
            // Only include the Particle Data if write_plot_particles_every is satisfied
            const bool write_plot_particles =
                parms->write_plot_particles_every > 0 &&
                (step + 1) % parms->write_plot_particles_every == 0;
            WritePlotFile(state, neutrinos, geom, time, step + 1,
                          write_plot_particles);
        }

        // Set the next timestep from the last deposited grid data
        // Note: this won't be the same as the new-time grid data
        // because the last deposit_to_mesh call was at either the old time (forward Euler)
        // or the final RK stage, if using Runge-Kutta.

        // printf("Setting next timestep... \n");
        const Real dt = compute_dt(geom, state, parms);
        integrator.set_time_step(dt);

        // set_time_step clears use_adaptive_time_step; restore it so adaptive error
        // control remains active. For non-embedded methods, do_adaptive is gated on
        // extended_weights being non-empty, so this has no effect for e.g. RK4.
        integrator.set_adaptive_step();

        step++;
    };

    // Attach our RHS and post timestep hooks to the integrator
    integrator.set_rhs(source_fun);
    integrator.set_post_step_action(post_timestep_fun);

    // Custom error norm for adaptive time stepping.
    //
    // Each particle attribute is grouped with a physically meaningful
    // reference scale that normalizes its dimensions. abs_tol and rel_tol
    // are both dimensionless and serve their standard roles applied to
    // the rescaled (by reference) error:
    //
    //     scale_c = reference_scale_g * abs_tol + rel_tol * max(|old_c|, |new_c|)
    //
    // Reference scales by group:
    //   x, y, z                       --> c * dt (light-crossing of one step)
    //   pupx, pupy, pupz, pupt        --> particle's own pupt
    //   density matrix off-diag (j,k) --> sqrt(N_jj * N_kk), the geometric mean
    //                                     of the two diagonals it connects, which
    //                                     also upper-bounds |N_jk| by positivity.
    //   density matrix diagonal (j,j)  --> Tr(N), the matrix trace, which is the
    //                                     only quantity bounding an isolated
    //                                     diagonal and stays nonzero while the
    //                                     particle carries any neutrinos.
    //   (both computed separately for nu and nubar.)
    //   time, TrHN, Vphase            --> skipped
    //
    // Using c*dt for positions keeps the scale finite, coordinate-system
    // independent, and adapts naturally with the integrator's chosen dt.
    integrator.set_error_norm([&integrator](FlavoredNeutrinoContainer& error,
                                            FlavoredNeutrinoContainer& S_old,
                                            FlavoredNeutrinoContainer& S_new,
                                            Real abs_tol,
                                            Real rel_tol) -> Real {
        using TParIter = amrex::ParIter<0, 0, PIdx::nattribs, 0>;

        constexpr int Nflav = NUM_FLAVORS;
        constexpr int nu_start = static_cast<int>(PIdx::N00_Re);
        constexpr int nubar_start = static_cast<int>(PIdx::N00_Rebar);

        const Real ref_position =
            PhysConst::c * integrator.get_previous_time_step();

        Real result = 0.0;
        int lev = 0;
        TParIter pt_err(error, lev);
        TParIter pt_old(S_old, lev);
        TParIter pt_new(S_new, lev);

        for (; pt_err.isValid(); ++pt_err, ++pt_old, ++pt_new) {
            const int np = pt_err.numParticles();
            if (np == 0) continue;
            auto td_err = pt_err.GetParticleTile().getParticleTileData();
            auto td_old = pt_old.GetParticleTile().getParticleTileData();
            auto td_new = pt_new.GetParticleTile().getParticleTileData();

            Real tile_max = amrex::Reduce::Max<Real>(
                np,
                [=] AMREX_GPU_DEVICE(int i) -> Real {
                    // views that access the particle data for this tile only
                    FlavoredNeutrinoContainer::FNParticleView p_err{td_err, i};
                    FlavoredNeutrinoContainer::FNParticleView p_old{td_old, i};
                    FlavoredNeutrinoContainer::FNParticleView p_new{td_new, i};

                    // Per-flavor diagonal magnitudes (Re part of each diagonal) and
                    // the matrix trace. The k-th diagonal of an Nflav x Nflav Hermitian
                    // matrix packed (Re,Im) row-by-row sits at offset k*(2*Nflav - k).
                    // Use max(|old|,|new|) so a diagonal that starts at zero but is
                    // populated over the step still provides a nonzero reference scale
                    // (and thus an absolute floor) for itself and for the off-diagonals
                    // it bounds -- otherwise a coherence growing out of a flavor that
                    // begins empty would be controlled purely relatively and collapse dt.
                    Real diagN[Nflav], diagNbar[Nflav];
                    Real TrN = 0.0, TrNbar = 0.0;
                    for (int k = 0; k < Nflav; ++k) {
                        int diag = k * (2 * Nflav - k);
                        diagN[k] =
                            amrex::max(std::abs(p_old.rdata(nu_start + diag)),
                                       std::abs(p_new.rdata(nu_start + diag)));
                        diagNbar[k] = amrex::max(
                            std::abs(p_old.rdata(nubar_start + diag)),
                            std::abs(p_new.rdata(nubar_start + diag)));
                        TrN += diagN[k];
                        TrNbar += diagNbar[k];
                    }

                    const Real ref_p = std::abs(p_old.rdata(PIdx::pupt));

                    // scale_c = reference_scale * abs_tol + rel_tol * max(|old_c|, |new_c|)
                    auto scaled_error = [&](int c, Real reference_scale) {
                        const Real maxval = amrex::max(
                            std::abs(p_old.rdata(c)), std::abs(p_new.rdata(c)));
                        const Real scale =
                            reference_scale * abs_tol + rel_tol * maxval;
                        if (scale == Real(0.0)) return Real(0.0);
                        return std::abs(p_err.rdata(c)) / scale;
                    };

                    Real val = 0.0;
                    val = amrex::max(val, scaled_error(PIdx::x, ref_position));
                    val = amrex::max(val, scaled_error(PIdx::y, ref_position));
                    val = amrex::max(val, scaled_error(PIdx::z, ref_position));
                    val = amrex::max(val, scaled_error(PIdx::pupx, ref_p));
                    val = amrex::max(val, scaled_error(PIdx::pupy, ref_p));
                    val = amrex::max(val, scaled_error(PIdx::pupz, ref_p));
                    val = amrex::max(val, scaled_error(PIdx::pupt, ref_p));

                    // Diagonals are referenced to the trace; off-diagonals (j,k) to
                    // sqrt(N_jj * N_kk), the geometric mean of the two diagonals they
                    // connect (which also upper-bounds |N_jk| by positivity).
                    for (int j = 0; j < Nflav; ++j) {
                        int diag = j * (2 * Nflav - j);
                        val =
                            amrex::max(val, scaled_error(nu_start + diag, TrN));
                        val = amrex::max(
                            val, scaled_error(nubar_start + diag, TrNbar));
                        for (int k = j + 1; k < Nflav; ++k) {
                            const Real ref_nu = std::sqrt(diagN[j] * diagN[k]);
                            const Real ref_nubar =
                                std::sqrt(diagNbar[j] * diagNbar[k]);
                            const int reoffset = diag + 1 + 2 * (k - j - 1);
                            const int imoffset = diag + 2 + 2 * (k - j - 1);
                            val = amrex::max(
                                val, scaled_error(nu_start + reoffset, ref_nu));
                            val = amrex::max(
                                val, scaled_error(nu_start + imoffset, ref_nu));
                            val = amrex::max(
                                val, scaled_error(nubar_start + reoffset,
                                                  ref_nubar));
                            val = amrex::max(
                                val, scaled_error(nubar_start + imoffset,
                                                  ref_nubar));
                        }
                    }
                    return val;
                },
                Real(0.0));
            result = amrex::max(result, tile_max);
        }

        amrex::ParallelDescriptor::ReduceRealMax(result);
        return result;
    });

    // Enable adaptive error control before the first step so the error norm
    // runs on step 1; post_timestep_fun re-enables it after every step.
    integrator.set_adaptive_step();

    // Get a starting timestep
    const Real starting_dt = compute_dt(geom, state, parms);

    // Do all the science!
    amrex::Print() << "Starting timestepping loop... starting_dt="
                   << starting_dt << std::endl;

    Real start_time = amrex::second();

    integrator.integrate(neutrinos_old, neutrinos_new, initial_time,
                         starting_dt, parms->end_time, initial_step,
                         parms->nsteps);

    Real stop_time = amrex::second();
    Real advance_time = stop_time - start_time;

    // Get total number of particles advanced per microsecond of walltime
    run_fom = run_fom / advance_time / 1.e6;

    amrex::Print() << "Done. " << std::endl;

    amrex::Print() << "Run time w/o initialization (seconds) = " << std::fixed
                   << std::setprecision(3) << advance_time << std::endl;

    amrex::Print() << "Average number of particles advanced per microsecond = "
                   << std::fixed << std::setprecision(3) << run_fom
                   << std::endl;
}

int main(int argc, char* argv[]) {
    //In amrex::Initialize, a large amount of GPU device memory is allocated and is kept in The_Arena().
    //The default is 3/4 of the total device memory.
    //It can be changed with a ParmParse parameter, amrex.the_arena_init_size, in the unit of bytes.
    //The default initial size for other arenas is 8388608 (i.e., 8 MB).
    ParmParse pp;
    // pp.add("amrex.the_arena_init_size", 8388608);
    // pp.add("amrex.the_managed_arena_init_size", 8388608);
    // pp.add("amrex.the_device_arena_init_size", 8388608);

    amrex::Initialize(argc, argv);

    // HDF5 1.14.3 raises FE_INVALID while probing native float types.
    {
        auto prev_fpe = amrex::disableFPExcept(amrex::FPExcept::invalid);
        H5open();
        feclearexcept(FE_INVALID);
        amrex::setFPExcept(prev_fpe);
    }

    MFIter::allowMultipleMFIters(true);

    // write build information to screen
    if (ParallelDescriptor::IOProcessor()) {
        writeBuildInfo();
    }

    // by default amrex initializes rng deterministically
    // this uses the time for a different run each time, unless the inputs
    // file sets rng_seed to a nonzero value, which pins it for reproducible
    // (and directly comparable) runs.
    long long rng_seed = 0;
    pp.query("rng_seed", rng_seed);
    const ULong rng_seed_base = rng_seed != 0 ? static_cast<ULong>(rng_seed)
                                              : static_cast<ULong>(time(NULL));
    amrex::InitRandom(ParallelDescriptor::MyProc() + rng_seed_base,
                      ParallelDescriptor::NProcs());

    {
        // get the run parameters
        std::unique_ptr<TestParams> parms_unique_ptr;
        parms_unique_ptr = std::make_unique<TestParams>();
        parms_unique_ptr->Initialize();
        const TestParams* parms = parms_unique_ptr.get();

        // do all the work!
        evolve_flavor(parms);
    }

    amrex::Finalize();
}
