#ifndef PARAMETERS_H_
#define PARAMETERS_H_

#include <AMReX_GpuMemory.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>
#include "Constants.H"

using namespace amrex;

// Boundary condition applied to a single domain face.
namespace BoundaryCondition {
enum { periodic = 0, reflecting = 1, outflow = 2 };
}

//=========================================//
// Structure of global parameter variables //
//=========================================//

struct TestParams : public amrex::Gpu::Managed {
    int coord_sys;  // 0 = Cartesian, 1 = Cylindrical, 2 = Spherical
    IntVect ncell;  // Number of cells in the domain
    IntVect
        nppc;  // Number of points of particle emission per cell in each dimension
    Real Lx, Ly, Lz;  // Length of the domain in each dimension
    int max_grid_size_x;  // Maximum grid size subdivisions in x of the domain for parallelization
    int max_grid_size_y;  // Maximum grid size subdivisions in y of the domain for parallelization
    int max_grid_size_z;  // Maximum grid size subdivisions in z of the domain for parallelization
    int nsteps;                      // Number of time steps
    Real end_time;                   // End time of the simulation
    int write_plot_every;            // Write plot files every n steps
    int write_plot_particles_every;  // Write plot files for particles every n steps
    Real rho_in;                     // Density in g/ccm
    Real Ye_in;    // Electron fraction (dimensionless quantity)
    Real kT_in;    // Temperature in erg
    Real vupx_in;  // X-component of velocity, cm/s
    Real vupy_in;  // Y-component, cm/s
    Real vupz_in;  // Z-component, cm/s

    Real cfl_factor;

    bool do_restart;  // Flag to restart from a previous simulation
    std::string
        restart_dir;  // Directory path to restart from in case do_restart is true
    Real minimum_time_step;  // Minimum time step allowed in the simulation

    // 0 = never sort, 1 = SortParticlesByCell (plain
    // cell-major), 2 = SortParticlesForDeposition (ordering chosen by AMReX to
    // reduce atomic contention during deposition). 1 seems to work best for our
    // chunky particles with many variables.
    int particle_sort_method;

    // Deposition kernel selection.
    // 0 = amrex::ParticleToMesh scatter, one thread per particle, atomics into
    //     every stencil cell (the original).
    // 1 = one thread per (cell, grid component), accumulating that cell's
    //     particles in registers before a single atomic per stencil cell. This
    //     amortizes the atomics over the particles in a cell.
    // 2 = run both and report any component whose deposited field differs by
    //     more than a relative 1e-11 (validation only, ~2x cost).
    int deposit_method;

    // File name with particles' initial conditions
    // This includes energy, momentum, N, Nbar, phase space volume, and others.
    std::string particle_data_filename;

    // Neutrino physics parameters. See the first column of table 14.7 in http://pdg.lbl.gov/2019/reviews/rpp2019-rev-neutrino-mixing.pdf
    Real mass1, mass2, mass3;        // Neutrino masses in grams
    Real theta12, theta13, theta23;  // Neutrino mixing angles in radians
    Real alpha1, alpha2;             // Majorana phases in radians
    Real deltaCP;                    // CP-violating phases in radians

    // Vacuum Hamiltonian numerator M2 (flavor basis), indexed
    // [0 = neutrinos, 1 = antineutrinos][packed Hermitian component]. Built once
    // in Initialize() because it depends only on the masses and mixing angles;
    // the kernel just divides by the particle energy.
    Real Vvac[2][NUM_FLAVORS * NUM_FLAVORS];

    // perturbation parameters
    int perturbation_type;
    Real perturbation_wavelength_cm;
    Real perturbation_amplitude;

    // Analytic initial conditions for the N and Nbar diagonals.
    // 0 = occupations come from particle_data_filename (default)
    // 1 = occupations are set at runtime from the Gaussian
    //     n(x) = n_bg + A0 * exp(-(x - x0)^2 / (2 s0^2)), periodic in x,
    //     by FlavoredNeutrinoContainer::ApplyAnalyticInitialConditions.
    //     Requires IMFP_method = 1 (uses its energy bin edges). No
    //     perturbations are applied in this mode.
    int analytic_initial_conditions;
    Real gaussian_n_bg_ccm;  // background number density, 1/ccm
    Real gaussian_A0_ccm;    // Gaussian amplitude, 1/ccm
    Real gaussian_x0_cm;     // Gaussian center, cm
    Real gaussian_s0_cm;     // Gaussian width (standard deviation), cm

    // Absorption opacities and equilibrium neutrino chemical potentials
    int IMFP_method;  // Flag to choose the method to calculate the opacities
    int Do_Pauli_blocking;  // If 1, it will multiply the opacities by 1 / (1 - f_eq); if 0, do nothing.
    Real IMFP_abs[2][NUM_FLAVORS];
    Real IMFP_scat[2][NUM_FLAVORS];
    Real munu
        [2]
        [NUM_FLAVORS];  // equilibrium electron neutrino chemical potential in erg (CGS unist)
    Real
        energy_grid_bottom_erg;  // Bottom edge of the energy bin in erg (CGS units), IMFP_method == 1 only
    Real
        energy_grid_top_erg;  // Top edge of the energy bin in erg (CGS units), IMFP_method == 1 only

    // Attenuation to Hamiltonians
    Real attenuation_hamiltonians;  // Multiplication factor to [N,H]
    Real attenuation_vacuum;
    Real attenuation_matter;
    Real attenuation_self_interaction;

    Real attenuation_absorption_opacity;
    Real attenuation_scattering_opacity;

    // Black hole properties
    int do_blackhole;    // Flag to include a black hole in the simulation
    double bh_radius;    // Black hole radius (cm)
    double bh_center_x;  // Black hole x coordinate (cm)
    double bh_center_y;  // Black hole y coordinate (cm)
    double bh_center_z;  // Black hole z coordinate (cm)
    double
        bh_mass_cm;  // Schwarzschild mass GM/c^2 (cm). 0 = flat-space transport

    // Background matter rho, Ye, T flag
    int read_rho_T_Ye_from_table;  // Flag to read rho, Ye, T from a table

    // HDF5 table names (with full path) for EoS and NuLib tables
    std::string nuceos_table_name;  // EoS table file name
    std::string nulib_table_name;   // NuLib table file name
    std::string
        background_rho_Ye_T_table_name;  // Background matter table file name

    // Per-face boundary conditions. Index = 2*dim + side (side: 0=lo, 1=hi),
    // so order is {xlo, xhi, ylo, yhi, zlo, zhi}.
    int boundary_condition[2 * AMREX_SPACEDIM];

    int set_equilibrium_distribution;  // Flag to set the equilibrium distribution function for neutrinos and antineutrinos

    void Initialize() {
        ParmParse pp;
        coord_sys = 0;
        pp.query("coord_sys", coord_sys);
        pp.get("ncell", ncell);
        pp.get("Lx", Lx);
        pp.get("Ly", Ly);
        pp.get("Lz", Lz);
        pp.get("nppc", nppc);
        pp.get("max_grid_size_x", max_grid_size_x);
        pp.get("max_grid_size_y", max_grid_size_y);
        pp.get("max_grid_size_z", max_grid_size_z);
        pp.get("nsteps", nsteps);
        pp.get("end_time", end_time);
        pp.get("cfl_factor", cfl_factor);
        pp.get("write_plot_every", write_plot_every);
        pp.get("write_plot_particles_every", write_plot_particles_every);
        pp.get("do_restart", do_restart);
        pp.get("restart_dir", restart_dir);
        pp.get("minimum_time_step", minimum_time_step);

        // 0 = no sorting, 1 = SortParticlesByCell, 2 = SortParticlesForDeposition.
        // Defaults to 1: fastest in testing on V100
        particle_sort_method = 1;
        pp.query("particle_sort_method", particle_sort_method);

        deposit_method = 1;
        pp.query("deposit_method", deposit_method);

        // File name with particles' initial conditions
        // This includes energy, momentum, N, Nbar, phase space volume, and others.
        pp.get("particle_data_filename", particle_data_filename);

        // perturbation parameters
        pp.get("perturbation_amplitude", perturbation_amplitude);
        pp.get("perturbation_type", perturbation_type);
        if (perturbation_type == 1)
            pp.get("perturbation_wavelength_cm", perturbation_wavelength_cm);

        // analytic initial conditions (optional, defaults to the particle file)
        analytic_initial_conditions = 0;
        pp.query("analytic_initial_conditions", analytic_initial_conditions);
        gaussian_n_bg_ccm = 0.0;
        gaussian_A0_ccm = 0.0;
        gaussian_x0_cm = 0.0;
        gaussian_s0_cm = 0.0;
        if (analytic_initial_conditions == 1) {
            pp.get("gaussian_n_bg_ccm", gaussian_n_bg_ccm);
            pp.get("gaussian_A0_ccm", gaussian_A0_ccm);
            pp.get("gaussian_x0_cm", gaussian_x0_cm);
            pp.get("gaussian_s0_cm", gaussian_s0_cm);
            if (gaussian_s0_cm <= 0.0)
                amrex::Abort(
                    "analytic_initial_conditions = 1 requires gaussian_s0_cm "
                    "> 0, but got gaussian_s0_cm = " +
                    std::to_string(gaussian_s0_cm));
        } else if (analytic_initial_conditions != 0)
            amrex::Abort(
                "Unknown analytic_initial_conditions = " +
                std::to_string(analytic_initial_conditions) +
                ". Use 0 (occupations from the particle file) or 1 (Gaussian "
                "n(x) set at runtime).");

        // neutrino physics parameters for 2-flavor
        pp.get("mass1_eV", mass1);
        pp.get("mass2_eV", mass2);
        pp.get("theta12_degrees", theta12);
        pp.get("alpha1_degrees", alpha1);
        mass1 *= CGSUnitsConst::eV / PhysConst::c2;
        mass2 *= CGSUnitsConst::eV / PhysConst::c2;
        theta12 *= M_PI / 180.;
        alpha1 *= M_PI / 180.;
        if (NUM_FLAVORS >= 2) {
            pp.get("mass3_eV", mass3);
            pp.get("theta13_degrees", theta13);
            pp.get("theta23_degrees", theta23);
            pp.get("alpha2_degrees", alpha2);
            pp.get("deltaCP_degrees", deltaCP);
            mass3 *= CGSUnitsConst::eV / PhysConst::c2;
            theta13 *= M_PI / 180.;
            theta23 *= M_PI / 180.;
            alpha2 *= M_PI / 180.;
            deltaCP *= M_PI / 180.;
        }

        // Vacuum Hamiltonian numerator, evaluated once now rather than per
        // particle per timestep inside interpolate_rhs_from_mesh().
#include "generated_files/Parameters.H_Vvac_fill"

        // attenuation to hamiltonians
        pp.get("attenuation_hamiltonians", attenuation_hamiltonians);

        // Per-face boundary conditions: periodic / reflecting / outflow.
        // Each face defaults to periodic if unspecified.
        {
            const char* face_names[2 * AMREX_SPACEDIM] = {
                "bc_xlo", "bc_xhi", "bc_ylo", "bc_yhi", "bc_zlo", "bc_zhi"};
            for (int f = 0; f < 2 * AMREX_SPACEDIM; ++f) {
                std::string bc_string = "periodic";
                pp.query(face_names[f], bc_string);
                if (bc_string == "periodic")
                    boundary_condition[f] = BoundaryCondition::periodic;
                else if (bc_string == "reflecting")
                    boundary_condition[f] = BoundaryCondition::reflecting;
                else if (bc_string == "outflow")
                    boundary_condition[f] = BoundaryCondition::outflow;
                else
                    amrex::Abort("Unknown boundary condition '" + bc_string +
                                 "' for " + face_names[f] +
                                 ". Use periodic, reflecting, or outflow.");
            }
        }
        pp.get("attenuation_vacuum", attenuation_vacuum);
        pp.get("attenuation_matter", attenuation_matter);
        pp.get("attenuation_self_interaction", attenuation_self_interaction);

        // Background matter flag
        pp.get("read_rho_T_Ye_from_table", read_rho_T_Ye_from_table);
        // Background matter options
        if (read_rho_T_Ye_from_table == 0) {
            // Set constant matter field
            pp.get("rho_g_ccm", rho_in);  // Density in g/ccm
            pp.get("Ye", Ye_in);  // Electron fraction (dimensionless quantity)
            pp.get("T_MeV", kT_in);            // Temperature in erg
            kT_in *= 1e6 * CGSUnitsConst::eV;  // convert to cgs : erg
            pp.get("vupx", vupx_in);           // Velocity cm/s
            pp.get("vupy", vupy_in);           // Velocity cm/s
            pp.get("vupz", vupz_in);           // Velocity cm/s

        } else if (read_rho_T_Ye_from_table == 1) {
            // Read background matter from a table
            pp.get("background_rho_Ye_T_table_name",
                   background_rho_Ye_T_table_name);
        } else
            AMREX_ASSERT_WITH_MESSAGE(
                false,
                "only available read_rho_T_Ye_from_table values are 0 (set "
                "rho_g_ccm = ..., Ye = ..., T_MeV = ...) or 1 (provide a table "
                "with background data information)");

        // Do black hole
        pp.get("do_blackhole", do_blackhole);
        // Black hole properties
        bh_mass_cm = 0.0;
        if (do_blackhole == 1) {
            pp.get("bh_radius", bh_radius);
            pp.get("bh_center_x", bh_center_x);
            pp.get("bh_center_y", bh_center_y);
            pp.get("bh_center_z", bh_center_z);
            // Nonzero: particles follow Schwarzschild geodesics about bh_center
            pp.query("bh_mass_cm", bh_mass_cm);
            // The geodesic rhs is singular at the horizon r = 2M, so the
            // absorbing sphere must cover it
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                bh_mass_cm >= 0.0 && bh_radius >= 2.0 * bh_mass_cm,
                "bh_mass_cm must be >= 0 and bh_radius >= 2 * bh_mass_cm");
        }

        // Flag for collision term treatment
        pp.get("IMFP_method", IMFP_method);

        // The Gaussian initial condition needs the single energy bin edges
        // (energy_grid_bottom_MeV / energy_grid_top_MeV) that only
        // IMFP_method = 1 reads.
        if (analytic_initial_conditions == 1 && IMFP_method != 1)
            amrex::Abort(
                "analytic_initial_conditions = 1 requires IMFP_method = 1, "
                "but got IMFP_method = " +
                std::to_string(IMFP_method));

        for (int i = 0; i < NUM_FLAVORS; ++i) {
            IMFP_abs[0][i] = 0.0;
            IMFP_abs[1][i] = 0.0;
            IMFP_scat[0][i] = 0.0;
            IMFP_scat[1][i] = 0.0;
            munu[0][i] = 0.0;
            munu[1][i] = 0.0;
        }
        energy_grid_bottom_erg = 0.0;
        energy_grid_top_erg = 0.0;

        Do_Pauli_blocking = 0;
        set_equilibrium_distribution = 0;

        if (IMFP_method > 0) {
            // Set equilibrium distribution function for neutrinos and antineutrinos
            pp.get("attenuation_absorption_opacity",
                   attenuation_absorption_opacity);
            pp.get("attenuation_scattering_opacity",
                   attenuation_scattering_opacity);
            if (attenuation_absorption_opacity > 0.0) {
                pp.get(
                    "Do_Pauli_blocking",
                    Do_Pauli_blocking);  // If 1, it will multiply the opacities by 1 / (1 - f_eq); if 0, do nothing.
                pp.get("set_equilibrium_distribution",
                       set_equilibrium_distribution);
            }
        }

        if (IMFP_method == 0) {
            // Do nothing
        } else if (IMFP_method == 1) {
            // Energy bin edges of the particle data file, in MeV
            pp.get("energy_grid_bottom_MeV", energy_grid_bottom_erg);
            pp.get("energy_grid_top_MeV", energy_grid_top_erg);
            if (energy_grid_bottom_erg >= energy_grid_top_erg)
                amrex::Abort(
                    "IMFP_method = 1 requires energy_grid_bottom_MeV < "
                    "energy_grid_top_MeV, but got energy_grid_bottom_MeV = " +
                    std::to_string(energy_grid_bottom_erg) +
                    " and energy_grid_top_MeV = " +
                    std::to_string(energy_grid_top_erg));
            energy_grid_bottom_erg *= 1e6 * CGSUnitsConst::eV;
            energy_grid_top_erg *= 1e6 * CGSUnitsConst::eV;

            std::string name;
            if (attenuation_absorption_opacity > 0.0) {
                for (int i = 0; i < NUM_FLAVORS; i++) {
                    name = std::string("IMFP_abs") + std::to_string(i) +
                           std::string("_cm");
                    pp.get(name.c_str(), IMFP_abs[0][i]);
                    name = std::string("IMFP_abs") + std::to_string(i) +
                           std::string("bar_cm");
                    pp.get(name.c_str(), IMFP_abs[1][i]);
                    name = std::string("munu") + std::to_string(i) +
                           std::string("_MeV");
                    pp.get(name.c_str(), munu[0][i]);
                    name = std::string("munu") + std::to_string(i) +
                           std::string("bar_MeV");
                    pp.get(name.c_str(), munu[1][i]);
                    munu[0][i] *= 1e6 * CGSUnitsConst::eV;
                    munu[1][i] *= 1e6 * CGSUnitsConst::eV;
                }
            }
            if (attenuation_scattering_opacity > 0.0) {
                for (int i = 0; i < NUM_FLAVORS; i++) {
                    name = std::string("IMFP_scat") + std::to_string(i) +
                           std::string("_cm");
                    pp.get(name.c_str(), IMFP_scat[0][i]);
                    name = std::string("IMFP_scat") + std::to_string(i) +
                           std::string("bar_cm");
                    pp.get(name.c_str(), IMFP_scat[1][i]);
                }
            }
        } else if (IMFP_method == 2) {
            // HDF5 table names (with full path) for EoS and NuLib tables
            pp.get("nuceos_table_name", nuceos_table_name);
            pp.get("nulib_table_name", nulib_table_name);
        } else
            AMREX_ASSERT_WITH_MESSAGE(
                false,
                "only available opacity_method is 0(do not collisions), 1(do "
                "collisions in the contant fluid) and 2(variable background "
                "fluid conditions)");
    }
};

#endif
