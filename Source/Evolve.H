#ifndef EVOLVE_H_
#define EVOLVE_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParticleMesh.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <FlavoredNeutrinoContainer.H>
#include "Constants.H"
#include "Metric.H"
#include "Schwarzschild.H"

namespace GIdx {
// x/y/z - direction of flux vector
// e/u/t = electron/muon/tauon
// the grid N, Fx, Fy, Fz are the LENGTH OF THE FLAVOR VECTOR
//    with units of number density. Could add total number density later
//    too, but this helps with subtractive cancellation errors
enum {
    rho,
    T,
    Ye,
    vupx,
    vupy,
    vupz,  // g/ccm, MeV, unitless, unitless (x3)
#include "generated_files/Evolve.H_fill"
    ncomp_base,  // components always present besides C_in_scat
    // Start of the isotropic in-scattering block. Runtime size is
    // number_of_c_in_scat_energies * n_c_in_scat_per_energy. Per energy:
    // neutrino Hermitian (PIdx::offset), then antineutrino.
    C_in_scat_iso = ncomp_base
};

#if NUM_FLAVORS != 2 && NUM_FLAVORS != 3
#error "NUM_FLAVORS must be 2 or 3 for isotropic scattering mesh coeffs"
#endif

// Hermitian storage per (nu or nubar) block: NF=2 -> 4, NF=3 -> 9.
constexpr int n_c_in_scat_flavor = NUM_FLAVORS * NUM_FLAVORS;
constexpr int n_c_in_scat_per_energy = 2 * n_c_in_scat_flavor;

// Mesh C_in_scat energy-bin count: 1 for IMFP_method 0/1, NuLib ngroup
// for IMFP_method 2. Independent of the particle-file number_of_energies.
inline int number_of_c_in_scat_energies = 0;

// Runtime mesh component count: base fields plus one C_in_scat Hermitian
// pair (nu + nubar) per mesh energy bin.
inline int ncomp() {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        number_of_c_in_scat_energies > 0,
        "GIdx::ncomp() requires number_of_c_in_scat_energies");
    return ncomp_base + number_of_c_in_scat_energies * n_c_in_scat_per_energy;
}

// Mesh index of C_in_scat_iso_energy_{ie}_flavor_* for energy_0based and
// flavor_offset in PIdx::offset order (nubar starts at n_c_in_scat_flavor).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int C_in_scat_iso_index(
    int energy_0based, int flavor_offset) {
    return C_in_scat_iso + energy_0based * n_c_in_scat_per_energy +
           flavor_offset;
}

extern amrex::Vector<std::string> names;

void Initialize();
}  // namespace GIdx

// Static observer's unit momentum direction pdir_bar^i = p^ibar / p^0bar, on
// the legs eulerian_tetrad builds from the mesh axes (Metric.H). Returns the
// lapse p^0bar / p^t (sqrt(f) near a black hole, 1 if flat).
// x1, x2, x3: mesh coordinates (pick the mesh rotation).
// x_cart: absolute Cartesian position in cm (the metric subtracts the BH center).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real static_frame_pdir(
    const TestParams* parms, amrex::Real pupt, amrex::Real pupx,
    amrex::Real pupy, amrex::Real pupz, amrex::Real x1, amrex::Real x2,
    amrex::Real x3, const amrex::RealVect& x_cart, amrex::Real pdir_bar[3]) {
    const ActiveSchwMetric metric(
        parms->bh_mass_cm,
        amrex::RealVect(parms->bh_center_x, parms->bh_center_y,
                        parms->bh_center_z));
    const amrex::Real inv_pupt = 1.0 / pupt;
    const FourVec p_dir = {1.0, pupx * inv_pupt, pupy * inv_pupt,
                           pupz * inv_pupt};
    // p_dir_bar[0] = p^0bar / p^t: the lapse
    const FourVec p_dir_bar = metric.tetrad_conv(p_dir, x1, x2, x3, x_cart);
    const amrex::Real inv_lapse = 1.0 / p_dir_bar[0];
    pdir_bar[0] = p_dir_bar[1] * inv_lapse;
    pdir_bar[1] = p_dir_bar[2] * inv_lapse;
    pdir_bar[2] = p_dir_bar[3] * inv_lapse;
    return p_dir_bar[0];
}

// Comoving energy p^0hat = -p.u, from the static observer's energy p0_bar and
// direction pdir_bar, and the fluid 3-velocity v that observer measures (same
// axes, units of c): p^0hat = gamma p0_bar (1 - v.pdir_bar).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real comoving_energy(
    amrex::Real p0_bar, const amrex::Real pdir_bar[3], const amrex::Real v[3]) {
    const FourVec u_bar = four_velocity(v);
    const FourVec p_bar = {p0_bar, p0_bar * pdir_bar[0], p0_bar * pdir_bar[1],
                           p0_bar * pdir_bar[2]};
    return -eta_dot(u_bar, p_bar);
}

// Fluid 3-velocity of a particle's home cell; particles in one cell share one
// comoving frame (accurate to grid resolution).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void home_cell_velocity(
    amrex::Array4<const amrex::Real> const& sarr, const amrex::IntVect& cell,
    amrex::Real v[3]) {
    v[0] = sarr(cell, GIdx::vupx);
    v[1] = sarr(cell, GIdx::vupy);
    v[2] = sarr(cell, GIdx::vupz);
}

amrex::Real compute_dt(const amrex::Geometry& geom, const MultiFab& state,
                       const TestParams* parms);

void deposit_to_mesh(const FlavoredNeutrinoContainer& neutrinos,
                     amrex::MultiFab& state, const amrex::Geometry& geom,
                     const TestParams* parms,
                     bool force_deposit_neutrino_moments);

void interpolate_hydro_to_particles(FlavoredNeutrinoContainer& neutrinos,
                                    const amrex::MultiFab& state,
                                    const amrex::Geometry& geom);

void interpolate_rhs_from_mesh(FlavoredNeutrinoContainer& neutrinos_rhs,
                               const amrex::MultiFab& state,
                               const amrex::Geometry& geom,
                               const TestParams* parms);

/**
 * @brief Sets the N and Nbar to zero for particles inside the black hole.
 *
 * This function iterates over all particles in the `FlavoredNeutrinoContainer` and sets N and Nbar to zero if particles are inside the black hole radius, so the black hole absorbs the neutrinos that fall into it.
 *
 * @param neutrinos Reference to the container holding the flavored neutrinos.
 * @param parms Pointer to the structure containing test parameters, including black hole properties.
 *
 * The function performs the following steps:
 * - Iterates over all particles in the container.
 * - Computes the distance of each particle from the black hole center.
 * - Sets N and Nbar to zero if the particle is inside the black hole radius.
 *
 */
void empty_particles_inside_blackhole(FlavoredNeutrinoContainer& neutrinos,
                                      const TestParams* parms);
#endif