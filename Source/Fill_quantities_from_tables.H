#ifndef FILL_QUANTITIES_FROM_TABLES_H_
#define FILL_QUANTITIES_FROM_TABLES_H_

#include <cstdio>
#include <string>

#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include "EosTableFunctions.H"
#include "NuLibTableFunctions.H"
#include "Parameters.H"

/**
 * @brief Fill neutrino and antineutrino chemical potentials according to
 *        IMFP_method (0: none, 1: constant input, 2: EoS interpolation).
 *
 * munu[0][a] is the neutrino chemical potential and munu[1][a] is the
 * antineutrino chemical potential, in erg. Every entry is written.
 * Callable from the MeshToParticle device kernel.
 */
AMREX_GPU_HOST_DEVICE
void fill_chemical_potentials(const TestParams* parms, amrex::Real rho_pp,
                              amrex::Real T_pp, amrex::Real Ye_pp,
                              const EOS_tabulated& EOS_tabulated_obj,
                              amrex::Real munu[2][NUM_FLAVORS]);

/**
 * @brief Fill attenuated absorption inverse mean free paths according to
 *        IMFP_method (0: none, 1: constant input, 2: NuLib interpolation).
 *
 * absorption_opacity_invcm[0][a] is the neutrino absorption opacity and
 * absorption_opacity_invcm[1][a] is the antineutrino absorption opacity,
 * in 1/cm. Every entry is written.
 * attenuation_absorption_opacity is applied once. If both absorption and
 * scattering attenuations are <= 0, every entry is zero and NuLib is not
 * read. energy_bin is the NuLib idx_group for IMFP_method 2 and is unused
 * otherwise. Callable from the MeshToParticle device kernel.
 */
AMREX_GPU_HOST_DEVICE
void fill_absorption_opacity(const TestParams* parms, amrex::Real rho_pp,
                             amrex::Real T_pp, amrex::Real Ye_pp,
                             const NuLib_tabulated& NuLib_tabulated_obj,
                             int energy_bin,
                             amrex::Real absorption_opacity_invcm[2][NUM_FLAVORS]);

/**
 * @brief Fill attenuated per-flavor scattering opacities according to
 *        IMFP_method (0: none, 1: constant input, 2: NuLib interpolation).
 *
 * scattering_opacity_invcm[0][a] is the neutrino scattering opacity and
 * scattering_opacity_invcm[1][a] is the antineutrino scattering opacity,
 * in 1/cm. Every entry is written. attenuation_scattering_opacity is applied
 * once. energy_bin is the NuLib idx_group for IMFP_method 2 and is unused
 * otherwise. Callable from device kernels.
 */
AMREX_GPU_HOST_DEVICE
void fill_scattering_opacity(const TestParams* parms, amrex::Real rho_pp,
                             amrex::Real T_pp, amrex::Real Ye_pp,
                             const NuLib_tabulated& NuLib_tabulated_obj,
                             int energy_bin,
                             amrex::Real scattering_opacity_invcm[2][NUM_FLAVORS]);

/**
 * @brief Fill scattering-bracket inverse mean free paths from attenuated
 *        per-flavor opacities.
 *
 * scattering_opacity_brackets_invcm[i][j] =
 *     0.5 * (scattering_opacity_invcm[0][i] + scattering_opacity_invcm[0][j]),
 * and likewise for antineutrinos into scattering_opacity_bar_brackets_invcm
 * from scattering_opacity_invcm[1]. Every entry is written, in 1/cm.
 * scattering_opacity_invcm already includes attenuation_scattering_opacity.
 * Outputs do not need to be zero-initialized. Callable from the
 * MeshToParticle device kernel.
 */
AMREX_GPU_HOST_DEVICE
void fill_scattering_brackets_opacity(
    const amrex::Real scattering_opacity_invcm[2][NUM_FLAVORS],
    amrex::Real (*scattering_opacity_brackets_invcm)[NUM_FLAVORS],
    amrex::Real (*scattering_opacity_bar_brackets_invcm)[NUM_FLAVORS]);

#endif  // FILL_QUANTITIES_FROM_TABLES_H_
