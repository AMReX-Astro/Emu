#include "ScatteringDeposit.H"

#include <cmath>

#include "Constants.H"
#include "Evolve.H"
#include "Fill_quantities_from_tables.H"
#include "Metric.H"
#include "NuLibTable.H"
#include "NuLibTableFunctions.H"
#include "ParticleInterpolator.H"

using namespace amrex;

// Per-particle isotropic in-scattering fields, stored in bin order. Raw shape
// weights do not include Cartesian inv_cell_volume; V_cell of the destination
// stencil cell is applied in the scattering gather.
struct ParticleScattering {
    // [x/y/z][stencil offset]
    amrex::Real shape_raw[3][stencil_width];
    // attenuated nu / nubar, 1/cm
    amrex::Real scattering_opacity_invcm[2][NUM_FLAVORS];
    // Vphase / V_phase_without_volume
    amrex::Real vphase_over_vphase;
    int energy_bin;
    int pad;
};

static_assert(sizeof(ParticleScattering) ==
                  (3 * stencil_width + 2 * NUM_FLAVORS + 2) *
                      sizeof(amrex::Real),
              "ParticleScattering must stay padding-free and sector-aligned");

void deposit_scattering_to_mesh_cell(const FlavoredNeutrinoContainer& neutrinos,
                                     MultiFab& state, const Geometry& geom,
                                     const TestParams* parms) {
    BL_PROFILE("deposit_scattering_to_mesh_cell()");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        parms->particle_sort_method == 1,
        "deposit_method=1 expects particle_sort_method=1 (sort by cell)");

    const auto p_lo = geom.ProbLoArray();
    const auto dxi = geom.InvCellSizeArray();
    const Box& domain = geom.Domain();

    // Disjoint alias for isotropic in-scattering. Zero even when the
    // scattering ParallelFor is skipped (attenuation == 0), so leftover
    // C_in_scat from a prior deposit_method==2 atomic pass cannot survive.
    const int n_scat_comps =
        GIdx::number_of_c_in_scat_energies * GIdx::n_c_in_scat_per_energy;
    MultiFab scat_state(state, amrex::make_alias, GIdx::C_in_scat_iso,
                        n_scat_comps);
    scat_state.setVal(0.0);

    if (parms->attenuation_scattering_opacity > 0.0) {
        using namespace nulib_private;
        NuLib_tabulated NuLib_tabulated_obj(
            alltables_nulib, logrho_nulib, logtemp_nulib, yes_nulib,
            helperVarsReal_nulib, helperVarsInt_nulib);
        const int nulib_ngroup =
            (parms->IMFP_method == 2) ? NULIBVAR_INT(ngroup) : 0;
        NuLib_energies NuLib_energies_obj(
            (parms->IMFP_method == 2) ? energy_bottom : nullptr,
            (parms->IMFP_method == 2) ? energy_top : nullptr, nulib_ngroup);

        // Set actual shape factor order to 0 in any unit-length direction
        const int shape_order_i =
            geom.Domain().length(0) > 1 ? SHAPE_FACTOR_ORDER : 0;
        const int shape_order_j =
            geom.Domain().length(1) > 1 ? SHAPE_FACTOR_ORDER : 0;
        const int shape_order_k =
            geom.Domain().length(2) > 1 ? SHAPE_FACTOR_ORDER : 0;

        // get boundary information
        const amrex::GpuArray<int, 3> domain_lo{
            domain.smallEnd(0), domain.smallEnd(1), domain.smallEnd(2)};
        const amrex::GpuArray<int, 3> domain_hi{
            domain.bigEnd(0), domain.bigEnd(1), domain.bigEnd(2)};
        const amrex::GpuArray<int, 3> reflect_lo{
            parms->boundary_condition[0] == BoundaryCondition::reflecting,
            parms->boundary_condition[2] == BoundaryCondition::reflecting,
            parms->boundary_condition[4] == BoundaryCondition::reflecting};
        const amrex::GpuArray<int, 3> reflect_hi{
            parms->boundary_condition[1] == BoundaryCondition::reflecting,
            parms->boundary_condition[3] == BoundaryCondition::reflecting,
            parms->boundary_condition[5] == BoundaryCondition::reflecting};

        constexpr int comps_per_block = PIdx::N00_Rebar - PIdx::N00_Re;

        using ParIter = typename FlavoredNeutrinoContainer::ParConstIterType;
        for (ParIter pti(neutrinos, 0); pti.isValid(); ++pti) {
            const auto& tile = pti.GetParticleTile();
            const int num_particles = tile.numParticles();
            if (num_particles == 0) continue;
            const auto& ptd = tile.getConstParticleTileData();

            // Grow by one cell: positions are synchronized every RK stage, so a
            // particle can have drifted out of its valid box since the last
            // Redistribute. Binning that layer gives it a bin and a thread, and
            // its stencil then reaches at most ngrow cells out, where SumBoundary
            // picks it up. Without this the deposit would be silently dropped.
            const Box box = amrex::grow(pti.validbox(), 1);
            const auto box_lo = amrex::lbound(box);
            const auto box_len = amrex::length(box);
            const int num_cells = box_len.x * box_len.y * box_len.z;

            // DenseBins records the particle index boundaries that divide
            // particles into different grid cells. The lambda returns the
            // linearized cell index for each particle
            amrex::DenseBins<FlavoredNeutrinoContainer::ConstPTDType> bins;
            {
                BL_PROFILE("deposit_scattering_to_mesh_cell::bin");
                bins.build(
                    num_particles, ptd, num_cells,
                    [=] AMREX_GPU_DEVICE(
                        const FlavoredNeutrinoContainer::ConstPTDType&
                            tile_data,
                        int index) noexcept -> unsigned int {
                        const amrex::IntVect cell = amrex::getParticleCell(
                            tile_data, index, p_lo, dxi, domain);
                        const int local_i = cell[0] - box_lo.x;
                        const int local_j = cell[1] - box_lo.y;
                        const int local_k = cell[2] - box_lo.z;
                        AMREX_ASSERT(local_i >= 0 && local_i < box_len.x &&
                                     local_j >= 0 && local_j < box_len.y &&
                                     local_k >= 0 && local_k < box_len.z);
                        return static_cast<unsigned int>(
                            (local_k * box_len.y + local_j) * box_len.x +
                            local_i);
                    });
            }

            const auto* bin_offsets = bins.offsetsPtr();
            const auto* bin_order = bins.permutationPtr();

            amrex::Gpu::DeviceVector<ParticleScattering> scattering_storage(
                num_particles);
            ParticleScattering* scattering = scattering_storage.dataPtr();
            {
                BL_PROFILE("deposit_scattering_to_mesh_cell::precompute");
                amrex::ParallelFor(num_particles, [=] AMREX_GPU_DEVICE(
                                                      int sorted_index) {
                    const int p_index = bin_order[sorted_index];
                    FlavoredNeutrinoContainer::FNParticleConstView p{ptd,
                                                                     p_index};

                    const amrex::IntVect home_cell =
                        amrex::getParticleCell(ptd, p_index, p_lo, dxi, domain);

                    const ParticleInterpolator<SHAPE_FACTOR_ORDER> shape_i(
                        (p.pos(0) - p_lo[0]) * dxi[0], shape_order_i);
                    const ParticleInterpolator<SHAPE_FACTOR_ORDER> shape_j(
                        (p.pos(1) - p_lo[1]) * dxi[1], shape_order_j);
                    const ParticleInterpolator<SHAPE_FACTOR_ORDER> shape_k(
                        (p.pos(2) - p_lo[2]) * dxi[2], shape_order_k);

                    ParticleScattering& particle_scattering =
                        scattering[sorted_index];
                    particle_scattering.pad = 0;
                    for (int s = 0; s < stencil_width; ++s) {
                        const int cell_i = home_cell[0] + s - 1;
                        const int cell_j = home_cell[1] + s - 1;
                        const int cell_k = home_cell[2] + s - 1;
                        const int index_i = cell_i - shape_i.first();
                        const int index_j = cell_j - shape_j.first();
                        const int index_k = cell_k - shape_k.first();
                        particle_scattering.shape_raw[0][s] =
                            (index_i >= 0 && index_i <= shape_order_i)
                                ? shape_i(cell_i)
                                : 0.0;
                        particle_scattering.shape_raw[1][s] =
                            (index_j >= 0 && index_j <= shape_order_j)
                                ? shape_j(cell_j)
                                : 0.0;
                        particle_scattering.shape_raw[2][s] =
                            (index_k >= 0 && index_k <= shape_order_k)
                                ? shape_k(cell_k)
                                : 0.0;
                    }

                    const Real T_pp = p.rdata(PIdx::T_erg);
                    const Real Ye_pp = p.rdata(PIdx::Ye);
                    const Real rho_pp = p.rdata(PIdx::rho_g_inv_ccm);

                    int energy_bin = 0;
                    if (parms->IMFP_method == 2) {
                        energy_bin = NuLib_energies_obj.find_energy_bin(
                            p.rdata(PIdx::pupt));
                    }
                    particle_scattering.energy_bin = energy_bin;

                    // Attenuated per-flavor scattering opacities, in 1/cm.
                    // The helper writes every entry and applies attenuation
                    // once. A nonpositive attenuation returns zeros.
                    fill_scattering_opacity(
                        parms, rho_pp, T_pp, Ye_pp, NuLib_tabulated_obj,
                        energy_bin,
                        particle_scattering.scattering_opacity_invcm);

                    // IMFP_method 0 has no energy edges; skip rather than using
                    // uninitialized E_bottom_erg / E_top_erg (atomic kernel bug).
                    particle_scattering.vphase_over_vphase = 0.0;
                    if (parms->IMFP_method == 2 || parms->IMFP_method == 1) {
                        Real E_bottom_erg;
                        Real E_top_erg;
                        if (parms->IMFP_method == 2) {
                            const double* energy_top_all =
                                NuLib_energies_obj.get_energy_top_nulib();
                            const double* energy_bottom_all =
                                NuLib_energies_obj.get_energy_bottom_nulib();
                            E_bottom_erg = energy_bottom_all[energy_bin] *
                                           (1e6 * CGSUnitsConst::eV);
                            E_top_erg = energy_top_all[energy_bin] *
                                        (1e6 * CGSUnitsConst::eV);
                        } else {
                            E_bottom_erg = parms->energy_grid_bottom_erg;
                            E_top_erg = parms->energy_grid_top_erg;
                        }
                        const Real V_phase_without_volume =
                            4.0 * MathConst::pi *
                            ((pow(E_top_erg, 3) - pow(E_bottom_erg, 3)) / 3.0);
                        particle_scattering.vphase_over_vphase =
                            p.rdata(PIdx::Vphase) / V_phase_without_volume;
                    }
                });
            }

            auto scatarr = scat_state[pti].array();
            constexpr int n_scat_per_energy = GIdx::n_c_in_scat_per_energy;
            constexpr int n_scat_flavor = GIdx::n_c_in_scat_flavor;
            const int num_cell_scat_comps = num_cells * n_scat_comps;
            BL_PROFILE_VAR("deposit_scattering_to_mesh_cell::gather",
                           blp_gather_scat);
            amrex::ParallelFor(num_cell_scat_comps, [=] AMREX_GPU_DEVICE(
                                                        int task) {
                const int cell_index = task / n_scat_comps;
                const int scat_comp = task - cell_index * n_scat_comps;

                const int energy_target = scat_comp / n_scat_per_energy;
                const int flavor_offset =
                    scat_comp - energy_target * n_scat_per_energy;
                const int nunubar = flavor_offset / n_scat_flavor;
                const int herm_comp = flavor_offset - nunubar * n_scat_flavor;

                int flavor_a = -1;
                for (int a = 0; a < NUM_FLAVORS; ++a) {
                    if (herm_comp == PIdx::offset(a, a, PIdx::Re)) {
                        flavor_a = a;
                        break;
                    }
                }
                if (flavor_a < 0) return;

                const int particle_begin = bin_offsets[cell_index];
                const int particle_end = bin_offsets[cell_index + 1];
                if (particle_begin == particle_end) return;

                const int home_i = box_lo.x + (cell_index % box_len.x);
                const int home_j =
                    box_lo.y + ((cell_index / box_len.x) % box_len.y);
                const int home_k =
                    box_lo.z + (cell_index / (box_len.x * box_len.y));

                amrex::Real inv_vol[stencil_width][stencil_width]
                                   [stencil_width];
                ActiveMetric metric;
                for (int sk = 0; sk < stencil_width; ++sk) {
                    for (int sj = 0; sj < stencil_width; ++sj) {
                        for (int si = 0; si < stencil_width; ++si) {
                            amrex::GpuArray<amrex::Real, 3> lo{}, hi{};
                            cell_bounds(home_i + si - 1, home_j + sj - 1,
                                        home_k + sk - 1, p_lo, dxi, lo, hi);
                            const amrex::Real V_cell = metric.vol(
                                lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
                            inv_vol[sk][sj][si] = 1.0 / V_cell;
                        }
                    }
                }

                const int particle_component_index =
                    PIdx::N00_Re + nunubar * comps_per_block + herm_comp;

                StencilSums<stencil_width> sums;
                for (int sorted_index = particle_begin;
                     sorted_index < particle_end; ++sorted_index) {
                    const ParticleScattering& particle_scattering =
                        scattering[sorted_index];
                    if (particle_scattering.energy_bin != energy_target ||
                        particle_scattering.vphase_over_vphase == 0.0) {
                        continue;
                    }

                    const amrex::Real value =
                        ptd.rdata(particle_component_index)
                            [bin_order[sorted_index]] *
                        particle_scattering
                            .scattering_opacity_invcm[nunubar][flavor_a] *
                        particle_scattering.vphase_over_vphase;

                    for (int sk = 0; sk < stencil_width; ++sk) {
                        const amrex::Real weight_k =
                            particle_scattering.shape_raw[2][sk];
                        for (int sj = 0; sj < stencil_width; ++sj) {
                            const amrex::Real weight_jk =
                                weight_k * particle_scattering.shape_raw[1][sj];
                            for (int si = 0; si < stencil_width; ++si) {
                                sums.value[sk][sj][si] +=
                                    weight_jk *
                                    particle_scattering.shape_raw[0][si] *
                                    value * inv_vol[sk][sj][si];
                            }
                        }
                    }
                }

                flush_stencil(sums, scatarr, scat_comp, 0, home_i, home_j,
                              home_k, domain_lo, domain_hi, reflect_lo,
                              reflect_hi);
            });
            BL_PROFILE_VAR_STOP(blp_gather_scat);

            // Sync to prevent work on another box from overwriting the
            // DenseBins and scattering storage before the kernels finish
            // using them.
            amrex::Gpu::streamSynchronize();
        }
    }

    scat_state.SumBoundary(geom.periodicity());
}
