#ifndef SCATTERING_DEPOSIT_H_
#define SCATTERING_DEPOSIT_H_

#include <AMReX_Array.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "FlavoredNeutrinoContainer.H"
#include "Metric.H"

// Which directions a moment block is odd in under reflection. Bit d is set iff
// block m carries an odd number of phat_d factors, in GIdx block order
// N, Fx, Fy, Fz[, Pxx, Pxy, Pxz, Pyy, Pyz, Pzz]. A reflection across a face
// Each moment's weight is a product of at most two phat components: N is 1, F_d
// is phat[d], and P_ab is phat[a]*phat[b]. Rather than store all of these per
// particle, store phat itself and form the product in the deposition loop -- one
// multiply, against 7 fewer doubles per particle at NUM_MOMENTS=3.
struct MomentDirections {
    int a, b;  // index into phat; -1 contributes a factor of 1
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr MomentDirections
moment_phat_directions(int moment) {
    return (moment == 1)   ? MomentDirections{0, -1}    // Fx
           : (moment == 2) ? MomentDirections{1, -1}    // Fy
           : (moment == 3) ? MomentDirections{2, -1}    // Fz
           : (moment == 4) ? MomentDirections{0, 0}     // Pxx
           : (moment == 5) ? MomentDirections{0, 1}     // Pxy
           : (moment == 6) ? MomentDirections{0, 2}     // Pxz
           : (moment == 7) ? MomentDirections{1, 1}     // Pyy
           : (moment == 8) ? MomentDirections{1, 2}     // Pyz
           : (moment == 9) ? MomentDirections{2, 2}     // Pzz
                           : MomentDirections{-1, -1};  // N
}

// normal to d negates phat_d, so a moment flips sign iff d appears an odd
// number of times among the phat factors that build it.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr bool moment_flips(int moment,
                                                                     int d) {
    const MomentDirections dirs = moment_phat_directions(moment);
    return (dirs.a == d) ^ (dirs.b == d);
}

static_assert(!moment_flips(0, 0), "N is a scalar");
static_assert(moment_flips(1, 0) && !moment_flips(1, 1), "Fx flips only in x");
static_assert(!moment_flips(4, 0), "Pxx has two x factors, which cancel");
static_assert(moment_flips(5, 0) && moment_flips(5, 1) && !moment_flips(5, 2),
              "Pxy flips in x and in y, but not in z");

// Accumulators for one grid component's deposition stencil, zeroed on
// construction. Declare these inside the component loop: they are written 27x
// per particle, and giving them the enclosing StencilCache's lifetime demotes
// them from registers to the thread's stack frame (+27 doubles) for ~2.5%.
template <int Width>
struct StencilSums {
    amrex::Real value[Width][Width][Width];

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE StencilSums() {
        for (int sk = 0; sk < Width; ++sk)
            for (int sj = 0; sj < Width; ++sj)
                for (int si = 0; si < Width; ++si) value[sk][sj][si] = 0.0;
    }
};

// Add every nonzero accumulator into the grid, resolving each stencil offset's
// destination and reflection sign on the fly. These were once precomputed per
// cell and reused by every grid component; now that a thread owns a single
// component there is nothing to reuse, and a stored table would cost 432 bytes
// of per-thread scratch for one use. Resolving inline also means only this
// thread's own moment is tested for a sign flip, rather than all of them.
template <int Width, typename Array4Type>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void flush_stencil(
    StencilSums<Width> sums, const Array4Type& fabarr, int grid_comp,
    int moment, int home_i, int home_j, int home_k,
    const amrex::GpuArray<int, 3>& domain_lo,
    const amrex::GpuArray<int, 3>& domain_hi,
    const amrex::GpuArray<int, 3>& reflect_lo,
    const amrex::GpuArray<int, 3>& reflect_hi) {
    for (int sk = 0; sk < Width; ++sk) {
        for (int sj = 0; sj < Width; ++sj) {
            for (int si = 0; si < Width; ++si) {
                const amrex::Real value = sums.value[sk][sj][si];
                if (value == 0.0) continue;

                // Fold offsets that land outside a reflecting face back into
                // the domain, flipping the sign once per reflected direction
                // this moment is odd in.
                int ijk[3] = {home_i + si - 1, home_j + sj - 1,
                              home_k + sk - 1};
                bool flip = false;
                for (int d = 0; d < 3; ++d) {
                    if (reflect_lo[d] && ijk[d] < domain_lo[d]) {
                        ijk[d] = 2 * domain_lo[d] - 1 - ijk[d];
                        flip ^= moment_flips(moment, d);
                    } else if (reflect_hi[d] && ijk[d] > domain_hi[d]) {
                        ijk[d] = 2 * domain_hi[d] + 1 - ijk[d];
                        flip ^= moment_flips(moment, d);
                    }
                }

                amrex::HostDevice::Atomic::Add(
                    &fabarr(ijk[0], ijk[1], ijk[2], grid_comp),
                    flip ? -value : value);
            }
        }
    }
}

// Width of the deposition stencil in each direction.
static_assert(SHAPE_FACTOR_ORDER <= 2,
              "ParticleInterpolator implements orders 0-2 only");
inline constexpr int stencil_width = 3;
inline constexpr int stencil_inv_vol_stride =
    stencil_width * stencil_width * stencil_width;

// Flat index of stencil node (si, sj, sk) inside one source cell's inv_vol table.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int stencil_node_index(
    int si, int sj, int sk) {
    return (sk * stencil_width + sj) * stencil_width + si;
}

// Inverse metric volume of each destination stencil node around one source cell.
// The table depends only on that cell, so both deposits fill it once and every
// component reuses it.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void fill_stencil_inv_vol(
    amrex::Real* dst, int home_i, int home_j, int home_k,
    const amrex::GpuArray<amrex::Real, 3>& p_lo,
    const amrex::GpuArray<amrex::Real, 3>& dxi) {
    ActiveMetric metric;
    for (int sk = 0; sk < stencil_width; ++sk) {
        for (int sj = 0; sj < stencil_width; ++sj) {
            for (int si = 0; si < stencil_width; ++si) {
                amrex::GpuArray<amrex::Real, 3> lo{}, hi{};
                cell_bounds(home_i + si - 1, home_j + sj - 1, home_k + sk - 1,
                            p_lo, dxi, lo, hi);
                const amrex::Real V_cell =
                    metric.vol(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
                dst[stencil_node_index(si, sj, sk)] = 1.0 / V_cell;
            }
        }
    }
}

// Isotropic in-scattering deposit for the cell-parallel path. Zeros the
// C_in_scat alias always. Accumulates and SumBoundary's that alias only when
// attenuation_scattering_opacity > 0.
void deposit_scattering_to_mesh_cell(const FlavoredNeutrinoContainer& neutrinos,
                                     amrex::MultiFab& state,
                                     const amrex::Geometry& geom,
                                     const TestParams* parms);

#endif
