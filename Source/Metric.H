//singularities not handled yet

#ifndef METRIC_H_
#define METRIC_H_

#include <AMReX.H>
#include <AMReX_REAL.H>
#include <AMReX_RealVect.H>
#include <AMReX_SPACE.H>
#include "FlavoredNeutrinoContainer.H"

#include <cmath>

//FlavoredNeutrinoContainer::ParticleType p;

using FourVec = amrex::GpuArray<amrex::Real, 4>;
using Mat4 = amrex::GpuArray<amrex::GpuArray<amrex::Real, 4>, 4>;
//using Mat8 = amrex::GpuArray<amrex::GpuArray<amrex::Real, 8>, 8>;
using Christoffel =
    amrex::GpuArray<amrex::GpuArray<amrex::GpuArray<amrex::Real, 4>, 4>, 4>;
using GeodesicArray =
    amrex::GpuArray<amrex::Real, 8>;  //for 4-position and then 4-momentum

// A handle to one particle's attributes in the tile's SoA storage.
using EParticle = FlavoredNeutrinoContainer::FNParticleView;

// upper and lower bounds of cell (i,j,k)
AMREX_GPU_DEVICE AMREX_GPU_HOST inline void cell_bounds(
    int i, int j, int k, const amrex::GpuArray<amrex::Real, 3>& p_lo,
    const amrex::GpuArray<amrex::Real, 3>& dxi,
    amrex::GpuArray<amrex::Real, 3>& lo, amrex::GpuArray<amrex::Real, 3>& hi) {
    lo = {p_lo[0] + i / dxi[0], p_lo[1] + j / dxi[1], p_lo[2] + k / dxi[2]};
    hi = {p_lo[0] + (i + 1) / dxi[0], p_lo[1] + (j + 1) / dxi[1],
          p_lo[2] + (k + 1) / dxi[2]};
}

// V' = R dot V
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec mat_vec(const Mat4& R,
                                                       const FourVec& V) {
    FourVec out{};
    for (int mu = 0; mu < 4; mu++)
        for (int nu = 0; nu < 4; nu++) out[mu] += R[mu][nu] * V[nu];
    return out;
}
// V' = R^T dot V'
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec mat_T_vec(const Mat4& R,
                                                         const FourVec& V) {
    FourVec out{};
    for (int mu = 0; mu < 4; mu++)
        for (int nu = 0; nu < 4; nu++) out[mu] += R[nu][mu] * V[nu];
    return out;
}
// Minkowski product (-+++), components in an orthonormal frame
AMREX_GPU_DEVICE AMREX_GPU_HOST inline amrex::Real eta_dot(const FourVec& a,
                                                           const FourVec& b) {
    return -a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

// Fluid 4-velocity in the orthonormal (Eulerian) frame from the 3-velocity
// that frame measures, v in units of c, on the same axes as the frame.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec four_velocity(
    const amrex::Real v[3]) {
    const amrex::Real lorentz_factor =
        1.0 / std::sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    return {lorentz_factor, lorentz_factor * v[0], lorentz_factor * v[1],
            lorentz_factor * v[2]};
}

// G(a,b) = G_mu nu a^mu b^nu, for any inner product G: the coordinate metric
// g_mu nu (coordinate components) or eta (orthonormal-frame components)
AMREX_GPU_DEVICE AMREX_GPU_HOST inline amrex::Real g_dot(const Mat4& G,
                                                         const FourVec& a,
                                                         const FourVec& b) {
    amrex::Real s = 0.0;
    for (int mu = 0; mu < 4; ++mu)
        for (int nu = 0; nu < 4; ++nu) s += G[mu][nu] * a[mu] * b[nu];
    return s;
}

// det of the spatial block g = g_ij
AMREX_GPU_DEVICE AMREX_GPU_HOST inline amrex::Real spatial_det(const Mat4& g) {
    return g[1][1] * (g[2][2] * g[3][3] - g[2][3] * g[3][2]) -
           g[1][2] * (g[2][1] * g[3][3] - g[2][3] * g[3][1]) +
           g[1][3] * (g[2][1] * g[3][2] - g[2][2] * g[3][1]);
}

// Orthonormal tetrad by modified Gram-Schmidt with choice of inputs:
//   G:     inner product the components of b are expressed in coordinate metric or eta
//   b:     trial vectors
// Requires the trial vectors be linearly independent and leg 0 is still
// timelike once the earlier legs are projected out.
// Returns rows E_mu[a] = e_(a) with G(E_mu[a], E[b]) = eta_ab.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline Mat4 gram_schmidt(const Mat4& G,
                                                         const Mat4& b,
                                                         const int order[4]) {
    const amrex::Real eta[4] = {-1.0, 1.0, 1.0, 1.0};
    Mat4 E{};
    for (int k = 0; k < 4; ++k) {
        const int a = order[k];
        FourVec w = b[a];
        // Two full projection passes. One pass is exact in exact arithmetic;
        // the second removes the roundoff left by the first.
        for (int pass = 0; pass < 2; ++pass) {
            // Remove from w its component along each leg already built.
            // Modified Gram-Schmidt: each coefficient uses the current, partly
            // projected w. Coefficient G(w, e_c) / G(e_c, e_c), and dividing
            // by G(e_c, e_c) = eta[c] = +-1 is the same as multiplying by it.
            for (int j = 0; j < k; ++j) {
                const int c = order[j];
                const amrex::Real coef = eta[c] * g_dot(G, w, E[c]);
                for (int mu = 0; mu < 4; ++mu) w[mu] -= coef * E[c][mu];
            }
        }
        // Normalize so that G(e_a, e_a) = eta[a]
        const amrex::Real n = std::sqrt(eta[a] * g_dot(G, w, w));
        for (int mu = 0; mu < 4; ++mu) E[a][mu] = w[mu] / n;
    }
    return E;
}

// Eulerian orthonormal tetrad (the static observer's, for a static metric).
// g: metric in the particle's (Cartesian) chart. Ebar = tetrad with row 0 =
// d_t and rows 1-3 = the mesh's unit axes in Cartesian components.
// The spatial legs are built first, so span hypersurfaces of constant t.
// The timelike leg is then built orthogonal to the spatial legs.
// the unit normal n, with n^t > 0. Rows: E[0] = n.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline Mat4 eulerian_tetrad(const Mat4& g,
                                                            const Mat4& Ebar) {
    const int order[4] = {1, 2, 3, 0};
    return gram_schmidt(g, Ebar, order);
}

// Comoving orthonormal tetrad. u_hat: fluid 4-velocity in Eulerian-frame
// components, using the Minkowski inner product. u is built first, so E[0] = u
// exactly; the trial vectors for the spatial legs are the frame's own axes.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline Mat4 comoving_tetrad(
    const FourVec& u_hat) {
    Mat4 eta{};
    eta[0][0] = -1.0;
    eta[1][1] = eta[2][2] = eta[3][3] = 1.0;
    Mat4 b{};
    b[0] = u_hat;
    b[1][1] = b[2][2] = b[3][3] = 1.0;
    const int order[4] = {0, 1, 2, 3};
    return gram_schmidt(eta, b, order);
}

// Coordinate components -> components in tetrad E: V^(a) = eta^aa g(e_(a), V)
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec to_frame(const Mat4& g,
                                                        const Mat4& E,
                                                        const FourVec& V) {
    return {-g_dot(g, E[0], V), g_dot(g, E[1], V), g_dot(g, E[2], V),
            g_dot(g, E[3], V)};
}
// Eulerian-frame components -> comoving components: V^(a) = eta^aa <e_(a), V>
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec to_comoving(const Mat4& E,
                                                           const FourVec& V) {
    return {-eta_dot(E[0], V), eta_dot(E[1], V), eta_dot(E[2], V),
            eta_dot(E[3], V)};
}
// Inverse of either: V = sum_a V^(a) e_(a)
AMREX_GPU_DEVICE AMREX_GPU_HOST inline FourVec from_frame(const Mat4& E,
                                                          const FourVec& Vhat) {
    return mat_T_vec(E, Vhat);
}

//abstract base class- Metric

class Metric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual ~Metric() = default;

    //static amrex::Real detg(const amrex::RealVect& x);

    //convert 4-postion and 4-momentum from cartesian to chosen coordinate
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual void coord_conv(
        EParticle& p) const = 0;

    //returns converted coordinates ( cartesian to curvilieanr ). Does not alter particle values
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual FourVec pos_conv(
        EParticle& p) const = 0;

    //convert 4-postion and 4-momentum from chosen coordinate to cartesian
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual void coord_conv_inv(
        EParticle& p) const = 0;

    //returns converted coordinates ( curvilinear to cartesian ). Does not alter particle values
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual FourVec pos_conv_inv(
        EParticle& p) const = 0;

    //Jacobian needed for the forward conversion. Called with converted p.
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual Mat4 jacobian(
        const EParticle& p) const = 0;

    //Jacobian for the inverse conversion. called with converted p.
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual Mat4 jacobian_inv(
        const EParticle& p) const = 0;

    // Coordinate 4-vector (Cartesian components) -> orthonormal components of the
    // Eulerian observer, along the mesh's orthonormal axes.
    // Flat spacetime: the mesh rotation R only. Schw* classes override this pair.
    // x_cart: Cartesian position (cm); unused in flat spacetime.
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual FourVec tetrad_conv(
        const FourVec& V, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const {
        amrex::ignore_unused(x_cart);
        return mat_vec(tetrad_rotation(x1, x2, x3), V);
    }
    // Inverse of tetrad_conv. Flat: R is orthogonal, so R^T.
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual FourVec tetrad_conv_inv(
        const FourVec& Vhat, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const {
        amrex::ignore_unused(x_cart);
        return mat_T_vec(tetrad_rotation(x1, x2, x3), Vhat);
    }
    // Rotation from Cartesian axes to the mesh's orthonormal axes at (x1,x2,x3).
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual Mat4 tetrad_rotation(
        amrex::Real x1, amrex::Real x2, amrex::Real x3) const = 0;

    //The metric
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual Mat4 gmunu(
        const EParticle& p) const = 0;

    //sqrt(-g) where g is det(gmunu)
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const = 0;

    //dot product of two 4-vectors
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real dot(const FourVec& a,
                                                    const FourVec& b,
                                                    const EParticle& p) const {
        const Mat4 g = gmunu(p);
        amrex::Real s = 0.0;
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) {
                s += g[mu][nu] * a[mu] * b[nu];
            }
        }
        return s;
    }

    //function to get the Christoffel symbols
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual Christoffel christoffel(
        const EParticle& p) const = 0;

    //rhs of the geodesic equations
    AMREX_GPU_DEVICE AMREX_GPU_HOST GeodesicArray
    geodesic_rhs(EParticle& p) const {
        coord_conv(p);

        const GeodesicArray rhs = geodesic_rhs_from(p, christoffel(p));

        coord_conv_inv(p);

        return rhs;
    }

    // rhs calculated from christoffel symbols, particle positions
    // using the geodesic equations in whatever coordinates p and Gamma are
    // already expressed in (no coordinate conversion is done here). Static so
    // that derived metrics which evaluate Gamma in a frame other than their
    // native one (e.g. Schwarzschild.H) can reuse the same equations.
    AMREX_GPU_DEVICE AMREX_GPU_HOST static GeodesicArray geodesic_rhs_from(
        const EParticle& p, const Christoffel& Gamma) {
        GeodesicArray Y{
            p.rdata(PIdx::time), p.rdata(PIdx::x),    p.rdata(PIdx::y),
            p.rdata(PIdx::z),    p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
            p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)

        };
        // dx/lambda * (dt/dlambda)^-1 = p^t. dt/dlambda = p^t
        // we integrate in Emu over coordinate time, not proper time at specific locations
        const amrex::Real denom = Y[4];

        GeodesicArray
            rhs{};  //first 4 components will store the postion equations rhs and the last 4 componenets will store momentum geoodesic equation rhs

        for (int mu = 0; mu < 4;
             mu++) {  //looping over the position geodesic equations
            rhs[mu] = Y[4 + mu] / denom;
        }

        // writing the momentum geodesic equations
        for (int mu = 0; mu < 4; ++mu) {
            rhs[4 + mu] = 0.0;  // initializing all the momentum rhs to 0.
            for (int alpha = 0; alpha < 4; ++alpha) {
                for (int beta = 0; beta < 4; ++beta) {
                    rhs[4 + mu] -= Gamma[mu][alpha][beta] * Y[4 + alpha] *
                                   Y[4 + beta] / denom;
                }
            }
        }

        return rhs;
    }

    // Find the volume of a cell
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual amrex::Real vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min, amrex::Real x3_max) const = 0;

    // Minimum resolvable cell length, used for the translation CFL limit in compute_dt.
    AMREX_GPU_DEVICE AMREX_GPU_HOST virtual amrex::Real min_length(
        const amrex::GpuArray<amrex::Real, 3>& dx,
        const amrex::GpuArray<amrex::Real, 3>& p_lo,
        const amrex::GpuArray<amrex::Real, 3>& p_hi,
        const amrex::GpuArray<int, 3>& ncell) const = 0;
};

// child class- CartesianMetric

class CartesianMetric : public Metric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv(
        EParticle& p) const override {}

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv(EParticle& p) const override {
        FourVec pos_new = {p.rdata(PIdx::time), p.rdata(PIdx::x),
                           p.rdata(PIdx::y), p.rdata(PIdx::z)};

        return pos_new;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv_inv(
        EParticle& p) const override {}

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv_inv(EParticle& p) const override {
        FourVec pos_new = {p.rdata(PIdx::time), p.rdata(PIdx::x),
                           p.rdata(PIdx::y), p.rdata(PIdx::z)};

        return pos_new;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian(const EParticle& p) const override {
        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = 1.0;
        J[2][2] = 1.0;
        J[3][3] = 1.0;

        return J;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian_inv(const EParticle& p) const override {
        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = 1.0;
        J[2][2] = 1.0;
        J[3][3] = 1.0;

        return J;
    }

    // Cartesian mesh axes are already the Cartesian axes: R = identity.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4 tetrad_rotation(
        amrex::Real x1, amrex::Real x2, amrex::Real x3) const override {
        amrex::ignore_unused(x1, x2, x3);
        Mat4 R{};
        for (int mu = 0; mu < 4; mu++)
            for (int nu = 0; nu < 4; nu++) R[mu][nu] = (mu == nu) ? 1.0 : 0.0;
        return R;
    }

    // Shortcut overrides: skip the identity multiply in cartesian tetrad_conv and tetrad_conv_inv.
    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    tetrad_conv(const FourVec& V, amrex::Real x1, amrex::Real x2,
                amrex::Real x3, const amrex::RealVect& x_cart) const override {
        amrex::ignore_unused(x1, x2, x3, x_cart);
        return V;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec tetrad_conv_inv(
        const FourVec& Vhat, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const override {
        amrex::ignore_unused(x1, x2, x3, x_cart);
        return Vhat;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        Mat4 g{};
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) g[mu][nu] = 0.0;
        }
        g[0][0] = -1.0;
        g[1][1] = 1.0;
        g[2][2] = 1.0;
        g[3][3] = 1.0;
        return g;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const override {
        return 1.0;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        Christoffel Gamma{};

        for (int alpha = 0; alpha < 4; ++alpha) {
            for (int mu = 0; mu < 4; ++mu) {
                for (int nu = 0; nu < 4; ++nu) {
                    Gamma[alpha][mu][nu] = 0.0;
                }
            }
        }

        return Gamma;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min,
        amrex::Real x3_max) const override {
        const amrex::Real v =
            (x1_max - x1_min) * (x2_max - x2_min) * (x3_max - x3_min);

        return v;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real min_length(
        const amrex::GpuArray<amrex::Real, 3>& dx,
        const amrex::GpuArray<amrex::Real, 3>& p_lo,
        const amrex::GpuArray<amrex::Real, 3>& p_hi,
        const amrex::GpuArray<int, 3>& ncell) const override {
        amrex::ignore_unused(p_lo, p_hi, ncell);
        // Cartesian: (dx1,dx2,dx3) = (dx,dy,dz)
        return std::min({dx[0], dx[1], dx[2]});
    }
};

// child class- CylindricalMetric

class CylindricalMetric : public Metric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv(
        EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        //position coord conversion
        const amrex::Real r =
            std::sqrt(x1 * x1 + x2 * x2);            // r= sqrt(x^2 + y^2)
        const amrex::Real phi = std::atan2(x2, x1);  // phi= arctan(y/x)

        p.rdata(PIdx::x) = r;
        p.rdata(PIdx::y) = phi;

        //momentum coord conversersion
        const Mat4 J = jacobian(p);

        FourVec p_old = {
            p.rdata(PIdx::pupt), p.rdata(PIdx::pupx), p.rdata(PIdx::pupy),
            p.rdata(PIdx::pupz)};  // original 4-momentum in cartesian

        FourVec p_new{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                p_new[mu] += J[mu][nu] * p_old[nu];
            }
        }
        p.rdata(PIdx::pupt) = p_new[0];
        p.rdata(PIdx::pupx) = p_new[1];
        p.rdata(PIdx::pupy) = p_new[2];
        p.rdata(PIdx::pupz) = p_new[3];
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv(EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        //position coord conversion
        const amrex::Real r =
            std::sqrt(x1 * x1 + x2 * x2);            // r= sqrt(x^2 + y^2)
        const amrex::Real phi = std::atan2(x2, x1);  // phi= arctan(y/x)

        FourVec pos_new = {p.rdata(PIdx::time), r, phi, p.rdata(PIdx::z)};

        return pos_new;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv_inv(
        EParticle& p) const override {
        //momentum coord inverse conversersion
        const Mat4 J = jacobian_inv(p);

        FourVec p_old = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                         p.rdata(PIdx::pupy),
                         p.rdata(PIdx::pupz)};  // 4-momentum in cylindrical

        FourVec p_new{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                p_new[mu] += J[mu][nu] * p_old[nu];
            }
        }

        p.rdata(PIdx::pupt) = p_new[0];
        p.rdata(PIdx::pupx) = p_new[1];
        p.rdata(PIdx::pupy) = p_new[2];
        p.rdata(PIdx::pupz) = p_new[3];

        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);

        //position coord inverse conversion
        const amrex::Real x = x1 * std::cos(x2);  //x=r*cos(phi)
        const amrex::Real y = x1 * std::sin(x2);  //y=r*sin(phi)

        p.rdata(PIdx::x) = x;
        p.rdata(PIdx::y) = y;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv_inv(EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);

        //position coord inverse conversion
        const amrex::Real x = x1 * std::cos(x2);  //x=r*cos(phi)
        const amrex::Real y = x1 * std::sin(x2);  //y=r*sin(phi)

        FourVec pos_old = {p.rdata(PIdx::time), x, y, p.rdata(PIdx::z)};

        return pos_old;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian(const EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);

        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = std::cos(x2);        //cos(phi)
        J[1][2] = std::sin(x2);        //sin(phi)
        J[2][1] = -std::sin(x2) / x1;  //-sin(phi)/r
        J[2][2] = std::cos(x2) / x1;   //cos(phi)/r
        J[3][3] = 1.0;

        return J;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian_inv(const EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);

        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = std::cos(x2);        //cos(phi)
        J[1][2] = -x1 * std::sin(x2);  //-r*sin(phi)
        J[2][1] = std::sin(x2);        //sin(phi)
        J[2][2] = x1 * std::cos(x2);   //r*cos(phi)
        J[3][3] = 1.0;

        return J;
    }

    // Rows are the mesh unit vectors (rho_hat, phi_hat, z_hat) in Cartesian
    // components at mesh coordinates (x1,x2,x3) = (rho, phi, z).
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4 tetrad_rotation(
        amrex::Real x1, amrex::Real x2, amrex::Real x3) const override {
        amrex::ignore_unused(x1, x3);  // depends on phi only
        Mat4 R{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                R[mu][nu] = 0.0;
            }
        }

        R[0][0] = 1.0;
        R[1][1] = std::cos(x2);   //cos(phi)
        R[1][2] = std::sin(x2);   //sin(phi)
        R[2][1] = -std::sin(x2);  //-sin(phi)
        R[2][2] = std::cos(x2);   //cos(phi)
        R[3][3] = 1.0;

        return R;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        const amrex::Real x = p.rdata(PIdx::x);
        const amrex::Real y = p.rdata(PIdx::y);
        const amrex::Real r = std::sqrt(x * x + y * y);

        Mat4 g{};
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) g[mu][nu] = 0.0;
        }
        g[0][0] = -1.0;
        g[1][1] = 1.0;
        g[2][2] = r * r;
        g[3][3] = 1.0;
        return g;
    }

    // NOTE: flat classes read pos_mesh as Cartesian (x,y,z); Schw* classes as mesh coords.
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const override {
        const amrex::Real x = pos_mesh[0];
        const amrex::Real y = pos_mesh[1];
        const amrex::Real r = std::sqrt(x * x + y * y);

        return r;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        const amrex::Real r = p.rdata(PIdx::x);

        Christoffel Gamma{};

        for (int alpha = 0; alpha < 4; ++alpha) {
            for (int mu = 0; mu < 4; ++mu) {
                for (int nu = 0; nu < 4; ++nu) {
                    Gamma[alpha][mu][nu] = 0.0;
                }
            }
        }

        // coordinate order: (t, r, phi, z)
        Gamma[1][2][2] = -r;       // -r
        Gamma[2][1][2] = 1.0 / r;  // 1/r
        Gamma[2][2][1] = 1.0 / r;  // 1/r

        return Gamma;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min,
        amrex::Real x3_max) const override {
        const amrex::Real v = (x1_max * x1_max - x1_min * x1_min) *
                              (x2_max - x2_min) * (x3_max - x3_min) / 2.0;

        return v;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real min_length(
        const amrex::GpuArray<amrex::Real, 3>& dx,
        const amrex::GpuArray<amrex::Real, 3>& p_lo,
        const amrex::GpuArray<amrex::Real, 3>& p_hi,
        const amrex::GpuArray<int, 3>& ncell) const override {
        amrex::ignore_unused(p_hi, ncell);
        //Cylindrical: (dx1,dx2,dx3) = (dr, r*dphi, dz)
        // r_min = lowest_r + r_width/2 (ad hoc). To safe guard against lowest_r = 0
        const amrex::Real r_min = p_lo[0] + dx[0] / 2;
        return std::min({dx[0], r_min * dx[1], dx[2]});
    }
};

// child class- SphericalMetric

class SphericalMetric : public Metric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv(
        EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        //position coord conversion
        const amrex::Real r =
            std::sqrt(x1 * x1 + x2 * x2 + x3 * x3);  // r= sqrt(x^2 + y^2 + z^2)
        const amrex::Real theta = std::acos(x3 / r);  //theta= arccos(z/r)
        const amrex::Real phi = std::atan2(x2, x1);   // phi= arctan(y/x)

        p.rdata(PIdx::x) = r;
        p.rdata(PIdx::y) = theta;
        p.rdata(PIdx::z) = phi;

        //momentum coord conversersion
        const Mat4 J = jacobian(p);

        FourVec p_old = {
            p.rdata(PIdx::pupt), p.rdata(PIdx::pupx), p.rdata(PIdx::pupy),
            p.rdata(PIdx::pupz)};  // original 4-momentum in cartesian

        FourVec p_new{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                p_new[mu] += J[mu][nu] * p_old[nu];
            }
        }
        p.rdata(PIdx::pupt) = p_new[0];
        p.rdata(PIdx::pupx) = p_new[1];
        p.rdata(PIdx::pupy) = p_new[2];
        p.rdata(PIdx::pupz) = p_new[3];
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv(EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        const amrex::Real r =
            std::sqrt(x1 * x1 + x2 * x2 + x3 * x3);  // r= sqrt(x^2 + y^2 + z^2)
        const amrex::Real theta = std::acos(x3 / r);  //theta= arccos(z/r)
        const amrex::Real phi = std::atan2(x2, x1);   // phi= arctan(y/x)

        FourVec pos_new = {p.rdata(PIdx::time), r, theta, phi};

        return pos_new;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST void coord_conv_inv(
        EParticle& p) const override {
        //momentum coord inverse conversersion
        const Mat4 J = jacobian_inv(p);

        FourVec p_old = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                         p.rdata(PIdx::pupy),
                         p.rdata(PIdx::pupz)};  // 4-momentum in spherical

        FourVec p_new{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                p_new[mu] += J[mu][nu] * p_old[nu];
            }
        }
        p.rdata(PIdx::pupt) = p_new[0];
        p.rdata(PIdx::pupx) = p_new[1];
        p.rdata(PIdx::pupy) = p_new[2];
        p.rdata(PIdx::pupz) = p_new[3];

        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        //position coord inverse conversion
        const amrex::Real x =
            x1 * std::sin(x2) * std::cos(x3);  //x=r*sin(theta)*cos(phi)
        const amrex::Real y =
            x1 * std::sin(x2) * std::sin(x3);     //y=r*sin(theta)*sin(phi)
        const amrex::Real z = x1 * std::cos(x2);  //z=r*cos(theta)

        p.rdata(PIdx::x) = x;
        p.rdata(PIdx::y) = y;
        p.rdata(PIdx::z) = z;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    pos_conv_inv(EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        //position coord inverse conversion
        const amrex::Real x =
            x1 * std::sin(x2) * std::cos(x3);  //x=r*sin(theta)*cos(phi)
        const amrex::Real y =
            x1 * std::sin(x2) * std::sin(x3);     //y=r*sin(theta)*sin(phi)
        const amrex::Real z = x1 * std::cos(x2);  //z=r*cos(theta)

        FourVec pos_old = {p.rdata(PIdx::time), x, y, z};

        return pos_old;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian(const EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = std::sin(x2) * std::cos(x3);       //sin(theta)cos(phi)
        J[1][2] = std::sin(x2) * std::sin(x3);       //sin(theta)sin(phi)
        J[1][3] = std::cos(x2);                      //cos(theta)
        J[2][1] = std::cos(x2) * std::cos(x3) / x1;  //cos(theta)cos(phi)/r
        J[2][2] = std::cos(x2) * std::sin(x3) / x1;  //cos(theta)sin(phi)/r
        J[2][3] = -std::sin(x2) / x1;                //-sin(theta)/r
        J[3][1] =
            -std::sin(x3) / (x1 * std::sin(x2));  //-sin(phi)/(r sin(theta))
        J[3][2] =
            std::cos(x3) / (x1 * std::sin(x2));  //cos(phi)/( r sin(theta))

        return J;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    jacobian_inv(const EParticle& p) const override {
        const amrex::Real x1 = p.rdata(PIdx::x);
        const amrex::Real x2 = p.rdata(PIdx::y);
        const amrex::Real x3 = p.rdata(PIdx::z);

        Mat4 J{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                J[mu][nu] = 0.0;
            }
        }

        J[0][0] = 1.0;
        J[1][1] = std::sin(x2) * std::cos(x3);        //sin(theta)cos(phi)
        J[1][2] = x1 * std::cos(x2) * std::cos(x3);   //r*cos(theta)*cos(phi)
        J[1][3] = -x1 * std::sin(x2) * std::sin(x3);  //r*cos(theta)*cos(phi)
        J[2][1] = std::sin(x2) * std::sin(x3);        //siin(theta)sin(phi)
        J[2][2] = x1 * std::cos(x2) * std::sin(x3);   //r*cos(theta)*sin(phi)
        J[2][3] = x1 * std::sin(x2) * std::cos(x3);   //r*sin(theta)cos(phi)
        J[3][1] = std::cos(x2);                       //cos(ttheta)
        J[3][2] = -x1 * std::sin(x2);                 //-r*sin(theta)

        return J;
    }

    // Rows are the mesh unit vectors (r_hat, theta_hat, phi_hat) in Cartesian
    // components at mesh coordinates (x1,x2,x3) = (r, theta, phi).
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4 tetrad_rotation(
        amrex::Real x1, amrex::Real x2, amrex::Real x3) const override {
        amrex::ignore_unused(x1);  // depends on theta, phi only
        Mat4 R{};

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                R[mu][nu] = 0.0;
            }
        }

        R[0][0] = 1.0;
        R[1][1] = std::sin(x2) * std::cos(x3);  //sin(theta)cos(phi)  -> r_hat
        R[1][2] = std::sin(x2) * std::sin(x3);  //sin(theta)sin(phi)
        R[1][3] = std::cos(x2);                 //cos(theta)
        R[2][1] =
            std::cos(x2) * std::cos(x3);  //cos(theta)cos(phi)  -> theta_hat
        R[2][2] = std::cos(x2) * std::sin(x3);  //cos(theta)sin(phi)
        R[2][3] = -std::sin(x2);                //-sin(theta)
        R[3][1] = -std::sin(x3);                //-sin(phi)           -> phi_hat
        R[3][2] = std::cos(x3);                 //cos(phi)
        R[3][3] = 0.0;                          //

        return R;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        const amrex::Real x = p.rdata(PIdx::x);
        const amrex::Real y = p.rdata(PIdx::y);
        const amrex::Real z = p.rdata(PIdx::z);
        const amrex::Real r = std::sqrt(x * x + y * y + z * z);
        const amrex::Real theta = std::acos(z / r);

        Mat4 g{};
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) g[mu][nu] = 0.0;
        }
        g[0][0] = -1.0;
        g[1][1] = 1.0;
        g[2][2] = r * r;
        g[3][3] = r * r * std::sin(theta) * std::sin(theta);
        return g;
    }
    // sqrt(-g) = r^2 sin(theta)
    // NOTE: flat classes read pos_mesh as Cartesian (x,y,z); Schw* classes as mesh coords;
    // may want to modify for consistency but leaving as is for now
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const override {
        const amrex::Real x = pos_mesh[0];
        const amrex::Real y = pos_mesh[1];
        const amrex::Real z = pos_mesh[2];
        const amrex::Real r = std::sqrt(x * x + y * y + z * z);
        const amrex::Real theta = std::acos(z / r);
        const amrex::Real sintheta = std::sin(theta);

        return r * r * sintheta;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        const amrex::Real r = p.rdata(PIdx::x);
        const amrex::Real theta = p.rdata(PIdx::y);

        Christoffel Gamma{};

        for (int alpha = 0; alpha < 4; ++alpha) {
            for (int mu = 0; mu < 4; ++mu) {
                for (int nu = 0; nu < 4; ++nu) {
                    Gamma[alpha][mu][nu] = 0.0;
                }
            }
        }

        // coordinate order: (t, r, theta, phi)
        Gamma[1][2][2] = -r;
        Gamma[1][3][3] = -r * std::sin(theta) * std::sin(theta);
        Gamma[2][1][2] = 1.0 / r;
        Gamma[2][2][1] = 1.0 / r;
        Gamma[2][3][3] = -std::sin(theta) * std::cos(theta);
        Gamma[3][1][3] = 1.0 / r;
        Gamma[3][3][1] = 1.0 / r;
        Gamma[3][2][3] = 1.0 / std::tan(theta);
        Gamma[3][3][2] = 1.0 / std::tan(theta);

        return Gamma;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min,
        amrex::Real x3_max) const override {
        const amrex::Real v = (std::pow(x1_max, 3.0) - std::pow(x1_min, 3.0)) *
                              (std::cos(x2_min) - std::cos(x2_max)) *
                              (x3_max - x3_min) / 3.0;

        return v;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real min_length(
        const amrex::GpuArray<amrex::Real, 3>& dx,
        const amrex::GpuArray<amrex::Real, 3>& p_lo,
        const amrex::GpuArray<amrex::Real, 3>& p_hi,
        const amrex::GpuArray<int, 3>& ncell) const override {
        //Spherical: (dx1,dx2,dx3) = (dr, r*dtheta, r*sin(theta)*dphi )
        const amrex::Real theta_center = (p_lo[1] + p_hi[1]) / 2.0;
        const amrex::Real sin_theta_center = std::sin(theta_center);
        const amrex::Real r_min = p_lo[0] + dx[0] / 2;

        //We start with the radial component
        amrex::Real length = dx[0];

        //If the theta and phi dimensions are more than 1 cell thick, then we use the following.
        //This part requires further thought.
        if (ncell[1] > 1) length = std::min(length, r_min * dx[1]);
        if (ncell[2] > 1)
            length = std::min(length, r_min * sin_theta_center * dx[2]);

        return length;
    }
};

// Selecting the Metric's subclass at compile time.
// COORD_SYS initialized in makefile.
#if COORD_SYS == 0
using ActiveMetric = CartesianMetric;
#elif COORD_SYS == 1
using ActiveMetric = CylindricalMetric;
#elif COORD_SYS == 2
using ActiveMetric = SphericalMetric;
#else
#error "COORD_SYS must be 0 (Cartesian), 1 (Cylindrical), or 2 (Spherical)"
#endif

#endif
