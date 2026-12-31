// Schwarzschild Metric Implementation - Cartesian, Cylindrical, and Spherical coordinates
// Schwawrzschild class helps each of the Metric-derived classes implement the geodesic equation in spherical polar coordinates,
// while still allowing the caller to use their native coordinate system (Cartesian, Cylindrical, or Spherical).
// Assumes black hole mass M, and uses geometric units (G=c=1)
// Emu works in CGS units !!! NEED TO CONVERT TO CGS UNITS (here or in Emu?)

#ifndef SCHWARZSCHILD_H
#define SCHWARZSCHILD_H
#include <AMReX.H>
#include <AMReX_REAL.H>
#include <AMReX_RealVect.H>
#include <AMReX_SPACE.H>
#include <cmath>
#include <iostream>
#include <string>
#include "FlavoredNeutrinoContainer.H"
#include "Metric.H"

using FourVec = amrex::GpuArray<amrex::Real, 4>;
using Mat4 = amrex::GpuArray<amrex::GpuArray<amrex::Real, 4>, 4>;
using Christoffel =
    amrex::GpuArray<amrex::GpuArray<amrex::GpuArray<amrex::Real, 4>, 4>, 4>;
using GeodesicArray = amrex::GpuArray<amrex::Real, 8>;

// Schwarzschild spacetime in spherical-polar coordinates.
// all methods assume the input particle is already in spherical polar coordinates (r, theta, phi)
// and that the 4-momentum is also in spherical polar coordinates.
// Conversions to and from other frames live in the Schw*Metric classes below.
class Schwarzschild {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST Schwarzschild(amrex::Real M = 1.0)
        : M_(M) {}

    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4 gmunu(const EParticle& p) const {
        const amrex::Real r = p.rdata(PIdx::x);
        const amrex::Real theta = p.rdata(PIdx::y);
        const amrex::Real f = 1.0 - 2.0 * M_ / r;
        const amrex::Real sintheta = std::sin(theta);

        Mat4 g{};
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) g[mu][nu] = 0.0;
        }
        g[0][0] = -f;
        g[1][1] = 1.0 / f;
        g[2][2] = r * r;
        g[3][3] = r * r * sintheta * sintheta;
        return g;
    }

    // sqrt(-g) at spherical-polar (r, theta). Static (no M-dependence).
    // Each Schw*Metric converts its native mesh coordinates to (r, theta) before calling.
    // - , + , + , + signature, so sqrt(-g) = r^2 sin(theta)
    AMREX_GPU_DEVICE AMREX_GPU_HOST static amrex::Real sqrt_g(
        amrex::Real r, amrex::Real theta) {
        const amrex::Real sintheta = std::sin(theta);
        return r * r * sintheta;
    }

    // Christoffel connections for Schwarzschild spacetime, coordinate order: (t, r, theta, phi)
    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const {
        const amrex::Real r = p.rdata(PIdx::x);
        const amrex::Real theta = p.rdata(PIdx::y);
        const amrex::Real f = 1.0 - 2.0 * M_ / r;
        const amrex::Real invf = 1.0 / f;
        const amrex::Real invr2 = 1.0 / (r * r);
        const amrex::Real sintheta = std::sin(theta);
        const amrex::Real costheta = std::cos(theta);
        const amrex::Real tantheta = std::tan(theta);

        Christoffel Gamma{};
        for (int alpha = 0; alpha < 4; ++alpha) {
            for (int mu = 0; mu < 4; ++mu) {
                for (int nu = 0; nu < 4; ++nu) {
                    Gamma[alpha][mu][nu] = 0.0;
                }
            }
        }

        Gamma[1][0][0] = M_ * invr2 * f;
        Gamma[0][0][1] = M_ * invr2 * invf;
        Gamma[0][1][0] = M_ * invr2 * invf;
        Gamma[1][1][1] = -M_ * invr2 * invf;
        Gamma[1][2][2] = -r * f;
        Gamma[1][3][3] = -r * f * sintheta * sintheta;
        Gamma[2][1][2] = 1.0 / r;
        Gamma[2][2][1] = 1.0 / r;
        Gamma[2][3][3] = -sintheta * costheta;
        Gamma[3][1][3] = 1.0 / r;
        Gamma[3][3][1] = 1.0 / r;
        Gamma[3][2][3] = 1.0 / tantheta;
        Gamma[3][3][2] = 1.0 / tantheta;

        return Gamma;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real mass() const { return M_; }

   private:
    amrex::Real M_;
};

// Flat-space geometry of the spherical-polar -> Cartesian map, used by the
// kept out of Schwarzschild so that class only ever sees spherical-polar quantities.
// Schw*Metric classes to turn a spherical-polar geodesic rhs into Cartesian components.

struct SphericalToCartesian {
    // Converts a spherical-polar geodesic rhs (d/dlambda) of
    // (t, r, theta, phi, p^t, p^r, p^theta, p^phi)) into a Cartesian-frame.
    // d/dlambda needs an extra term, because
    //     p^i_cart(lambda) = jacobian_inv^i_mu(x_sph(lambda)) * p^mu_sph(lambda)
    // depends on lambda both through p^mu_sph and through jacobian_inv
    // itself:
    //     dp^i_cart/dlambda = jacobian_inv^i_mu * dp^mu_sph/dlambda
    //            + (d(jacobian_inv)/dr * dr/dlambda
    //            + d(jacobian_inv)/dtheta * dtheta/dlambda
    //            + d(jacobian_inv)/dphi * dphi/dlambda)^i_mu * p^mu_sph
    // p holds (r, theta, phi) and the spherical-polar 4-momentum;
    // Jinv is SphericalMetric::jacobian_inv(p).

    AMREX_GPU_DEVICE AMREX_GPU_HOST static GeodesicArray rhs_to_cartesian(
        const EParticle& p, const Mat4& Jinv, const GeodesicArray& rhs_sph) {
        const Mat4 dJinv_dr = jacobian_inv_dr(p);
        const Mat4 dJinv_dtheta = jacobian_inv_dtheta(p);
        const Mat4 dJinv_dphi = jacobian_inv_dphi(p);

        const FourVec p_sph = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                               p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)};

        const amrex::Real drdlambda = rhs_sph[1];
        const amrex::Real dthetadlambda = rhs_sph[2];
        const amrex::Real dphidlambda = rhs_sph[3];

        GeodesicArray rhs_cart{};

        for (int i = 0; i < 4; ++i) {
            rhs_cart[i] = 0.0;
            for (int mu = 0; mu < 4; ++mu) {
                rhs_cart[i] += Jinv[i][mu] * rhs_sph[mu];
            }
        }

        for (int i = 0; i < 4; ++i) {
            amrex::Real dp = 0.0;
            for (int mu = 0; mu < 4; ++mu) {
                dp += Jinv[i][mu] * rhs_sph[4 + mu];
                dp += (dJinv_dr[i][mu] * drdlambda +
                       dJinv_dtheta[i][mu] * dthetadlambda +
                       dJinv_dphi[i][mu] * dphidlambda) *
                      p_sph[mu];
            }
            rhs_cart[4 + i] = dp;
        }

        return rhs_cart;
    }

   private:
    // d(jacobian_inv)/dr, /dtheta, /dphi -- partial derivatives of
    // SphericalMetric::jacobian_inv (Spherical -> Cartesian) for the
    // d/dlambda conversion of the geodesic equation.

    AMREX_GPU_DEVICE AMREX_GPU_HOST static Mat4 jacobian_inv_dr(
        const EParticle& p) {
        const amrex::Real theta = p.rdata(PIdx::y);
        const amrex::Real phi = p.rdata(PIdx::z);
        const amrex::Real sintheta = std::sin(theta);
        const amrex::Real costheta = std::cos(theta);
        const amrex::Real sinphi = std::sin(phi);
        const amrex::Real cosphi = std::cos(phi);

        Mat4 J{};
        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) J[mu][nu] = 0.0;
        }

        J[1][2] = costheta * cosphi;
        J[1][3] = -sintheta * sinphi;
        J[2][2] = costheta * sinphi;
        J[2][3] = sintheta * cosphi;
        J[3][2] = -sintheta;

        return J;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST static Mat4 jacobian_inv_dtheta(
        const EParticle& p) {
        const amrex::Real r = p.rdata(PIdx::x);
        const amrex::Real theta = p.rdata(PIdx::y);
        const amrex::Real phi = p.rdata(PIdx::z);
        const amrex::Real sintheta = std::sin(theta);
        const amrex::Real costheta = std::cos(theta);
        const amrex::Real sinphi = std::sin(phi);
        const amrex::Real cosphi = std::cos(phi);

        Mat4 J{};
        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) J[mu][nu] = 0.0;
        }

        J[1][1] = costheta * cosphi;
        J[1][2] = -r * sintheta * cosphi;
        J[1][3] = -r * costheta * sinphi;
        J[2][1] = costheta * sinphi;
        J[2][2] = -r * sintheta * sinphi;
        J[2][3] = r * costheta * cosphi;
        J[3][1] = -sintheta;
        J[3][2] = -r * costheta;

        return J;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST static Mat4 jacobian_inv_dphi(
        const EParticle& p) {
        const amrex::Real r = p.rdata(PIdx::x);
        const amrex::Real theta = p.rdata(PIdx::y);
        const amrex::Real phi = p.rdata(PIdx::z);
        const amrex::Real sintheta = std::sin(theta);
        const amrex::Real sinphi = std::sin(phi);
        const amrex::Real cosphi = std::cos(phi);
        const amrex::Real costheta = std::cos(theta);

        Mat4 J{};
        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) J[mu][nu] = 0.0;
        }

        J[1][1] = -sintheta * sinphi;
        J[1][2] = -r * costheta * sinphi;
        J[1][3] = -r * sintheta * cosphi;
        J[2][1] = sintheta * cosphi;
        J[2][2] = r * costheta * cosphi;
        J[2][3] = -r * sintheta * sinphi;

        return J;
    }
};

// Translates a Cartesian particle position by shift (momentum untouched).
// Used by the Schw*Metric classes to move p into and out of the
// black-hole-centered frame around the spherical-polar conversion.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline void shift_cartesian_position(
    EParticle& p, const amrex::RealVect& shift) {
    p.rdata(PIdx::x) += shift[0];
    p.rdata(PIdx::y) += shift[1];
    p.rdata(PIdx::z) += shift[2];
}

// Schwarzschild metric in the Cartesian chart the particles use
// (x = r sin(theta) cos(phi), ...), x relative to the black hole center:
//     g_tt = -f,  g_ti = 0,  g_ij = delta_ij + 2M x_i x_j / (r^2 (r - 2M))
// This is J^T g_sph J for the flat spherical <-> Cartesian map, since
// dr = (x_i / r) dx^i; 1/f - 1 is written as 2M/(r - 2M) to avoid
// cancellation when M/r is small. Smooth on the polar axis.
// The only Schwarzschild-specific input to the tetrads: eulerian_tetrad
// (Metric.H) builds the frame from g alone.
AMREX_GPU_DEVICE AMREX_GPU_HOST inline Mat4 schw_gmunu_cart(
    const amrex::RealVect& x, amrex::Real M) {
    const amrex::Real r2 = x.radSquared();
    const amrex::Real r = std::sqrt(r2);
    const amrex::Real c = 2.0 * M / (r2 * (r - 2.0 * M));
    Mat4 g{};
    g[0][0] = -(1.0 - 2.0 * M / r);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            g[i + 1][j + 1] = (i == j ? 1.0 : 0.0) + c * x[i] * x[j];
    return g;
}

// The three Schw*Metric classes below differ only in their native mesh
// frame (the base class). coord_conv/coord_conv_inv/jacobian/jacobian_inv/
// pos_conv/pos_conv_inv/vol are inherited unchanged from that base, so any
// caller other than geodesic_rhs sees the base's native behavior.
// sqrt_g in each Schw*Metric class takes a point in the class's native mesh
// coordinates (e.g. a cell center) and returns sqrt(-g) in that chart.
// vol is inherited and is the flat-space cell volume. g_tt g_rr = -1 makes
// sqrt(-g) = alpha sqrt(gamma) equal its flat value, but the deposits need the
// spatial proper volume sqrt(gamma) V = V / alpha: use proper_vol for those
// geodesic_rhs always takes Cartesian p in absolute mesh coordinates: it
// shifts p by -center (black hole center, set in the constructor) so the
// black hole sits at the origin, converts p to spherical polar
// (SphericalMetric's conversion), evaluates Metric::geodesic_rhs_from with
// Schwarzschild::christoffel, converts the rhs to Cartesian components with
// SphericalToCartesian::rhs_to_cartesian (depends on lambda in two ways),
// then converts p back and undoes the shift so it is unchanged on return.
// The rhs is translation invariant, so it needs no shift.

// Schwarzschild spacetime metric in spherical-polar coordinates.
class SchwSphericalMetric : public SphericalMetric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST SchwSphericalMetric(
        amrex::Real M = 1.0,
        const amrex::RealVect& center = amrex::RealVect(0.0, 0.0, 0.0))
        : m_schw_(M), m_center_(center) {}

    // NOTE: gmunu assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        return m_schw_.gmunu(p);
    }

    // NOTE: christoffel assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        return m_schw_.christoffel(p);
    }

    // sqrt(-g) at a point in this class's mesh coordinates
    // (r, theta, phi), e.g. a grid cell center.
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const override {
        const amrex::Real r = pos_mesh[0];
        const amrex::Real theta = pos_mesh[1];
        return Schwarzschild::sqrt_g(r, theta);
    }

    // Corodinate conversion now split out of Metric.H's geodesic_rhs
    // p is Cartesian on entry and on return.
    // The conversions and jacobian_inv are inherited from SphericalMetric.
    AMREX_GPU_DEVICE AMREX_GPU_HOST GeodesicArray
    geodesic_rhs(EParticle& p) const {
        // no black hole: exactly the flat path (and no spherical
        // conversion, which is singular on the polar axis)
        if (m_schw_.mass() == 0.0) return SphericalMetric{}.geodesic_rhs(p);
        // black hole to origin
        shift_cartesian_position(p, -m_center_);
        coord_conv(p);
        // in spherical
        const GeodesicArray rhs_sph =
            geodesic_rhs_from(p, m_schw_.christoffel(p));
        // convert to Cartesian
        const GeodesicArray rhs =
            SphericalToCartesian::rhs_to_cartesian(p, jacobian_inv(p), rhs_sph);
        coord_conv_inv(p);
        shift_cartesian_position(p, m_center_);
        return rhs;
    }

    // Coordinate components -> Eulerian (static) frame on the mesh axes,
    // by Gram-Schmidt with respect to the metric (eulerian_tetrad, Metric.H).
    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    tetrad_conv(const FourVec& V, amrex::Real x1, amrex::Real x2,
                amrex::Real x3, const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return SphericalMetric::tetrad_conv(V, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return to_frame(g, eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)), V);
    }

    // Inverse: Vhat^(a) e_(a), same tetrad.
    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec tetrad_conv_inv(
        const FourVec& Vhat, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return SphericalMetric::tetrad_conv_inv(Vhat, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return from_frame(eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)),
                          Vhat);
    }

    // No black hole, or inside the horizon (absorbed particles; no static frame).
    AMREX_GPU_DEVICE AMREX_GPU_HOST bool flat_at(
        const amrex::RealVect& x_cart) const {
        return m_schw_.mass() == 0.0 ||
               (x_cart - m_center_).vectorLength() <= 2.0 * m_schw_.mass();
    }

    // Proper volume of a cell: flat vol() times sqrt(det gamma_ij) at the cell
    // center, from the Cartesian-chart metric (flat value 1). Exactly vol() where flat.
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real proper_vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min, amrex::Real x3_max) const {
        const amrex::Real v =
            vol(x1_min, x1_max, x2_min, x2_max, x3_min, x3_max);
        // cell center (r, theta, phi) -> Cartesian
        const amrex::Real r = 0.5 * (x1_min + x1_max);
        const amrex::Real th = 0.5 * (x2_min + x2_max);
        const amrex::Real ph = 0.5 * (x3_min + x3_max);
        const amrex::RealVect x_cart(r * std::sin(th) * std::cos(ph),
                                     r * std::sin(th) * std::sin(ph),
                                     r * std::cos(th));
        if (flat_at(x_cart)) return v;
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return v * std::sqrt(spatial_det(g));
    }

   private:
    Schwarzschild m_schw_;
    amrex::RealVect m_center_;  // black hole center, Cartesian (cm)
};

// Schwarzschild metric in Cartesian coordinates (AMReX's native mesh)
class SchwCartesianMetric : public CartesianMetric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST SchwCartesianMetric(
        amrex::Real M = 1.0,
        const amrex::RealVect& center = amrex::RealVect(0.0, 0.0, 0.0))
        : m_schw_(M), m_center_(center) {}

    // NOTE: gmunu assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        return m_schw_.gmunu(p);
    }

    // NOTE: christoffel assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        return m_schw_.christoffel(p);
    }

    // sqrt(-g) at a point in the mesh coordinates (x, y, z),
    // e.g. a grid cell center. In Schwarzschild coordinates g_tt g_rr = -1,
    // so sqrt(-g) in the Cartesian chart is the flat value, 1.
    // (Schwarzschild::sqrt_g gives the spherical-chart value, r^2 sin(theta),
    // which would double count the Jacobian against dx dy dz.)
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& /*pos_mesh*/) const override {
        return 1.0;
    }

    // Hides the base implementation; p is Cartesian on entry and on return.
    // Converts through spherical polar regardless of this class's native
    // frame, so the conversions come from SphericalMetric, not the base.
    AMREX_GPU_DEVICE AMREX_GPU_HOST GeodesicArray
    geodesic_rhs(EParticle& p) const {
        // no black hole: exactly the flat Cartesian path
        if (m_schw_.mass() == 0.0) return CartesianMetric{}.geodesic_rhs(p);
        const SphericalMetric sph;
        // black hole to origin
        shift_cartesian_position(p, -m_center_);
        sph.coord_conv(p);
        // in spherical
        const GeodesicArray rhs_sph =
            geodesic_rhs_from(p, m_schw_.christoffel(p));
        // convert to Cartesian
        const GeodesicArray rhs = SphericalToCartesian::rhs_to_cartesian(
            p, sph.jacobian_inv(p), rhs_sph);
        sph.coord_conv_inv(p);
        shift_cartesian_position(p, m_center_);
        return rhs;
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    tetrad_conv(const FourVec& V, amrex::Real x1, amrex::Real x2,
                amrex::Real x3, const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return CartesianMetric::tetrad_conv(V, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return to_frame(g, eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)), V);
    }

    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec tetrad_conv_inv(
        const FourVec& Vhat, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return CartesianMetric::tetrad_conv_inv(Vhat, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return from_frame(eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)),
                          Vhat);
    }

    // No black hole, or inside the horizon (absorbed particles; no static frame).
    AMREX_GPU_DEVICE AMREX_GPU_HOST bool flat_at(
        const amrex::RealVect& x_cart) const {
        return m_schw_.mass() == 0.0 ||
               (x_cart - m_center_).vectorLength() <= 2.0 * m_schw_.mass();
    }

    // Proper volume of a cell: flat vol() times sqrt(det gamma_ij) at the cell
    // center, from the Cartesian-chart metric (flat value 1). Exactly vol() where flat.
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real proper_vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min, amrex::Real x3_max) const {
        const amrex::Real v =
            vol(x1_min, x1_max, x2_min, x2_max, x3_min, x3_max);
        // cell center is already Cartesian
        const amrex::RealVect x_cart(0.5 * (x1_min + x1_max),
                                     0.5 * (x2_min + x2_max),
                                     0.5 * (x3_min + x3_max));
        if (flat_at(x_cart)) return v;
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return v * std::sqrt(spatial_det(g));
    }

   private:
    Schwarzschild m_schw_;
    amrex::RealVect m_center_;  // black hole center, Cartesian (cm)
};

// Schwarzschild metric in cylindrical coordinates. geodesic_rhs
// intentionally ignores CylindricalMetric's native (rho, phi, z) conversion:
// it reads p.rdata(x/y/z) as Cartesian, matching the contract Evolve.cpp uses
// when calling metric.geodesic_rhs(p).
class SchwCylindricalMetric : public CylindricalMetric {
   public:
    AMREX_GPU_DEVICE AMREX_GPU_HOST SchwCylindricalMetric(
        amrex::Real M = 1.0,
        const amrex::RealVect& center = amrex::RealVect(0.0, 0.0, 0.0))
        : m_schw_(M), m_center_(center) {}

    // NOTE: gmunu assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Mat4
    gmunu(const EParticle& p) const override {
        return m_schw_.gmunu(p);
    }

    // NOTE: christoffel assumes p is already in spherical polar.
    AMREX_GPU_DEVICE AMREX_GPU_HOST Christoffel
    christoffel(const EParticle& p) const override {
        return m_schw_.christoffel(p);
    }

    // sqrt(-g) at a point in this class's mesh coordinates
    // (rho, phi, z), e.g. a grid cell center. In Schwarzschild coordinates
    // g_tt g_rr = -1, so sqrt(-g) in the cylindrical chart is the flat value, rho.
    // (Schwarzschild::sqrt_g gives the spherical-chart value, r^2 sin(theta),
    // which would double count the Jacobian against drho dphi dz.)
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real sqrt_g(
        const amrex::RealVect& pos_mesh) const override {
        const amrex::Real rho = pos_mesh[0];
        return rho;
    }

    // Hides the base implementation; p is Cartesian on entry and on return.
    // Converts through spherical polar regardless of this class's native
    // frame, so the conversions come from SphericalMetric, not the base.
    AMREX_GPU_DEVICE AMREX_GPU_HOST GeodesicArray
    geodesic_rhs(EParticle& p) const {
        // no black hole: exactly the flat Cylindrical path
        if (m_schw_.mass() == 0.0) return CylindricalMetric{}.geodesic_rhs(p);
        const SphericalMetric sph;
        // black hole to origin
        shift_cartesian_position(p, -m_center_);
        sph.coord_conv(p);
        // in sperical
        const GeodesicArray rhs_sph =
            geodesic_rhs_from(p, m_schw_.christoffel(p));
        // convert to Cartesian
        const GeodesicArray rhs = SphericalToCartesian::rhs_to_cartesian(
            p, sph.jacobian_inv(p), rhs_sph);
        sph.coord_conv_inv(p);
        shift_cartesian_position(p, m_center_);
        return rhs;
    }

    // Stretch to the static frame (Cartesian axes), then rotate to the mesh axes.
    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec
    tetrad_conv(const FourVec& V, amrex::Real x1, amrex::Real x2,
                amrex::Real x3, const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return CylindricalMetric::tetrad_conv(V, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return to_frame(g, eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)), V);
    }

    // Inverse: rotate back to Cartesian axes, then undo the stretch.
    AMREX_GPU_DEVICE AMREX_GPU_HOST FourVec tetrad_conv_inv(
        const FourVec& Vhat, amrex::Real x1, amrex::Real x2, amrex::Real x3,
        const amrex::RealVect& x_cart) const override {
        if (flat_at(x_cart))
            return CylindricalMetric::tetrad_conv_inv(Vhat, x1, x2, x3, x_cart);
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return from_frame(eulerian_tetrad(g, tetrad_rotation(x1, x2, x3)),
                          Vhat);
    }

    // No black hole, or inside the horizon (absorbed particles; no static frame).
    AMREX_GPU_DEVICE AMREX_GPU_HOST bool flat_at(
        const amrex::RealVect& x_cart) const {
        return m_schw_.mass() == 0.0 ||
               (x_cart - m_center_).vectorLength() <= 2.0 * m_schw_.mass();
    }

    // Proper volume of a cell: flat vol() times sqrt(det gamma_ij) at the cell
    // center, from the Cartesian-chart metric (flat value 1). Exactly vol() where flat.
    AMREX_GPU_DEVICE AMREX_GPU_HOST amrex::Real proper_vol(
        amrex::Real x1_min, amrex::Real x1_max, amrex::Real x2_min,
        amrex::Real x2_max, amrex::Real x3_min, amrex::Real x3_max) const {
        const amrex::Real v =
            vol(x1_min, x1_max, x2_min, x2_max, x3_min, x3_max);
        // cell center (rho, phi, z) -> Cartesian
        const amrex::Real rho = 0.5 * (x1_min + x1_max);
        const amrex::Real ph = 0.5 * (x2_min + x2_max);
        const amrex::RealVect x_cart(rho * std::cos(ph), rho * std::sin(ph),
                                     0.5 * (x3_min + x3_max));
        if (flat_at(x_cart)) return v;
        const Mat4 g = schw_gmunu_cart(x_cart - m_center_, m_schw_.mass());
        return v * std::sqrt(spatial_det(g));
    }

   private:
    Schwarzschild m_schw_;
    amrex::RealVect m_center_;  // black hole center, Cartesian (cm)
};

// Schwarzschild counterpart of ActiveMetric (Metric.H), chosen by the same
// COORD_SYS. With bh_mass_cm = 0, flat_at() falls back to the flat base class.
#if COORD_SYS == 0
using ActiveSchwMetric = SchwCartesianMetric;
#elif COORD_SYS == 1
using ActiveSchwMetric = SchwCylindricalMetric;
#elif COORD_SYS == 2
using ActiveSchwMetric = SchwSphericalMetric;
#else
#error "COORD_SYS must be 0 (Cartesian), 1 (Cylindrical), or 2 (Spherical)"
#endif

#endif