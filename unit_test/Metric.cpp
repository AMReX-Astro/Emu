//Forward Euler Geodesic equations solver test

#include "../Source/Metric.H"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include "../Source/Schwarzschild.H"

void Euler(EParticle& p, Metric& metric, double dt, int steps) {
    // This function time integrates the geodesic equations using forward Euler method.
    //EParticle is passed to this function in cartesian and leaves this function in cartesian.

    for (int i = 0; i < steps; i++) {
        GeodesicArray dydt = metric.geodesic_rhs(p);
        metric.coord_conv(p);

        GeodesicArray Y = {p.rdata(PIdx::time), p.rdata(PIdx::x),
                           p.rdata(PIdx::y),    p.rdata(PIdx::z),
                           p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                           p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)};

        for (int j = 0; j < 8; j++) {
            Y[j] += dt * dydt[j];  // Y_(n+1)= Y_n + dt_n*dY/dt_n
        }
        p.rdata(PIdx::time) = Y[0];
        p.rdata(PIdx::x) = Y[1];
        p.rdata(PIdx::y) = Y[2];
        p.rdata(PIdx::z) = Y[3];
        p.rdata(PIdx::pupt) = Y[4];
        p.rdata(PIdx::pupx) = Y[5];
        p.rdata(PIdx::pupy) = Y[6];
        p.rdata(PIdx::pupz) = Y[7];

        metric.coord_conv_inv(p);
    }
}

void copy_particle(EParticle& dst, const EParticle& src) {
    for (int c = 0; c < PIdx::nattribs; ++c) {
        dst.rdata(c) = src.rdata(c);
    }
}

int main() {
    //declaring and initializing the particle

    //creating a particle structure of arrays with nattribs attributes and 2 particles
    amrex::ParticleReal soa[PIdx::nattribs][2] = {};

    //ptd points to which place in memory holds the particular attribute for each particle
    FlavoredNeutrinoContainer::PTDType ptd{};

    for (int c = 0; c < PIdx::nattribs; ++c) {
        ptd.m_rdata[c] = &soa[c][0];
    }

    EParticle p{ptd, 0};

    p.rdata(PIdx::time) = 0.0;
    p.rdata(PIdx::x) = 1.0;
    p.rdata(PIdx::y) = 1.0;
    p.rdata(PIdx::z) = 1.0;

    // the folloing is chosen to replicate null particle (p.p=0)
    p.rdata(PIdx::pupt) = 3.0;
    p.rdata(PIdx::pupx) = 2.0;
    p.rdata(PIdx::pupy) = 1.0;
    p.rdata(PIdx::pupz) = 2.0;

    //duplicate initial particle
    EParticle p1{ptd, 1};

    copy_particle(p1, p);

    //time step setup
    double t = 5;
    int steps = 10000;
    double dt = t / steps;
    double v;

    //Cartesian test
    //****************

    CartesianMetric metric1;

    Euler(p, metric1, dt, steps);  //Euler does the time integration

    // calculating volume. Syntax: vol(xmin,xmax,ymin,ymax,zmin,zmax).
    v = metric1.vol(2, 4, -1, 3, 1, 5);

    double tol = 1e-12;  //setting tolerance for assert

    //asserting the correct final result
    assert(std::abs(p.rdata(PIdx::time) - 5.0) < tol);
    assert(std::abs(p.rdata(PIdx::x) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::y) - 8.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::z) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupt) - 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupx) - 2.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupy) - 1.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupz) - 2.0) < tol);
    assert(std::abs(v - 32.0) < 1e-3);

    //tetrad components at the final position (cartesian: must be unchanged)
    const FourVec X1 = metric1.pos_conv(p);
    const FourVec V1 = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                        p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)};
    const FourVec Vt1 = metric1.tetrad_conv(
        V1, X1[1], X1[2], X1[3],
        amrex::RealVect(p.rdata(PIdx::x), p.rdata(PIdx::y), p.rdata(PIdx::z)));

    assert(std::abs(Vt1[0] - 3.0) < tol);
    assert(std::abs(Vt1[1] - 2.0) < tol);
    assert(std::abs(Vt1[2] - 1.0) < tol);
    assert(std::abs(Vt1[3] - 2.0) < tol);

    // Printing out final state values and volume
    std::cout << "final values in cartesian coordinates\n";
    std::cout << "time = " << p.rdata(PIdx::time) << "\n";
    std::cout << "x    = " << p.rdata(PIdx::x) << "\n";
    std::cout << "y    = " << p.rdata(PIdx::y) << "\n";
    std::cout << "z    = " << p.rdata(PIdx::z) << "\n";
    std::cout << "pt   = " << p.rdata(PIdx::pupt) << "\n";
    std::cout << "px   = " << p.rdata(PIdx::pupx) << "\n";
    std::cout << "py   = " << p.rdata(PIdx::pupy) << "\n";
    std::cout << "pz   = " << p.rdata(PIdx::pupz) << "\n";
    std::cout << "v   = " << v << "\n";
    std::cout << "pt_tetrad = " << Vt1[0] << "\n";
    std::cout << "px_tetrad = " << Vt1[1] << "\n";
    std::cout << "py_tetrad = " << Vt1[2] << "\n";
    std::cout << "pz_tetrad = " << Vt1[3] << "\n";

    //Cylindrical test
    //******************

    CylindricalMetric metric2;

    copy_particle(p, p1);

    Euler(p, metric2, dt, steps);  //Euler does the time integration

    // calculating volume. Syntax: vol(xmin,xmax,ymin,ymax,zmin,zmax).
    v = metric2.vol(2, 4, -1, 3, 1, 5);

    tol = 1e-2;  //setting tolerance for assert

    //asserting the correct final result
    assert(std::abs(p.rdata(PIdx::time) - 5.0) < tol);
    assert(std::abs(p.rdata(PIdx::x) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::y) - 8.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::z) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupt) - 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupx) - 2.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupy) - 1.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupz) - 2.0) < tol);
    assert(std::abs(v - 96.0) < 1e-3);

    //tetrad components at the final position, native (s,phi,z)
    const FourVec X2 = metric2.pos_conv(p);
    const FourVec V2 = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                        p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)};
    const FourVec Vt2 = metric2.tetrad_conv(
        V2, X2[1], X2[2], X2[3],
        amrex::RealVect(p.rdata(PIdx::x), p.rdata(PIdx::y), p.rdata(PIdx::z)));

    assert(std::abs(Vt2[0] - 3.0) < tol);        //time untouched
    assert(std::abs(Vt2[1] - 2.2274141) < tol);  //p_s
    assert(std::abs(Vt2[2] + 0.1965365) < tol);  //p_phi
    assert(std::abs(Vt2[3] - 2.0) < tol);        //p_z

    metric2.coord_conv(
        p);  //converting the 4-position and 4-momentum into cylindrical coordinates

    // Printing out final state values and volume
    std::cout << "final values in cylindrical coordinates\n";
    std::cout << "time = " << p.rdata(PIdx::time) << "\n";
    std::cout << "x    = " << p.rdata(PIdx::x) << "\n";
    std::cout << "y    = " << p.rdata(PIdx::y) << "\n";
    std::cout << "z    = " << p.rdata(PIdx::z) << "\n";
    std::cout << "pt   = " << p.rdata(PIdx::pupt) << "\n";
    std::cout << "px   = " << p.rdata(PIdx::pupx) << "\n";
    std::cout << "py   = " << p.rdata(PIdx::pupy) << "\n";
    std::cout << "pz   = " << p.rdata(PIdx::pupz) << "\n";
    std::cout << "v   = " << v << "\n";
    std::cout << "pt_tetrad   = " << Vt2[0] << "\n";
    std::cout << "ps_tetrad   = " << Vt2[1] << "\n";
    std::cout << "pphi_tetrad = " << Vt2[2] << "\n";
    std::cout << "pz_tetrad   = " << Vt2[3] << "\n";

    metric2.coord_conv_inv(p);

    //Spherical test
    //******************

    SphericalMetric metric3;

    copy_particle(p, p1);

    Euler(p, metric3, dt, steps);  //Euler does the time integration

    // calculating volume. Syntax: vol(xmin,xmax,ymin,ymax,zmin,zmax).
    v = metric3.vol(2, 4, -1, 3, 1, 5);

    //asserting the correct final result
    assert(std::abs(p.rdata(PIdx::time) - 5.0) < tol);
    assert(std::abs(p.rdata(PIdx::x) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::y) - 8.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::z) - 13.0 / 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupt) - 3.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupx) - 2.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupy) - 1.0) < tol);
    assert(std::abs(p.rdata(PIdx::pupz) - 2.0) < tol);
    assert(std::abs(v - 114.2616) < 1e-3);

    //tetrad components at the final position, native (r,theta,phi)
    const FourVec X3 = metric3.pos_conv(p);
    const FourVec V3 = {p.rdata(PIdx::pupt), p.rdata(PIdx::pupx),
                        p.rdata(PIdx::pupy), p.rdata(PIdx::pupz)};
    const FourVec Vt3 = metric3.tetrad_conv(
        V3, X3[1], X3[2], X3[3],
        amrex::RealVect(p.rdata(PIdx::x), p.rdata(PIdx::y), p.rdata(PIdx::z)));

    assert(std::abs(Vt3[0] - 3.0) < tol);        //time untouched
    assert(std::abs(Vt3[1] - 2.9925280) < tol);  //p_r
    assert(std::abs(Vt3[2] + 0.0784188) < tol);  //p_theta
    assert(std::abs(Vt3[3] + 0.1965365) < tol);  //p_phi

    metric3.coord_conv(
        p);  //converting the 4-position and 4-momentum into spherical coordinates

    // Printing out final state values and volume
    std::cout << "final values in spherical coordinates\n";
    std::cout << "time = " << p.rdata(PIdx::time) << "\n";
    std::cout << "x    = " << p.rdata(PIdx::x) << "\n";
    std::cout << "y    = " << p.rdata(PIdx::y) << "\n";
    std::cout << "z    = " << p.rdata(PIdx::z) << "\n";
    std::cout << "pt   = " << p.rdata(PIdx::pupt) << "\n";
    std::cout << "px   = " << p.rdata(PIdx::pupx) << "\n";
    std::cout << "py   = " << p.rdata(PIdx::pupy) << "\n";
    std::cout << "pz   = " << p.rdata(PIdx::pupz) << "\n";
    std::cout << "v   = " << v << "\n";
    std::cout << "pt_tetrad     = " << Vt3[0] << "\n";
    std::cout << "pr_tetrad     = " << Vt3[1] << "\n";
    std::cout << "ptheta_tetrad = " << Vt3[2] << "\n";
    std::cout << "pphi_tetrad   = " << Vt3[3] << "\n";

    metric3.coord_conv_inv(p);

    // Diagonal of the Minkowski metric, for checking <e_a, e_b> = eta_ab
    const double eta_ab[4] = {-1.0, 1.0, 1.0, 1.0};
    // Roundoff-level tolerance: tetrad entries are O(1)
    const double tol_tet = 1e-13;

    // Checks the properties that must hold for any fluid velocity |v| < 1,
    // and returns the tetrad for further checks:
    //  - the legs are orthonormal: eta_dot(E[a], E[b]) = eta_ab
    //  - the fluid is at rest in its own frame: to_comoving(E, u) = (1, 0, 0, 0)
    //  - from_frame undoes to_frame
    auto check_tetrad = [&](const amrex::Real vel[3]) {
        const FourVec u = four_velocity(vel);
        const Mat4 E = comoving_tetrad(u);

        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                const double expected = (a == b) ? eta_ab[a] : 0.0;
                assert(std::abs(eta_dot(E[a], E[b]) - expected) < tol_tet);
            }
        }

        const FourVec u_co = to_comoving(E, u);
        assert(std::abs(u_co[0] - 1.0) < tol_tet);
        for (int i = 1; i < 4; ++i) assert(std::abs(u_co[i]) < tol_tet);

        // the null momentum used above, as an arbitrary test vector
        const FourVec V = {3.0, 2.0, 1.0, 2.0};
        const FourVec V_back = from_frame(E, to_comoving(E, V));
        for (int mu = 0; mu < 4; ++mu)
            assert(std::abs(V_back[mu] - V[mu]) < tol_tet);

        return E;
    };

    // Fluid at rest: the comoving tetrad is the identity
    const amrex::Real v_rest[3] = {0.0, 0.0, 0.0};
    const Mat4 E_rest = check_tetrad(v_rest);
    for (int a = 0; a < 4; ++a) {
        for (int mu = 0; mu < 4; ++mu) {
            assert(std::abs(E_rest[a][mu] - (a == mu ? 1.0 : 0.0)) < tol_tet);
        }
    }

    // Fluid moving along x, v = 0.6 (gamma = 1.25): the tetrad is the pure
    // boost, known exactly
    const amrex::Real v_x[3] = {0.6, 0.0, 0.0};
    const Mat4 E_x = check_tetrad(v_x);
    const FourVec E_x_expected[4] = {{1.25, 0.75, 0.0, 0.0},
                                     {0.75, 1.25, 0.0, 0.0},
                                     {0.0, 0.0, 1.0, 0.0},
                                     {0.0, 0.0, 0.0, 1.0}};
    for (int a = 0; a < 4; ++a) {
        for (int mu = 0; mu < 4; ++mu) {
            assert(std::abs(E_x[a][mu] - E_x_expected[a][mu]) < tol_tet);
        }
    }

    // Diagonal velocity (|v| = 0.6, gamma = 1.25). Gram-Schmidt's spatial legs
    // differ from a pure boost's by a rotation here, so only check the general
    // properties and the time leg, which must be u = gamma (1, v)
    const amrex::Real v_diag[3] = {0.4, 0.4, 0.2};
    const Mat4 E_diag = check_tetrad(v_diag);
    assert(std::abs(E_diag[0][0] - 1.25) < tol_tet);
    assert(std::abs(E_diag[0][1] - 0.50) < tol_tet);
    assert(std::abs(E_diag[0][2] - 0.50) < tol_tet);
    assert(std::abs(E_diag[0][3] - 0.25) < tol_tet);

    std::cout << "comoving tetrad tests passed\n";

    // Eulerian tetrad test of Gram-Schmidt with respect to the metric ----
    // Orthonormal (G(e_a, e_b) = eta_ab), n future-pointing, spatial legs in
    // the t = const slice (zero t-component)
    auto check_eulerian = [&](const Mat4& g, const Mat4& E) {
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                const double expected = (a == b) ? eta_ab[a] : 0.0;
                assert(std::abs(g_dot(g, E[a], E[b]) - expected) < tol_tet);
            }
        }
        assert(E[0][0] > 0.0);
        for (int a = 1; a < 4; ++a) assert(E[a][0] == 0.0);
    };

    // Component-wise |A - B| < tol_tet
    auto assert_close = [&](const FourVec& A, const FourVec& B) {
        for (int mu = 0; mu < 4; ++mu)
            assert(std::abs(A[mu] - B[mu]) < tol_tet);
    };

    // Schwarzschild, BH off the origin. The point sits 1 unit from the BH
    // along +x (theta = pi/2, phi = 0), and M = 0.18 gives f = 0.64,
    // sqrt(f) = 0.8. There the spherical mesh axes are r = x, theta = -z,
    // phi = y, so the static frame components of V are known by hand:
    //     (sqrt(f) V^t, V^x / sqrt(f), -V^z, V^y)
    const double M_bh = 0.18;
    const amrex::RealVect center(0.3, -0.2, 0.1);
    const amrex::RealVect x_rel(1.0, 0.0, 0.0);
    const amrex::RealVect x_abs = center + x_rel;
    const double th = 0.5 * M_PI, ph = 0.0;  // mesh coords (r = 1)
    const SchwSphericalMetric schw_sph(M_bh, center);

    const FourVec V_test = {3.0, 2.0, -1.0, 0.5};
    const FourVec V_stat = schw_sph.tetrad_conv(V_test, 1.0, th, ph, x_abs);
    assert_close(V_stat, {0.8 * 3.0, 2.0 / 0.8, -0.5, -1.0});
    assert_close(schw_sph.tetrad_conv_inv(V_stat, 1.0, th, ph, x_abs), V_test);
    Mat4 eta{};
    eta[0][0] = -1.0;
    eta[1][1] = eta[2][2] = eta[3][3] = 1.0;
    Mat4 R_id{};
    for (int a = 0; a < 4; ++a) R_id[a][a] = 1.0;

    // Flat, Cartesian mesh: the identity, bit for bit
    const Mat4 E_flat = eulerian_tetrad(eta, R_id);
    for (int a = 0; a < 4; ++a)
        for (int mu = 0; mu < 4; ++mu)
            assert(E_flat[a][mu] == (a == mu ? 1.0 : 0.0));

    // The frame itself, built from g alone, has the Eulerian properties
    const Mat4 g_schw = schw_gmunu_cart(x_rel, M_bh);
    check_eulerian(
        g_schw, eulerian_tetrad(g_schw, schw_sph.tetrad_rotation(1.0, th, ph)));
    check_eulerian(g_schw, eulerian_tetrad(g_schw, R_id));  // Cartesian mesh
}
