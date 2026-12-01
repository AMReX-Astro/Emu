#include "Fill_quantities_from_tables.H"

#include "Constants.H"

using namespace amrex;

AMREX_GPU_HOST_DEVICE
void fill_chemical_potentials(const TestParams* parms, amrex::Real rho_pp,
                              amrex::Real T_pp, amrex::Real Ye_pp,
                              const EOS_tabulated& EOS_tabulated_obj,
                              amrex::Real munu[2][NUM_FLAVORS]) {
    for (int a = 0; a < NUM_FLAVORS; ++a) {
        munu[0][a] = 0.0;
        munu[1][a] = 0.0;
    }

    // If opacity_method is 1, the code will use the chemical potentials in the input parameters to compute the collision term.
    if (parms->IMFP_method == 0) {
        // do nothing
    } else if (parms->IMFP_method == 1) {
        for (int a = 0; a < NUM_FLAVORS; ++a) {
            // Read neutrino and antineutrino chemical potential [ergs] from input parameters file.
            munu[0][a] = parms->munu[0][a];
            munu[1][a] = parms->munu[1][a];
        }
    }
    // If opacity_method is 2, the code interpolates the electron neutrino chemical potential from the EoS table to compute the collision term.
    else if (parms->IMFP_method == 2) {
        // Density of background matter at this particle's position g/cm^3
        Real rho = rho_pp;
        // Temperature of background matter at this particle's position [MeV]
        Real temperature = T_pp / (1e6 * CGSUnitsConst::eV);
        // Electron fraction of background matter at this particle's position
        Real Ye = Ye_pp;

        int keyerr, anyerr;

        // mue_out : Electron chemical potential [ergs]
        // muhat_out : Neutron minus proton chemical potential [ergs]
        double mue_out, muhat_out;
        EOS_tabulated_obj.get_mue_muhat(rho, temperature, Ye, mue_out,
                                        muhat_out, keyerr, anyerr);
        // If there is an error in interpolation call, stop execution.
        if (anyerr) AMREX_ASSERT(0);

//#define DEBUG_INTERPOLATION_TABLES
#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print()
            << "(Fill_quantities_from_tables.cpp) mu_e interpolated = "
            << mue_out << std::endl;
        amrex::Print()
            << "(Fill_quantities_from_tables.cpp) muhat interpolated = "
            << muhat_out << std::endl;
#endif
        // munu_val : electron neutrino chemical potential [ergs]
        // munu -> "mu_e" - "muhat" [ergs]
        const double munu_val = (mue_out - muhat_out) * 1e6 * CGSUnitsConst::eV;

        // Flavor 0 is the electron species. Heavier flavors stay zero.
        munu[0][0] = munu_val;
        munu[1][0] = -1.0 * munu_val;
    } else
        AMREX_ASSERT_WITH_MESSAGE(false,
                                  "only available opacity_method is 0, 1 or 2");
}

AMREX_GPU_HOST_DEVICE
void fill_absorption_opacity(
    const TestParams* parms, amrex::Real rho_pp, amrex::Real T_pp,
    amrex::Real Ye_pp, const NuLib_tabulated& NuLib_tabulated_obj,
    int energy_bin, amrex::Real absorption_opacity_invcm[2][NUM_FLAVORS]) {
    const Real attenuation = parms->attenuation_absorption_opacity;

    for (int a = 0; a < NUM_FLAVORS; ++a) {
        absorption_opacity_invcm[0][a] = 0.0;
        absorption_opacity_invcm[1][a] = 0.0;
    }
    if (attenuation <= 0.0) {
        // Zeros already stored. Skip constant inputs and NuLib.
        return;
    }

    // If opacity_method is 1, the code will use the inverse mean free paths in the input parameters to compute the collision term.
    if (parms->IMFP_method == 0) {
        // do nothing
    } else if (parms->IMFP_method == 1) {
        for (int a = 0; a < NUM_FLAVORS; ++a) {
            // Read absorption inverse mean free path [1/cm] from input parameters file.
            absorption_opacity_invcm[0][a] =
                parms->IMFP_abs[0][a] * attenuation;
            absorption_opacity_invcm[1][a] =
                parms->IMFP_abs[1][a] * attenuation;
        }
    }
    // If opacity_method is 2, the code interpolates absorption inverse mean free paths from the NuLib table.
    else if (parms->IMFP_method == 2) {
        // Density of background matter at this particle's position g/cm^3
        Real rho = rho_pp;
        // Temperature of background matter at this particle's position [MeV]
        Real temperature = T_pp / (1e6 * CGSUnitsConst::eV);
        // Electron fraction of background matter at this particle's position
        Real Ye = Ye_pp;

        int keyerr, anyerr;
        const int idx_group = energy_bin;

        //idx_species = {0 for electron neutrino, 1 for electron antineutrino and 2 for all other heavier ones}
        //electron neutrino: [0, 0]
        int idx_species = 0;
        double absorption_opacity;
        NuLib_tabulated_obj.get_absorption_opacity(
            rho, temperature, Ye, absorption_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "absorption_opacity[e] interpolated = "
                       << absorption_opacity << std::endl;
#endif

        absorption_opacity_invcm[0][0] = absorption_opacity * attenuation;

        //electron antineutrino: [1, 0]
        idx_species = 1;
        NuLib_tabulated_obj.get_absorption_opacity(
            rho, temperature, Ye, absorption_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "absorption_opacity[a] interpolated = "
                       << absorption_opacity << std::endl;
#endif

        absorption_opacity_invcm[1][0] = absorption_opacity * attenuation;

        //heavier ones: muon and tau neutrinos and antineutrinos, flavors a >= 1
        idx_species = 2;
        NuLib_tabulated_obj.get_absorption_opacity(
            rho, temperature, Ye, absorption_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "absorption_opacity[x] interpolated = "
                       << absorption_opacity << std::endl;
#endif

        const Real heavy_opacity = absorption_opacity * attenuation;
        for (int a = 1; a < NUM_FLAVORS; ++a) {
            absorption_opacity_invcm[0][a] = heavy_opacity;
            absorption_opacity_invcm[1][a] = heavy_opacity;
        }
    } else
        AMREX_ASSERT_WITH_MESSAGE(false,
                                  "only available opacity_method is 0, 1 or 2");
}

AMREX_GPU_HOST_DEVICE
void fill_scattering_opacity(
    const TestParams* parms, amrex::Real rho_pp, amrex::Real T_pp,
    amrex::Real Ye_pp, const NuLib_tabulated& NuLib_tabulated_obj,
    int energy_bin, amrex::Real scattering_opacity_invcm[2][NUM_FLAVORS]) {
    const Real attenuation = parms->attenuation_scattering_opacity;

    for (int a = 0; a < NUM_FLAVORS; ++a) {
        scattering_opacity_invcm[0][a] = 0.0;
        scattering_opacity_invcm[1][a] = 0.0;
    }
    if (attenuation <= 0.0) {
        // Zeros already stored. Skip constant inputs and NuLib.
        return;
    }

    // If opacity_method is 1, the code will use the inverse mean free paths in the input parameters to compute the collision term.
    if (parms->IMFP_method == 0) {
        // zeros already stored; energy_bin is unused
    } else if (parms->IMFP_method == 1) {
        for (int a = 0; a < NUM_FLAVORS; ++a) {
            // Read scattering inverse mean free path [1/cm] from input parameters file.
            scattering_opacity_invcm[0][a] =
                parms->IMFP_scat[0][a] * attenuation;
            scattering_opacity_invcm[1][a] =
                parms->IMFP_scat[1][a] * attenuation;
        }
    }
    // If opacity_method is 2, the code interpolates scattering inverse mean free paths from the NuLib table.
    else if (parms->IMFP_method == 2) {
        // Density of background matter at this particle's position g/cm^3
        Real rho = rho_pp;
        // Temperature of background matter at this particle's position [MeV]
        Real temperature = T_pp / (1e6 * CGSUnitsConst::eV);
        // Electron fraction of background matter at this particle's position
        Real Ye = Ye_pp;

        int keyerr, anyerr;
        const int idx_group = energy_bin;

        //idx_species = {0 for electron neutrino, 1 for electron antineutrino and 2 for all other heavier ones}
        //electron neutrino -> scattering_opacity_invcm[0][0]
        int idx_species = 0;
        double scattering_opacity;
        NuLib_tabulated_obj.get_scattering_opacity(
            rho, temperature, Ye, scattering_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "scattering_opacity[e] interpolated = "
                       << scattering_opacity << std::endl;
#endif

        scattering_opacity_invcm[0][0] = scattering_opacity * attenuation;

        //electron antineutrino -> scattering_opacity_invcm[1][0]
        idx_species = 1;
        NuLib_tabulated_obj.get_scattering_opacity(
            rho, temperature, Ye, scattering_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "scattering_opacity[a] interpolated = "
                       << scattering_opacity << std::endl;
#endif

        scattering_opacity_invcm[1][0] = scattering_opacity * attenuation;

        //heavier ones: muon and tau neutrinos and antineutrinos, flavors a >= 1
        idx_species = 2;
        NuLib_tabulated_obj.get_scattering_opacity(
            rho, temperature, Ye, scattering_opacity, keyerr, anyerr,
            idx_species, idx_group);
        if (anyerr) AMREX_ASSERT(0);

#ifdef DEBUG_INTERPOLATION_TABLES
        amrex::Print() << "(Fill_quantities_from_tables.cpp) "
                          "scattering_opacity[x] interpolated = "
                       << scattering_opacity << std::endl;
#endif

        const Real heavy_opacity = scattering_opacity * attenuation;
        for (int a = 1; a < NUM_FLAVORS; ++a) {
            scattering_opacity_invcm[0][a] = heavy_opacity;
            scattering_opacity_invcm[1][a] = heavy_opacity;
        }
    } else
        AMREX_ASSERT_WITH_MESSAGE(false,
                                  "only available opacity_method is 0, 1 or 2");
}

AMREX_GPU_HOST_DEVICE
void fill_scattering_brackets_opacity(
    const amrex::Real scattering_opacity_invcm[2][NUM_FLAVORS],
    amrex::Real (*scattering_opacity_brackets_invcm)[NUM_FLAVORS],
    amrex::Real (*scattering_opacity_bar_brackets_invcm)[NUM_FLAVORS]) {
    for (int i = 0; i < NUM_FLAVORS; ++i) {
        for (int j = 0; j < NUM_FLAVORS; ++j) {
            scattering_opacity_brackets_invcm[i][j] =
                0.5 * (scattering_opacity_invcm[0][i] +
                       scattering_opacity_invcm[0][j]);
            scattering_opacity_bar_brackets_invcm[i][j] =
                0.5 * (scattering_opacity_invcm[1][i] +
                       scattering_opacity_invcm[1][j]);
        }
    }
}
