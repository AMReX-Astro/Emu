pipeline {
    triggers { pollSCM('') }  // Run tests whenever a new commit is detected.
    agent { dockerfile {args '--gpus all -v /mnt/scratch/EOS:/EOS:ro -v /mnt/scratch/NuLib:/NuLib:ro'}} // Use the Dockerfile defined in the root Flash-X directory
    environment {
		// Get rid of Read -1, expected <someNumber>, errno =1 error
    	// See https://github.com/open-mpi/ompi/issues/4948
        OMPI_MCA_btl_vader_single_copy_mechanism = 'none'
    }
    stages {

        //=============================//
    	// Set up submodules and amrex //
        //=============================//
    	stage('Prerequisites'){ steps{
				sh 'mpicc -v'
				sh 'nvidia-smi'
				sh 'nvcc -V'
				sh 'git submodule update --init'
				sh 'cp makefiles/GNUmakefile_jenkins_HDF5_CUDA Exec/GNUmakefile'
				dir('Exec'){
					sh 'make generate; make -j'
				}	
			}
		}

		stage('MSW'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st0_msw_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_msw_test'
					sh 'python ../Scripts/tests/msw_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('MSW Reflecting'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st0_msw_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_msw_test_reflecting'
					sh 'python ../Scripts/tests/msw_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('MSW Relativistic'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st0_msw_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_relativistic_msw_test'
					sh 'python ../Scripts/tests/relativistic_msw_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Bipolar'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st1_bipolar_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_bipolar_test'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Fast Flavor'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st2_2beam_fast_flavor.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_fast_flavor'
					sh 'python ../Scripts/tests/fast_flavor_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Fast Flavor k'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st3_2beam_fast_flavor_nonzerok.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_fast_flavor_nonzerok'
					sh 'python ../Scripts/tests/fast_flavor_k_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Fiducial 2F GPU Binary'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st4_linear_moment_ffi.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_1d_fiducial'
					sh 'python ../Scripts/data_reduction/reduce_data_fft.py'
					sh 'python ../Scripts/data_reduction/reduce_data.py'
					sh 'python ../Scripts/data_reduction/combine_files.py plt _reduced_data.h5'
					sh 'python ../Scripts/data_reduction/combine_files.py plt _reduced_data_fft_power.h5'
					sh 'python ../Scripts/babysitting/avgfee.py'
					sh 'python ../Scripts/babysitting/power_spectrum.py'
					sh 'python ../Scripts/data_reduction/convertToHDF5.py'
					sh 'gnuplot ../Scripts/babysitting/avgfee_gnuplot.plt'
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Collisional flavor instability'){ steps{
				dir('Exec'){
					sh 'make realclean; make generate NUM_FLAVORS=2 SET_EQUILIBRIUM=1; make -j NUM_FLAVORS=2 SET_EQUILIBRIUM=1'
					sh 'python ../Scripts/initial_conditions/st8_coll_inst_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_collisional_instability_test'
					sh 'python ../Scripts/data_reduction/reduce_data.py'
					sh 'python ../Scripts/tests/coll_inst_test.py'
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt* *pdf'
				}
			}
		}
		stage('Outflow Vphase Conservation'){ steps{
				dir('Exec'){
					sh 'make realclean; make generate NUM_FLAVORS=2; make -j NUM_FLAVORS=2'
					sh 'python ../Scripts/initial_conditions/st11_periodic_empty_bc.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_outflow_bh_test'
					sh 'python ../Scripts/data_reduction/write_particles_all_domain.py'
					sh 'python ../Scripts/tests/bc_empty_init_test.py'
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt* *pdf'
				}
			}
		}
		stage('Periodic Empty BC'){ steps{
				dir('Exec'){
					sh 'cp ../sample_inputs/particle_input_periodic_empty_bc.dat particle_input.dat'
					sh 'mpirun -np 2 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_periodic_empty_bc_test'
					sh 'python ../Scripts/tests/periodic_empty_bc_test.py --case mixed'
					sh 'rm -rf plt* reduced0D.dat'
					sh 'cp ../sample_inputs/particle_input_periodic_empty_corner.dat particle_input.dat'
					sh 'mpirun -np 2 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_periodic_empty_corner_test'
					sh 'python ../Scripts/tests/periodic_empty_bc_test.py --case corner'
					sh 'rm -rf plt* reduced0D.dat'
				}
			}
		}
		stage('Schwarzschild Light Ring'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st14_schwarzschild_light_ring.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_schwarzschild_light_ring'
					sh 'python ../Scripts/data_reduction/write_particles_all_domain.py'
					sh 'python ../Scripts/tests/schwarzschild_light_ring_test.py'
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt* *pdf'
				}
			}
		}
		stage('Fiducial 3F CPU HDF5'){ steps{
				dir('Exec'){
					sh 'cp ../makefiles/GNUmakefile_jenkins_HDF5 GNUmakefile'
					sh 'make realclean; make generate; make -j'
					sh 'python ../Scripts/initial_conditions/st4_linear_moment_ffi_3F.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.ex ../sample_inputs/inputs_1d_fiducial'
					/*sh 'python3 ../Scripts/babysitting/avgfee_HDF5.py'*/
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Collisions to equilibrium'){ steps{
				dir('Exec'){
					sh 'cp ../makefiles/GNUmakefile_jenkins_HDF5_CUDA GNUmakefile'
					sh 'make realclean; make generate NUM_FLAVORS=3; make -j NUM_FLAVORS=3'
					sh 'python ../Scripts/initial_conditions/st7_empty_particles.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_coll_equi_test'
					sh 'python ../Scripts/tests/coll_equi_test.py'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Fermi-Dirac test'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st9_empty_particles_multi_energy.py'
					sh 'python ../Scripts/initial_conditions/nsm_constant_background_rho_Ye_T_writer.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_fermi_dirac_test'
					sh 'python ../Scripts/data_reduction/write_particles_all_domain.py'
					sh 'python ../Scripts/tests/fermi_dirac_test.py'
					sh 'rm -rf plt* *pdf rho_Ye_T.hdf5'
				}
			}
		}

		stage('Fermi-Dirac Reflecting'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st9_empty_particles_multi_energy.py'
					sh 'python ../Scripts/initial_conditions/nsm_constant_background_rho_Ye_T_writer.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_fermi_dirac_test_reflecting'
					sh 'python ../Scripts/data_reduction/write_particles_all_domain.py'
					sh 'python ../Scripts/tests/fermi_dirac_test.py'
					sh 'rm -rf plt* *pdf rho_Ye_T.hdf5'
				}
			}
		}

		stage('Monochromatic Isotropic-Kernel Scattering'){ steps{

				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st12_monocromatic_isotropic_scattering_test.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_monocromatic_isotropic_scattering_test'
					sh ' python ../Scripts/tests/coll_mono_isot_scat_test.py '
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt*'
				}
			}
		}

		stage('Multi-Energy Isotropic-Kernel Scattering'){ steps{

				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st13_multi_energy_isotropic_scattering_test.py'
					sh 'python ../Scripts/initial_conditions/nsm_constant_background_rho_Ye_T_writer.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_multi_energy_isotropic_scattering_test'
					sh 'python ../Scripts/tests/coll_multienergy_isot_scat_test.py'
					archiveArtifacts artifacts: '*.pdf'
					sh 'rm -rf plt* *pdf rho_Ye_T.hdf5'
				}
			}
		}

		stage('Fermi-Dirac Reflecting 1D Spherical'){ steps{
				dir('Exec'){
					sh 'make realclean; make generate NUM_FLAVORS=3 COORD_SYS=2; make -j NUM_FLAVORS=3 COORD_SYS=2'
					sh 'python ../Scripts/initial_conditions/st9_empty_particles_multi_energy.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_fermi_dirac_test_reflecting_spherical'
					sh 'python ../Scripts/data_reduction/write_particles_all_domain.py'
					sh 'python ../Scripts/tests/fermi_dirac_test.py'
					sh 'rm -rf plt* *pdf'
				}
			}
		}

		stage('Radiating sphere'){ steps{
				dir('Exec'){
					sh 'python ../Scripts/initial_conditions/st_radiating_sphere.py'
					sh 'python ../Scripts/initial_conditions/radiating_sphere_background_writer.py'
					sh 'mpirun -np 4 ./main3d.gnu.TPROF.MPI.CUDA.ex ../sample_inputs/inputs_radiating_sphere_test'
					sh 'python ../Scripts/data_reduction/convertToHDF5_split.py'
					sh 'python ../Scripts/tests/radiating_sphere_test.py'
					sh 'rm -rf plt* mesh_plt*.h5 rho_Ye_T.hdf5 reduced0D.dat'
				}
			}
		}
		
		stage('Metric test'){ steps{
				dir('unit_test'){
					sh 'make'
					sh './main3d.gnu.DEBUG.MPI.ex'

				}
			}
		}

    } // stages{

    post {
        always {
			cleanWs(
				cleanWhenNotBuilt: true,
				deleteDirs: true,
				disableDeferredWipeout: false,
				notFailBuild: true,
				patterns: [[pattern: 'submodules', type: 'EXCLUDE']] 
			) // allow submodules to be cached
		} 	
    }

} // pipeline{
