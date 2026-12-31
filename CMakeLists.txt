# ##############################################################################
# CMAKE CONFIGURATION FILE FOR DENDRO DIRECTORY
#
# This file in particular contains all of the options that apply specificially
# to the Dendro directory as it is compiled. This includes the example solvers
# as well as the library itself.
#
# NOTE: there is a CMakeLists-NonLibraryDefs.txt file which contains more options.
# The options in there must be included in the root directory of your project
# that you are using this library with. This will configure everything for building,
# but the options must be propagated to your own solvers and projects.
#
# ##############################################################################

cmake_minimum_required(VERSION 3.18)
project(Dendro-5.0-Library C CXX Fortran)


# ==========================
# CPU ARCHITECTURE
# ==========================
# when built standalone, set a default arch target so the compiler can
# actually vectorize. when included as a subdirectory, the parent project
# is expected to set arch flags itself (e.g. via add_compile_options).
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(DENDRO_CPU_ARCH "native" CACHE STRING "Target CPU architecture (native, x86-64-v3, znver3, etc.)")
  set(DENDRO_CPU_ARCH_STRINGS
      "native"
      "nosimd"
      "znver1" "znver2" "znver3" "znver4"
      "haswell" "broadwell" "skylake-avx512" "cascadelake" "icelake-server"
      "generic_avx2" "x86-64-v3"
  )
  set_property(CACHE DENDRO_CPU_ARCH PROPERTY STRINGS ${DENDRO_CPU_ARCH_STRINGS})

  if(DENDRO_CPU_ARCH STREQUAL "nosimd")
    # Pure-scalar profiling baseline: x86-64 v1 (SSE2 is mandated by the ABI, but
    # disable AVX/AVX2/AVX-512 and auto-vectorization). This controls the COMPILED
    # production explicit derivative kernels. NOTE: the LIBXSMM matrix-form path JITs
    # at runtime from CPUID, not these flags — force it with LIBXSMM_TARGET=sse.
    add_compile_options(-march=x86-64 -mno-avx -mno-avx2 -mno-avx512f -fno-tree-vectorize)
  elseif(DENDRO_CPU_ARCH STREQUAL "generic_avx2")
    add_compile_options(-mavx2 -mfma)
  elseif(DENDRO_CPU_ARCH IN_LIST DENDRO_CPU_ARCH_STRINGS)
    add_compile_options(-march=${DENDRO_CPU_ARCH})
  else()
    message(FATAL_ERROR "Unknown DENDRO_CPU_ARCH: ${DENDRO_CPU_ARCH}")
  endif()

  message(STATUS "Dendro standalone build — target arch: ${DENDRO_CPU_ARCH}")
endif()


# ==========================
# DENDRO LIBRARY OPTIONS
# ==========================
option(USE_64BIT_INDICES "Use 64-Bit indices (Reverts to 32-bit if OFF)" ON)
option(HILBERT_ORDERING "Use Hilbert ordering instead of Morton" ON)
option(RUN_WEAK_SCALING "Run Entire Weak Scaling" ON)
option(ALLTOALLV_FIX "Use K-way all to all v" OFF)
option(SPLITTER_SELECTION_FIX "Turn on Splitter Selection fix" OFF)
option(DIM_2 "Use the two dimensional sorting" OFF)
option(PROFILE_TREE_SORT "Profile the tree sort code" OFF)
option(WITH_BLAS_LAPACK "Build using BLAS and LAPACK" ON)
option(DENDRO_VTK_BINARY "Write VTK/VTU files in binary mode" ON)
option(DENDRO_VTK_ZLIB_COMPRES "Compress VTK/VTU (requires Binary)" OFF)
option(DENDRO_ENABLE_HDF5 "Build the VTKHDF (parallel HDF5) output writer (default OFF = no HDF5 dependency)" OFF)
option(ALLTOALL_SPARSE "Use isend/irecv for ghost exchange" OFF)
option(ENABLE_DENDRO_PROFILE_COUNTERS "Enable dendro internal profile counters" OFF)
option(PROFILE_MESH "Report per-stage mesh construction timings (sort/balance/e2e/e2n/sm/blk)" OFF)
option(WITH_CUDA "Build dendro with CUDA" OFF)
option(BUILD_WITH_PETSC "Build dendro with PETSc" OFF)
option(USE_FD_INTERP_FOR_UNZIP "Use FD style interpolation for unzip" OFF)
option(MPIX_CUDA_AWARE_SUPPORT "Allow MPI to be aware of CUDA support" OFF)
# Default ON: matrix-form/compact derivs read the full block including the
# never-filled boundary-ghost padding, so un-zeroed alloc -> NaN. Hybrid-OMP
# zeros via first-touch; pure-MPI builds rely on this. Turn OFF only for perf A/B.
option(DVEC_ZERO_ALLOC "Initialize dvec memory to zero" ON)
# ---------------------------------------------------------------------------
# Unzip/zip speedup toggles
#
# DENDRO_UNZIP_SPEEDUP is the single master switch for the MPI-safe unzip/zip
# speedups: the integer-index same-level scatter fast path and the SIMD
# wavelet tensor kernels. Flip it to swap between the baseline and the
# optimized path in one place (e.g. -DDENDRO_UNZIP_SPEEDUP=ON for benchmark
# builds).
#
# The two sub-flags below stay individually overridable so each speedup can be
# exercised on its own during experiments (e.g. scatter fast path ON, SIMD
# OFF). DENDRO_UNZIP_OMP (the reserved OpenMP / hybrid hook) forces BOTH
# speedups on, since the hybrid block-parallel path relies on them to run fast.
# ---------------------------------------------------------------------------
option(DENDRO_UNZIP_SPEEDUP
       "Master toggle for the MPI-safe unzip/zip speedups (integer-index scatter fast path + SIMD wavelet tensor kernels)"
       OFF)
# Default ON: byte-identical output to the FP scatter, ~7% less wall time per step.
option(DENDRO_UNZIP_SCATTER_FAST
       "Use the integer-index same-level scatter fast path in Mesh::unzip_scatter (Phase 1 optimization). No effect when DENDRO_UNZIP_OMP is ON: that path always uses the integer kernels."
       ON)
option(DENDRO_ZIP_PLAN
       "Precompute zip()'s ownership filter into a flat index plan (~12 bytes per owned node)"
       ON)
option(DENDRO_UNZIP_PLAN
       "Replay unzip_scatter_batch through a per-element interpolation and per-cell copy plan"
       ON)
option(DENDRO_GHOST_PACK_FLAT
       "Thread ghost pack/unpack over (neighbour, variable) pairs instead of neighbours only"
       ON)
option(DENDRO_RK_FUSE
       "Build RK stage inputs and the final combine through the Ctx rk_stage_input/rk_combine hooks"
       ON)

option(DENDRO_UNZIP_OMP
       "Enable OpenMP block-parallel unzip path (reserved hook; implementation lives on a separate hybrid branch). Implies the unzip/zip speedups."
       OFF)
# Route Ctx::unzip through Mesh::unzip_scatter_batch instead of Mesh::unzip.
# Identical results; it only changes how the DG precompute scratch is sized.
# Mesh::unzip_scatter allocates all_dg as (numTotalElements * dof * nPe) doubles
# and std::vector value-initializes it -- a per-rank, DRAM-sized buffer that is
# zero-filled on EVERY call and that the serial path never allocates at all
# (it uses a dof*nPe element-local temporary). unzip_scatter_batch loops the
# variables inside one parallel region and reuses a dof=1-sized all_dg, so the
# scratch shrinks by dof x. Default OFF keeps the current path bit-for-bit.
option(DENDRO_UNZIP_BATCH
       "Use Mesh::unzip_scatter_batch in Ctx::unzip (dof x smaller DG scratch, one fork/join per batch; default OFF = unchanged)"
       OFF)
option(DENDRO_TENSOR_SIMD
       "Enable AVX2/AVX-512 SIMD specializations for the wavelet tensor kernels in FEM/src/tensor.cpp (M=5, 7, 9 for eO=4, 6, 8). Requires the compiler to target AVX2+FMA (e.g. -march=native)."
       OFF)
# Opt-in OpenMP threading INSIDE the Mesh constructor (src/mesh.cpp), which is
# otherwise serial-per-rank -- so under DENDRO_HYBRID_OMP with T threads, T-1 sit
# idle for the whole of createMesh/ReMesh (measured on production q12/16 nodes:
# init 91 s at T=1 -> 241 s at T=4; it scales AGAINST T). A separate opt-in flag
# rather than folding into DENDRO_HYBRID_OMP, mirroring DENDRO_UNZIP_BATCH: it
# keeps a clean A/B and keeps the default path bit-for-bit unchanged.
# Scope is deliberately narrow -- see the notes in src/mesh.cpp. buildE2EMap is a
# multi-round MPI pipeline with data-dependent scatters and is NOT a target.
option(DENDRO_MESH_OMP
       "Thread the per-block loops in the Mesh ctor (default OFF = unchanged, serial)"
       OFF)
# Opt-in MPI comm/compute overlap in the unzip: post the ghost exchange, unzip
# the interior (ghost-independent) blocks while messages are in flight, then
# wait and unzip the boundary blocks. Default OFF = unchanged behavior. Implies
# the OpenMP unzip path. Payoff is multi-node (intra-node MPI is shared-memory).
option(DENDRO_UNZIP_OVERLAP
       "Overlap ghost-exchange comm with interior-block unzip in Ctx::unzip (implies DENDRO_UNZIP_OMP; default OFF = unchanged)"
       OFF)
# Project-wide switch for the hybrid OpenMP/MPI path brought in from the
# derivatives workstream. Default OFF keeps the MPI-first behavior. When ON it
# enables the OpenMP threading the hybrid path relies on (e.g. TwoPunctures
# initial-data solve via TP_OMP_THREADS). Propagated through dendro_config so
# downstream solvers that compile the hybrid sources pick it up too.
option(DENDRO_HYBRID_OMP
       "Enable the hybrid OpenMP/MPI path (OpenMP threading on top of MPI; default OFF = MPI-first)"
       OFF)
# Centered 2:1 ghost fill in unzip (include/unzipCenteredFill.h). Owner: D. Van Komen;
# becomes default or is removed once BSSN/EM4 runs on it are in (DG unzip not covered).
# Applies to all three DENDRO_UNZIP_CENTERED_* options.
option(DENDRO_UNZIP_CENTERED_FILL
       "Centered stencils for off-lattice ghosts at 2:1 faces in unzip (default OFF = unchanged)"
       OFF)
set(DENDRO_UNZIP_CENTERED_DEGREE 8 CACHE STRING "Centered fill degree (even); same lifetime as DENDRO_UNZIP_CENTERED_FILL")
option(DENDRO_UNZIP_CENTERED_EDGES
       "Also center edge and corner padding (needs DENDRO_UNZIP_CENTERED_FILL; same lifetime; partly shifted windows, see the test)"
       OFF)
option(DENDRO_REPORT_BUILD_CONFIG
       "Emit #pragma message banners at compile time reporting which unzip/SIMD optimizations are active (diagnostic)"
       OFF)

# Configuration Variables
set(KWAY 128 CACHE STRING "K parameter for alltoallv_kway")
set(OCT2BLK_COARSEST_LEV 0 CACHE STRING "Coarsest Level")
set(OCT2BLK_MAX_SPAN 2 CACHE STRING "Max levels a merged block spans (2^s elements per side); 31 = no cap")
set(NUM_NPES_THRESHOLD 2 CACHE STRING "NPES Threshold")



# ==========================
# DEPENDENCIES
# ==========================
include(FetchContent)

# ctest registration (only populated when BUILD_DENDRO_EXAMPLES is on)
enable_testing()

# OpenMP
find_package(OpenMP REQUIRED)

# MPI
find_package(MPI REQUIRED)

# GSL
find_package(GSL REQUIRED)

# HDF5, parallel only: the VTKHDF writer does collective MPI-IO writes
if(DENDRO_ENABLE_HDF5)
  find_package(HDF5 REQUIRED COMPONENTS C)
  if(NOT HDF5_IS_PARALLEL)
    message(FATAL_ERROR "DENDRO_ENABLE_HDF5 needs a parallel (MPI) HDF5, found a serial ${HDF5_VERSION} "
                        "(HDF5_DIR=${HDF5_DIR}). Point HDF5_ROOT at a parallel one; a cached HDF5_DIR "
                        "takes precedence, so clear it with -UHDF5_DIR")
  endif()
endif()
# NOTE: HDF5 is intentionally NOT a dendro5 dependency. It was briefly added
# here (find_package + linked into dendro5) to support the CCE worldtube
# writer's cceH5Dat.cpp, but that caused every executable that links dendro5
# -- including ones with zero HDF5 usage, like tpid -- to dynamically load
# HDF5 at process startup. For a STATIC library (dendro5 has no SHARED
# keyword), CMake must put even PRIVATE link dependencies on the link line
# of any DIRECT consumer (so the archive's own object files can resolve
# their symbols if the linker pulls them in) -- PRIVATE only suppresses
# propagation to a SECOND hop, not the first, so marking it PRIVATE here did
# NOT stop tpid (a direct dendro5 consumer) from linking it. This caused a
# real SIGILL crash in tpid on BYU's Marylou cluster (HDF5's static
# initializers apparently ran CPU-incompatible code at load time on some
# nodes), even though tpid never calls a single HDF5 function.
#
# The actual fix: cceH5Dat.cpp is compiled directly into the ONE executable
# that uses it (BSSN_GR's bssnSolver target, see BSSN_GR/CMakeLists.txt)
# instead of into this shared library, so dendro5 -- and everything else
# that links it -- never needs HDF5 at all. See cceH5Dat.h's own doc
# comment and BSSN_GR/CMakeLists.txt for the HDF5 find_package/link/guard
# logic, now scoped entirely to that one target.

# spdlog allows for logging!
FetchContent_Declare(
    spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG        v1.14.1
)
FetchContent_MakeAvailable(spdlog)

# libxsmm for optimized small matrix multiplications
option(USE_LOCAL_XSMM "Use a local copy of libxsmm's source instead of fetching at build" OFF)

if (USE_LOCAL_XSMM)
  set(LOCAL_XSMM_PATH "" CACHE PATH "Path to local libxsmm repository")
  if(NOT EXISTS "${LOCAL_XSMM_PATH}/CMakeLists.txt")
    message(FATAL_ERROR "LOCAL_XSMM_PATH is either not set or is pointing to an invalid libxsmm source")
  endif()
endif()

if (USE_LOCAL_XSMM)
  FetchContent_Declare(
    xsmm
    SOURCE_DIR ${LOCAL_XSMM_PATH}
  )
else()
  FetchContent_Declare(
    xsmm
    GIT_REPOSITORY https://github.com/libxsmm/libxsmm.git
    GIT_TAG main
    GIT_SHALLOW TRUE
  )
endif()

FetchContent_GetProperties(xsmm)
if(NOT xsmm_POPULATED)
  FetchContent_Populate(xsmm)
endif()
set(LIBXSMMROOT ${xsmm_SOURCE_DIR})
file(GLOB _GLOB_XSMM_SRCS LIST_DIRECTORIES false CONFIGURE_DEPENDS ${LIBXSMMROOT}/src/*.c)
list(REMOVE_ITEM _GLOB_XSMM_SRCS ${LIBXSMMROOT}/src/libxsmm_generator_gemm_driver.c)
set(XSMM_INCLUDE_DIRS ${LIBXSMMROOT}/include)
add_library(xsmm STATIC ${_GLOB_XSMM_SRCS})
target_include_directories(xsmm PUBLIC ${XSMM_INCLUDE_DIRS})
target_compile_definitions(xsmm PUBLIC LIBXSMM_DEFAULT_CONFIG)
target_compile_definitions(xsmm PRIVATE __BLAS=0)
target_compile_definitions(xsmm PRIVATE _GNU_SOURCE)
target_compile_definitions(xsmm PRIVATE STATIC=0)
target_compile_options(xsmm PRIVATE "-fPIC")

# make sure we have BhaHAHA included
if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib/BHaHAHA")
  add_subdirectory(lib/BHaHAHA)
endif()


# GR utilities (BH struct, TwoPunctures, etc.)
if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/GR")
  add_subdirectory(GR)
endif()

# ==========================
# SOURCE FILES
# ==========================
message(STATUS "Configuring Dendro Library...")

set(DENDRO_SRC
    src/dendro.cpp src/point.cpp src/binUtils.cpp src/hcurvedata.cpp
    src/genPts_par.cpp src/TreeNode.cpp src/treenode2vtk.cpp src/parUtils.cpp
    src/mesh.cpp src/octUtils.cpp src/dendroIO.cpp src/block.cpp
    src/sc_flops.cpp src/profiler.cpp src/dendroProfileParams.cpp src/oda.cpp
    src/odaUtils.cpp src/sub_oda.cpp src/meshUtils.cpp src/waveletRefEl.cpp
    test/src/meshTestUtils.cpp src/aeh_bhahaha.cpp src/bh_history.cpp
    src/logger.cpp
    src/derivatives.cpp
    src/derivatives/derivs_explicit.cpp
    src/derivatives/adv_derivs_explicit.cpp
    src/derivatives/derivs_compact.cpp
    src/derivatives/derivs_matrixonly.cpp
    src/derivatives/derivs_banded.cpp
    src/derivatives/derivs_ccfd.cpp
    src/derivatives/derivs_utils.cpp
    src/derivatives/impl_explicitmatrix.cpp
    src/derivatives/impl_byuderivs.cpp
    src/derivatives/impl_ccfd.cpp
    src/derivatives/impl_kimderivs.cpp
    src/derivatives/impl_jonathantyler.cpp
    src/derivatives/impl_bradylivescu.cpp
    src/derivatives/impl_boris.cpp
    src/derivatives/impl_hybrid_approaches.cpp
    src/derivatives/filt_kodiss_explicit.cpp
    src/derivatives/nova_derivs.cpp
)

# NOTE: generated derivative scheme files (src/derivatives/generated/*.cpp) are
# NOT standalone compilation units -- they're #include'd into impl_*.cpp files.
# Do NOT glob them as source files.

set(FEM_SRC
    FEM/examples/src/laplace.cpp FEM/src/basis.cpp FEM/src/refel.cpp
    FEM/src/tensor.cpp FEM/src/workspace.cpp)

set(ODE_SRC
    ODE/src/rk.cpp ODE/src/subSM.cpp ODE/src/rkMaxwell.cpp
    ODE/src/rkTransport.cpp ODE/src/enutsOp.cpp)

set(IO_SRC IO/vtk/src/oct2vtk.cpp IO/vtk/src/checkPoint.cpp)
if(DENDRO_ENABLE_HDF5)
  list(APPEND IO_SRC IO/hdf5/src/oct2vtkhdf.cpp)
endif()
# IO/src/cceH5Dat.cpp is deliberately NOT built as part of dendro5 -- see the
# HDF5 note near the top of this file. It's compiled directly into
# BSSN_GR's bssnSolver target instead.

set(ZLIB_SRC
    IO/zlib/src/adler32.c IO/zlib/src/compress.c IO/zlib/src/crc32.c
    IO/zlib/src/deflate.c IO/zlib/src/gzclose.c IO/zlib/src/gzlib.c
    IO/zlib/src/gzread.c IO/zlib/src/gzwrite.c IO/zlib/src/infback.c
    IO/zlib/src/inffast.c IO/zlib/src/inflate.c IO/zlib/src/inftrees.c
    IO/zlib/src/trees.c IO/zlib/src/uncompr.c IO/zlib/src/zutil.c)

if(WITH_CUDA)
  list(APPEND DENDRO_SRC src/cudaUtils.cpp src/oda.cpp FEM/examples/src/heatMat.cpp)
endif()

# ==========================
# DENDRO LIBRARY DEFINITION
# ==========================
if(DENDRO_UNZIP_CENTERED_FILL)
  list(APPEND DENDRO_SRC src/unzipCenteredFill.cpp)
endif()
add_library(dendro5 ${DENDRO_SRC} ${FEM_SRC} ${ODE_SRC} ${IO_SRC} ${ZLIB_SRC})

# create an interface library for both dendro5 and dendro5_cuda
add_library(dendro_config INTERFACE)

# add definitions to COMPILE for dendro5
macro(dendro_add_def OPTION_NAME DEF_NAME)
  if(${OPTION_NAME})
    target_compile_definitions(dendro_config INTERFACE ${DEF_NAME})
  endif()
endmacro()

target_compile_features(dendro_config INTERFACE cxx_std_17)
target_compile_definitions(dendro_config INTERFACE -DMATVEC_PROFILE)
if(WITH_CUDA)
  set(DENDRO_OCT2BLK_COARSEST_LEV 31)
else()
  set(DENDRO_OCT2BLK_COARSEST_LEV ${OCT2BLK_COARSEST_LEV})
endif()
target_compile_definitions(dendro_config INTERFACE -DOCT2BLK_COARSEST_LEV=${DENDRO_OCT2BLK_COARSEST_LEV})
target_compile_definitions(dendro_config INTERFACE -DOCT2BLK_MAX_SPAN=${OCT2BLK_MAX_SPAN})

dendro_add_def(USE_64BIT_INDICES USE_64BIT_INDICES)
dendro_add_def(HILBERT_ORDERING HILBERT_ORDERING)
dendro_add_def(RUN_WEAK_SCALING RUN_WEAK_SCALING)
dendro_add_def(DIM_2 DIM_2)
dendro_add_def(PROFILE_TREE_SORT PROFILE_TREE_SORT)
dendro_add_def(ALLTOALL_SPARSE ALLTOALL_SPARSE)
dendro_add_def(USE_FD_INTERP_FOR_UNZIP USE_FD_INTERP_FOR_UNZIP)
dendro_add_def(DVEC_ZERO_ALLOC DVEC_ZERO_ALLOC)
dendro_add_def(DENDRO_UNZIP_SCATTER_FAST DENDRO_UNZIP_SCATTER_FAST)
dendro_add_def(DENDRO_UNZIP_OMP DENDRO_UNZIP_OMP)

dendro_add_def(DENDRO_TENSOR_SIMD DENDRO_TENSOR_SIMD)
if(DENDRO_UNZIP_CENTERED_EDGES AND NOT DENDRO_UNZIP_CENTERED_FILL)
  message(FATAL_ERROR "DENDRO_UNZIP_CENTERED_EDGES needs DENDRO_UNZIP_CENTERED_FILL")
endif()
if(DENDRO_UNZIP_CENTERED_FILL)
  if(NOT DENDRO_UNZIP_CENTERED_DEGREE MATCHES "^[0-9]+$")
    message(FATAL_ERROR "DENDRO_UNZIP_CENTERED_DEGREE must be an even integer >= 2")
  endif()
  math(EXPR _cf_odd "${DENDRO_UNZIP_CENTERED_DEGREE} % 2")
  if(_cf_odd OR DENDRO_UNZIP_CENTERED_DEGREE LESS 2)
    message(FATAL_ERROR "DENDRO_UNZIP_CENTERED_DEGREE must be an even integer >= 2")
  endif()
  target_compile_definitions(dendro_config INTERFACE DENDRO_UNZIP_CENTERED_FILL
                             DENDRO_UNZIP_CENTERED_DEGREE=${DENDRO_UNZIP_CENTERED_DEGREE})
  message(STATUS "Unzip centered fill: degree ${DENDRO_UNZIP_CENTERED_DEGREE}, edges ${DENDRO_UNZIP_CENTERED_EDGES}")
endif()
dendro_add_def(DENDRO_UNZIP_CENTERED_EDGES DENDRO_UNZIP_CENTERED_EDGES)
dendro_add_def(DENDRO_REPORT_BUILD_CONFIG DENDRO_REPORT_BUILD_CONFIG)
dendro_add_def(DENDRO_ENABLE_HDF5 DENDRO_ENABLE_HDF5)

# Resolve the effective unzip/zip + threading flags. DENDRO_HYBRID_OMP is the
# umbrella for all intra-rank OpenMP threading: it implies the block-parallel
# unzip path (DENDRO_UNZIP_OMP). The master switch and the (effective) unzip-OMP
# hook both force the scatter fast path + SIMD tensor kernels on; otherwise each
# sub-flag is honored as set.
set(DENDRO_UNZIP_SCATTER_FAST_EFFECTIVE ${DENDRO_UNZIP_SCATTER_FAST})
set(DENDRO_TENSOR_SIMD_EFFECTIVE ${DENDRO_TENSOR_SIMD})
set(DENDRO_UNZIP_SPEEDUP_EFFECTIVE ${DENDRO_UNZIP_SPEEDUP})
set(DENDRO_UNZIP_OMP_EFFECTIVE ${DENDRO_UNZIP_OMP})
if(DENDRO_HYBRID_OMP)
  set(DENDRO_UNZIP_OMP_EFFECTIVE ON)
endif()
# The comm/compute overlap needs the block-parallel (OMP) unzip path.
if(DENDRO_UNZIP_OVERLAP)
  set(DENDRO_UNZIP_OMP_EFFECTIVE ON)
endif()
# unzip_scatter_batch has no blk_filter parameter, so it cannot express the
# overlap path's interior/boundary block split. Combining them would silently
# unzip every block in the "interior" pass -- reading ghost data that has not
# arrived yet. Fail loudly instead.
if(DENDRO_UNZIP_BATCH AND DENDRO_UNZIP_OVERLAP)
  message(FATAL_ERROR
          "DENDRO_UNZIP_BATCH and DENDRO_UNZIP_OVERLAP are mutually exclusive: "
          "unzip_scatter_batch takes no blk_filter, so it cannot split interior "
          "from boundary blocks. Enable one or the other.")
endif()
if(DENDRO_UNZIP_SPEEDUP OR DENDRO_UNZIP_OMP_EFFECTIVE)
  set(DENDRO_UNZIP_SCATTER_FAST_EFFECTIVE ON)
  set(DENDRO_TENSOR_SIMD_EFFECTIVE ON)
  set(DENDRO_UNZIP_SPEEDUP_EFFECTIVE ON)
endif()

# a requested OFF that gets forced back ON is otherwise invisible
foreach(_flag DENDRO_UNZIP_SCATTER_FAST DENDRO_TENSOR_SIMD DENDRO_UNZIP_OMP)
  if(NOT ${_flag} AND ${_flag}_EFFECTIVE)
    message(STATUS "${_flag}=OFF overridden to ON by the unzip master/OMP switches")
  endif()
endforeach()

message(STATUS
        "Dendro unzip/zip speedups: master=${DENDRO_UNZIP_SPEEDUP_EFFECTIVE} "
        "scatter_fast=${DENDRO_UNZIP_SCATTER_FAST_EFFECTIVE} "
        "tensor_simd=${DENDRO_TENSOR_SIMD_EFFECTIVE} omp=${DENDRO_UNZIP_OMP_EFFECTIVE}")
message(STATUS "Dendro hybrid OpenMP/MPI path: ${DENDRO_HYBRID_OMP} (implies unzip OMP)")
message(STATUS "Dendro zip() plan: ${DENDRO_ZIP_PLAN}")
message(STATUS "Dendro unzip plan: ${DENDRO_UNZIP_PLAN}")
message(STATUS "Dendro ghost pack flat (proc,var) threading: ${DENDRO_GHOST_PACK_FLAT}")
message(STATUS "Dendro RK fusable ctx hooks: ${DENDRO_RK_FUSE}")

# DENDRO_UNZIP_SPEEDUP is also emitted as a single umbrella compile def so
# downstream code can `#ifdef DENDRO_UNZIP_SPEEDUP` instead of testing both
# sub-macros. It is defined whenever the bundled speedups are active (master
# switch on, or forced on by the OpenMP hooks).
dendro_add_def(DENDRO_UNZIP_SPEEDUP_EFFECTIVE DENDRO_UNZIP_SPEEDUP)
dendro_add_def(DENDRO_UNZIP_SCATTER_FAST_EFFECTIVE DENDRO_UNZIP_SCATTER_FAST)
dendro_add_def(DENDRO_UNZIP_OMP_EFFECTIVE DENDRO_UNZIP_OMP)
dendro_add_def(DENDRO_TENSOR_SIMD_EFFECTIVE DENDRO_TENSOR_SIMD)
dendro_add_def(DENDRO_HYBRID_OMP DENDRO_HYBRID_OMP)
dendro_add_def(DENDRO_ZIP_PLAN DENDRO_ZIP_PLAN)
dendro_add_def(DENDRO_UNZIP_PLAN DENDRO_UNZIP_PLAN)
dendro_add_def(DENDRO_GHOST_PACK_FLAT DENDRO_GHOST_PACK_FLAT)
dendro_add_def(DENDRO_RK_FUSE DENDRO_RK_FUSE)
dendro_add_def(DENDRO_UNZIP_OVERLAP DENDRO_UNZIP_OVERLAP)
dendro_add_def(DENDRO_UNZIP_BATCH DENDRO_UNZIP_BATCH)
dendro_add_def(DENDRO_MESH_OMP DENDRO_MESH_OMP)

if(ALLTOALLV_FIX)
  target_compile_definitions(dendro_config INTERFACE ALLTOALLV_FIX KWAY=${KWAY})
endif()

if(SPLITTER_SELECTION_FIX)
  target_compile_definitions(dendro_config INTERFACE SPLITTER_SELECTION_FIX NUM_NPES_THRESHOLD=${NUM_NPES_THRESHOLD})
endif()

if(ENABLE_DENDRO_PROFILE_COUNTERS)
  target_compile_definitions(dendro_config INTERFACE ENABLE_DENDRO_PROFILE_COUNTERS __PROFILE_CTX__ __PROFILE_ETS__)
endif()

# Separate from the counters above: this reports once per mesh build (init +
# every remesh), so it is too chatty to fold into the per-step counters.
if(PROFILE_MESH)
  target_compile_definitions(dendro_config INTERFACE __PROFILE_MESH__)
endif()

# VTK Logic
if(DENDRO_VTK_BINARY)
  target_compile_definitions(dendro_config INTERFACE DENDRO_VTU_BINARY)
  if(DENDRO_VTK_ZLIB_COMPRES)
    target_compile_definitions(dendro_config INTERFACE DENDRO_VTU_ZLIB)
  endif()
else()
  target_compile_definitions(dendro_config INTERFACE DENDRO_VTU_ASCII)
endif()

target_include_directories(dendro_config INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/test/include
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/include
    ${CMAKE_CURRENT_SOURCE_DIR}/FEM/include
    ${CMAKE_CURRENT_SOURCE_DIR}/FEM/examples/include
    ${CMAKE_CURRENT_SOURCE_DIR}/ODE/include
    ${CMAKE_CURRENT_SOURCE_DIR}/LinAlg/include
    ${CMAKE_CURRENT_SOURCE_DIR}/IO/include
    ${CMAKE_CURRENT_SOURCE_DIR}/IO/vtk/include
    ${CMAKE_CURRENT_SOURCE_DIR}/IO/zlib/inc
)
if(DENDRO_ENABLE_HDF5)
  target_include_directories(dendro_config INTERFACE
      ${CMAKE_CURRENT_SOURCE_DIR}/IO/hdf5/include
      ${HDF5_INCLUDE_DIRS}
  )
endif()
# NOTE: GR/include is deliberately NOT added here. Six of its headers share a
# name with a solver-local copy (adm2bssn.h, gwExtract.h, sph.h, swsh.h,
# TPUtilities.h, TwoPunctures.h) while the solvers migrate onto the shared
# module, so putting it on every dendro5 consumer would decide those by include
# order. Link the `dendro_gr` target instead -- it carries GR/include as a
# usage requirement, so reaching for GR headers is opt-in and explicit.

target_link_libraries(dendro5 PUBLIC dendro_config MPI::MPI_CXX OpenMP::OpenMP_CXX GSL::gsl spdlog::spdlog BHaHAHA xsmm m)
if(DENDRO_ENABLE_HDF5)
  target_link_libraries(dendro5 PUBLIC ${HDF5_LIBRARIES})
endif()
# No HDF5 here at all -- see the HDF5 note near the top of this file.
# cceH5Dat.h's own directory (IO/include) is already covered by
# dendro_config's generic INTERFACE include dirs above, so the header is
# still visible to consumers without dendro5 needing to know about HDF5.

if(WITH_BLAS_LAPACK)
  target_compile_definitions(dendro5 PUBLIC WITH_BLAS_LAPACK)
  find_package(BLAS REQUIRED)
  find_package(LAPACK REQUIRED)
  target_link_libraries(dendro5 PUBLIC BLAS::BLAS LAPACK::LAPACK)

  if(CMAKE_CXX_COMPILER_ID STREQUAL "Intel")
    target_compile_options(dendro5 PUBLIC "-mkl")
    target_link_options(dendro5 PUBLIC "-mkl")
  endif()
endif()

if(BUILD_WITH_PETSC)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake-modules")
  find_package(PETSc REQUIRED)
  target_compile_definitions(dendro5 PUBLIC BUILD_WITH_PETSC)
  target_include_directories(dendro5 PUBLIC ${PETSC_INCLUDES})
  target_link_libraries(dendro5 PUBLIC ${PETSC_LIBRARIES})
endif()

if(WITH_CUDA)
  enable_language(CUDA)

  # supress the declared but never referenced warnings on nvcc
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcudafe --diag_suppress=177")

  if(CMAKE_BUILD_TYPE MATCHES "Debug")
    # if we'r in full debug mode, then we want all debug symbols (includes lineinfo)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G")
  elseif(CMAKE_BUILD_TYPE MATCHES "RelWithDebInfo")
    # deb-info means we can keep line info for compute-sanatizer
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
  endif()

  # define the target GPU architectures (e.g., 70=Volta, 75=Turing, 80=Ampere, 89=Ada, 90=Hopper)
  # NOTE: no FORCE — let the consuming build / -DCMAKE_CUDA_ARCHITECTURES pick the
  # arch (A100=80, RTX3060=86). A forced multi-arch list also breaks the device
  # link of the refel_1d __constant__ across the dendro5 static-lib boundary.
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 CACHE STRING "CUDA Architectures")
  endif()

  # turn on relocatable device code!
  set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

  # cuda toolkit makes sure regular C++ files get access to GPU-based code
  find_package(CUDAToolkit REQUIRED)

  target_include_directories(dendro_config INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/GPU/include)
  target_compile_definitions(dendro_config INTERFACE WITH_CUDA)

  if(MPIX_CUDA_AWARE_SUPPORT)
    target_compile_definitions(dendro_config INTERFACE MPIX_CUDA_AWARE_SUPPORT)
  endif()

  target_sources(dendro5 PRIVATE
        GPU/include/derivs_cu.cuh
        GPU/src/mesh_gpu.cu
        GPU/src/refel_const.cu
        GPU/src/dvec_gpu.cu
  )

  set_target_properties(dendro5 PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  target_link_libraries(dendro5 PUBLIC CUDA::cudart)
endif()

# ==========================
# Examples and Tests!
# ==========================

option(BUILD_DENDRO_EXAMPLES "Build Dendro Examples" OFF)

if(BUILD_DENDRO_EXAMPLES)
  function(dendro_add_example TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    # NOTE: linking dendro5 includes **all** flags and includes!
    target_link_libraries(${TARGET_NAME} PRIVATE dendro5 MPI::MPI_CXX m)
  endfunction()

  dendro_add_example(genHtables Hilbert/src/genHTables.cpp include/radix.h)
  # Oracle: exit 0; optimized glibc builds abort via _FORTIFY_SOURCE on a sprintf
  # overflow (no bite at -O0 or an unset build type). Catches: buffers one byte short.
  if(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
    target_compile_options(genHtables PRIVATE -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)
  endif()
  add_test(NAME genHtables COMMAND genHtables)
  dendro_add_example(genSFCMatVecTables Hilbert/src/sfcMatvecTable.cpp)

  dendro_add_example(ptsSort examples/src/ptsSort.cpp)
  dendro_add_example(testOctUtils examples/src/testOCtUtils.cpp)
  dendro_add_example(tstTreeSearch examples/src/tstTreeSearch.cpp)
  dendro_add_example(octUtilBenchmark examples/src/octUtilsBenchmark.cpp)
  dendro_add_example(bucketBench examples/src/bucketBench.cpp)
  dendro_add_example(mfreeBench examples/src/mfreeTest.cpp)
  dendro_add_example(meshBench examples/src/meshBenchmark.cpp)
  dendro_add_example(meshE2NCheck examples/src/meshE2NCheck.cpp)
  dendro_add_example(run_all_tests test/src/run_all_tests.cpp)
  dendro_add_example(benchUtils test/src/benchUtils.cpp)
  dendro_add_example(benchUnzipSameLevel test/src/benchUnzipSameLevel.cpp)
  dendro_add_example(benchUnzipGather test/src/benchUnzipGather.cpp)
  dendro_add_example(testUnzipScatterKernels test/src/testUnzipScatterKernels.cpp)
  dendro_add_example(testUnzipExact test/src/testUnzipExact.cpp)
  if(DENDRO_UNZIP_CENTERED_FILL)
    dendro_add_example(testUnzipCenteredFill test/src/testUnzipCenteredFill.cpp)
    dendro_add_example(benchUnzipCenteredFill test/src/benchUnzipCenteredFill.cpp)
  endif()
  dendro_add_example(testMeshInvariants test/src/testMeshInvariants.cpp)
  dendro_add_example(testDGScatterMap test/src/testDGScatterMap.cpp)
  # exit 0 and the PASS line both required (see test/expect_pass.cmake)
  foreach(NP 2 3)
    add_test(NAME testDGScatterMap_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testDGScatterMap>;${MPIEXEC_POSTFLAGS}"
                     "-DEXPECT=testDGScatterMap: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testDGScatterMap_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  dendro_add_example(testOneActiveRank test/src/testOneActiveRank.cpp)
  foreach(NP 2 3)
    add_test(NAME testOneActiveRank_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testOneActiveRank>;${MPIEXEC_POSTFLAGS}"
                     "-DEXPECT=testOneActiveRank np ${NP}: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testOneActiveRank_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  dendro_add_example(testOctreeStructure test/src/testOctreeStructure.cpp)
  add_test(NAME testOctreeStructure COMMAND testOctreeStructure 6 1e-3)
  add_test(NAME testOctreeStructure_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testOctreeStructure>
                   ${MPIEXEC_POSTFLAGS} 6 1e-3)
  set_tests_properties(testOctreeStructure testOctreeStructure_2rank
                       PROPERTIES TIMEOUT 600)
  add_test(NAME testMeshInvariants COMMAND testMeshInvariants 6 1e-3)
  add_test(NAME testMeshInvariants_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testMeshInvariants>
                   ${MPIEXEC_POSTFLAGS} 6 1e-3)
  # 3 ranks: catches an inactive rank skipping the collective computeMinMaxLevel
  add_test(NAME testMeshInvariants_3rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testMeshInvariants>
                   ${MPIEXEC_POSTFLAGS} 6 1e-3)
  set_tests_properties(testMeshInvariants testMeshInvariants_2rank
                       testMeshInvariants_3rank PROPERTIES TIMEOUT 600)
  set_tests_properties(testMeshInvariants_3rank PROPERTIES
                       PASS_REGULAR_EXPRESSION "mesh invariants: PASS")
  if(DENDRO_ENABLE_HDF5)
    dendro_add_example(testVTKHDF test/src/testVTKHDF.cpp)
    add_test(NAME testVTKHDF COMMAND testVTKHDF 6 1e-3)
    add_test(NAME testVTKHDF_3rank
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testVTKHDF>
                     ${MPIEXEC_POSTFLAGS} 7 1e-4)
    set_tests_properties(testVTKHDF testVTKHDF_3rank PROPERTIES TIMEOUT 600)
  endif()
  add_test(NAME testUnzipExact COMMAND testUnzipExact 6 1e-3)
  if(DENDRO_UNZIP_CENTERED_FILL)
    add_test(NAME testUnzipCenteredFill COMMAND testUnzipCenteredFill 6 1e-3)
    add_test(NAME testUnzipCenteredFill_3rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};3;${MPIEXEC_PREFLAGS};$<TARGET_FILE:testUnzipCenteredFill>;${MPIEXEC_POSTFLAGS};6;1e-3;10"
                     "-DEXPECT=unzip centered fill: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testUnzipCenteredFill testUnzipCenteredFill_3rank PROPERTIES TIMEOUT 900)
  endif()
  set_tests_properties(testUnzipExact PROPERTIES TIMEOUT 600)
  # unzip and zip exactness off one rank, the active count part of the expected
  # output: grain 1000000 keeps 2 of 3 ranks active, grain 10 all 4
  foreach(CASE "3;1000000;2" "4;10;4")
    list(GET CASE 0 NP)
    list(GET CASE 1 GRAIN)
    list(GET CASE 2 ACT)
    add_test(NAME testUnzipExact_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testUnzipExact>;${MPIEXEC_POSTFLAGS};6;1e-3;${GRAIN}"
                     "-DEXPECT=active ranks: ${ACT} of ${NP}.*unzip exactness: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    add_test(NAME testZipExact_eO6_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testZipExact>;${MPIEXEC_POSTFLAGS};6;1e-3;0.1;6;4;${GRAIN}"
                     "-DEXPECT=active ranks: ${ACT} of ${NP}.*testZipExact: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testUnzipExact_${NP}rank testZipExact_eO6_${NP}rank
                         PROPERTIES TIMEOUT 600)
  endforeach()
  # remesh decision; 8 ranks keep 4 active (512 elements), premerge label
  dendro_add_example(testRemeshFlags test/src/testRemeshFlags.cpp)
  foreach(CASE "1;1" "3;3" "8;4")
    list(GET CASE 0 NP)
    list(GET CASE 1 ACT)
    add_test(NAME testRemeshFlags_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testRemeshFlags>;${MPIEXEC_POSTFLAGS}"
                     "-DEXPECT=active ranks: ${ACT} of ${NP}.*testRemeshFlags np ${NP}: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testRemeshFlags_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  set_tests_properties(testRemeshFlags_8rank PROPERTIES LABELS premerge)
  add_test(NAME testUnzipScatterKernels COMMAND testUnzipScatterKernels)
  dendro_add_example(testBlockRegroupE2B test/src/testBlockRegroupE2B.cpp)
  add_test(NAME testBlockRegroupE2B COMMAND testBlockRegroupE2B)
  add_test(NAME testBlockRegroupE2B_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testBlockRegroupE2B>
                   ${MPIEXEC_POSTFLAGS})

  # Self-checking, no arguments, no MPI, well under a second each.
  foreach(T testBlkAsyncZeroInit testBoundaryConditions testCloneNewSize testDerivSet
            testExplicitSimd testKOMatrix testKOSign testKOSimd testParamReader)
    add_test(NAME ${T} COMMAND ${T})
    set_tests_properties(${T} PROPERTIES TIMEOUT 120 LABELS unit)
  endforeach()

  if(WITH_CUDA)
    dendro_add_example(testLegacyDerivsGPU test/src/testLegacyDerivsGPU.cu)
    add_test(NAME testLegacyDerivsGPU COMMAND testLegacyDerivsGPU)
    set_tests_properties(testLegacyDerivsGPU PROPERTIES TIMEOUT 120 LABELS gpu)
    # passes when the compiler refuses padding 2 (element order 4)
    add_library(testGpuPadding2 OBJECT EXCLUDE_FROM_ALL
                test/src/testLegacyDerivsGPU.cu)
    target_compile_definitions(testGpuPadding2 PRIVATE TEST_PADDING=2)
    target_link_libraries(testGpuPadding2 PRIVATE dendro5 MPI::MPI_CXX)
    add_test(NAME testGpuPadding2Refused
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
                     --target testGpuPadding2)
    set_tests_properties(testGpuPadding2Refused PROPERTIES TIMEOUT 300
                         PASS_REGULAR_EXPRESSION "GPU stencils need padding 3")
  endif()

  # --- doctest-based unit tests (serial, registered with ctest) ---
  if(NOT TARGET doctest::doctest)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG        v2.5.3
    )
    FetchContent_MakeAvailable(doctest)
  endif()
  list(APPEND CMAKE_MODULE_PATH ${doctest_SOURCE_DIR}/scripts/cmake)
  include(doctest)

  function(dendro_add_doctest TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    target_link_libraries(${TARGET_NAME} PRIVATE dendro5 MPI::MPI_CXX doctest::doctest quadmath m)
    doctest_discover_tests(${TARGET_NAME})
  endfunction()

  dendro_add_doctest(testTensorKernels test/src/testTensorKernels.cpp)
  dendro_add_doctest(testProlongation test/src/testProlongation.cpp)
  dendro_add_example(testZipExact test/src/testZipExact.cpp)
  foreach(SAB 1 2 3)
    dendro_add_example(testZipExact_sabotage${SAB} test/src/testZipExact.cpp)
    target_compile_definitions(testZipExact_sabotage${SAB} PRIVATE ZIP_GATE_SABOTAGE=${SAB})
  endforeach()

  foreach(EO 4 6 8)
    add_test(NAME testZipExact_eO${EO} COMMAND testZipExact 6 1e-3 0.1 ${EO} 4)
    set_tests_properties(testZipExact_eO${EO} PROPERTIES TIMEOUT 600)
  endforeach()
  # the sabotage builds exist to show the gate can go red, so require that
  foreach(SAB 1 2 3)
    add_test(NAME testZipExact_sabotage${SAB}
             COMMAND testZipExact_sabotage${SAB} 6 1e-3 0.1 6 4)
    set_tests_properties(testZipExact_sabotage${SAB}
                         PROPERTIES TIMEOUT 600 WILL_FAIL TRUE)
  endforeach()
  dendro_add_example(testGhostPackExact test/src/testGhostPackExact.cpp)
  foreach(SAB 1 2 3)
    dendro_add_example(testGhostPackExact_sabotage${SAB} test/src/testGhostPackExact.cpp)
    target_compile_definitions(testGhostPackExact_sabotage${SAB} PRIVATE GHOST_GATE_SABOTAGE=${SAB})
  endforeach()
  # two ranks: one rank has no ghost exchange to compare
  add_test(NAME testGhostPackExact_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testGhostPackExact>
                   ${MPIEXEC_POSTFLAGS} 6 1e-3 0.1 6)
  set_tests_properties(testGhostPackExact_2rank PROPERTIES TIMEOUT 600)
  foreach(SAB 1 2 3)
    add_test(NAME testGhostPackExact_sabotage${SAB}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testGhostPackExact_sabotage${SAB}>
                     ${MPIEXEC_POSTFLAGS} 6 1e-3 0.1 6)
    set_tests_properties(testGhostPackExact_sabotage${SAB}
                         PROPERTIES TIMEOUT 600 WILL_FAIL TRUE)
  endforeach()
  # a fatal library error must make mpirun exit nonzero
  dendro_add_example(testAbortExitCode test/src/testAbortExitCode.cpp)
  add_test(NAME testAbortExitCode_2rank
           COMMAND ${CMAKE_COMMAND}
                   "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2;${MPIEXEC_PREFLAGS};$<TARGET_FILE:testAbortExitCode>;${MPIEXEC_POSTFLAGS}"
                   "-DEXPECT=async ctx not found"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_abort.cmake)
  add_test(NAME testAbortExitCode_interp_2rank
           COMMAND ${CMAKE_COMMAND}
                   "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2;${MPIEXEC_PREFLAGS};$<TARGET_FILE:testAbortExitCode>;interp;${MPIEXEC_POSTFLAGS}"
                   "-DEXPECT=not lies in the element"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_abort.cmake)
  # singleton (no launcher), so an exit(0) is seen; an MPI that cannot start a
  # singleton fails this test (intended, no skip)
  add_test(NAME testAbortExitCode_interp_singleton
           COMMAND ${CMAKE_COMMAND}
                   "-DCMD=$<TARGET_FILE:testAbortExitCode>;interp"
                   "-DEXPECT=not lies in the element"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_abort.cmake)
  set_tests_properties(testAbortExitCode_2rank testAbortExitCode_interp_2rank
                       testAbortExitCode_interp_singleton PROPERTIES TIMEOUT 300)
  dendro_add_example(testUnzipPlanExact test/src/testUnzipPlanExact.cpp)
  foreach(SAB 1 2 3)
    dendro_add_example(testUnzipPlanExact_sabotage${SAB} test/src/testUnzipPlanExact.cpp)
    target_compile_definitions(testUnzipPlanExact_sabotage${SAB} PRIVATE UNZIP_GATE_SABOTAGE=${SAB})
  endforeach()
  foreach(EO 4 6 8)
    add_test(NAME testUnzipPlanExact_eO${EO}
             COMMAND testUnzipPlanExact 6 1e-3 0.1 ${EO})
    set_tests_properties(testUnzipPlanExact_eO${EO} PROPERTIES TIMEOUT 600)
  endforeach()
  foreach(SAB 1 2 3)
    add_test(NAME testUnzipPlanExact_sabotage${SAB}
             COMMAND testUnzipPlanExact_sabotage${SAB} 6 1e-3 0.1 6)
    set_tests_properties(testUnzipPlanExact_sabotage${SAB}
                         PROPERTIES TIMEOUT 600 WILL_FAIL TRUE)
  endforeach()
  dendro_add_example(testStabilityEvolution test/src/testStabilityEvolution.cpp)
  # Mesh::unzip against the reference unzip, bitwise, over 5 fed-back steps
  add_test(NAME testStabilityEvolution_eO8
           COMMAND ${CMAKE_COMMAND}
                   "-DCMD=$<TARGET_FILE:testStabilityEvolution>;8;1e-4;0.1;8;5;24;1e-6"
                   "-DEXPECT=testStabilityEvolution: 0 value"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
  set_tests_properties(testStabilityEvolution_eO8 PROPERTIES TIMEOUT 300)
  dendro_add_example(testIsReMeshUnzip test/src/testIsReMeshUnzip.cpp)
  dendro_add_example(testInterpFaceClamp test/src/testInterpFaceClamp.cpp)
  dendro_add_example(testPointInterp test/src/testPointInterp.cpp)
  foreach(NP 1 3)
    add_test(NAME testPointInterp_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testPointInterp>;${MPIEXEC_POSTFLAGS}"
                     "-DEXPECT=testPointInterp np ${NP}: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testPointInterp_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  dendro_add_example(testAehBhahahaGuards test/src/testAehBhahahaGuards.cpp)
  add_test(NAME testAehBhahahaGuards COMMAND testAehBhahahaGuards)
  dendro_add_example(testAehCheckpointStatus
                     test/src/testAehCheckpointStatus.cpp)
  add_test(NAME testAehCheckpointStatus COMMAND testAehCheckpointStatus)
  add_test(NAME testAehCheckpointStatus_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testAehCheckpointStatus>
                   ${MPIEXEC_POSTFLAGS})
  # 3 ranks: a collecting rank outside the communicator (rank 3) fails here
  add_test(NAME testAehCheckpointStatus_3rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testAehCheckpointStatus>
                   ${MPIEXEC_POSTFLAGS})
  dendro_add_example(testAehTrackedCenter test/src/testAehTrackedCenter.cpp)
  add_test(NAME testAehTrackedCenter COMMAND testAehTrackedCenter)
  add_test(NAME testAehTrackedCenter_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testAehTrackedCenter>
                   ${MPIEXEC_POSTFLAGS})
  set_tests_properties(testAehTrackedCenter testAehTrackedCenter_2rank
                       PROPERTIES TIMEOUT 300 ENVIRONMENT OMP_NUM_THREADS=2)
  dendro_add_example(testAehCflRetry test/src/testAehCflRetry.cpp)
  add_test(NAME testAehCflRetry COMMAND testAehCflRetry)
  add_test(NAME testAehCflRetry_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testAehCflRetry>
                   ${MPIEXEC_POSTFLAGS})
  add_test(NAME testAehCflRetry_4rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testAehCflRetry>
                   ${MPIEXEC_POSTFLAGS})
  set_tests_properties(testAehCflRetry testAehCflRetry_2rank
                       PROPERTIES TIMEOUT 300 ENVIRONMENT OMP_NUM_THREADS=2)
  set_tests_properties(testAehCflRetry_4rank PROPERTIES TIMEOUT 300 PROCESSORS 4
                       ENVIRONMENT OMP_NUM_THREADS=1)
  dendro_add_example(testOctUtilsEdges test/src/testOctUtilsEdges.cpp)
  add_test(NAME testOctUtilsEdges COMMAND testOctUtilsEdges)
  add_test(NAME testOctUtilsEdges_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testOctUtilsEdges>
                   ${MPIEXEC_POSTFLAGS})
  dendro_add_example(testOctree2BlockMirror test/src/testOctree2BlockMirror.cpp)
  add_test(NAME testOctree2BlockMirror COMMAND testOctree2BlockMirror)
  dendro_add_example(testETSErrorControl test/src/testETSErrorControl.cpp)
  add_test(NAME testETSErrorControl COMMAND testETSErrorControl 4 4)
  add_test(NAME testETSErrorControl_2rank
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                   ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testETSErrorControl>
                   ${MPIEXEC_POSTFLAGS} 4 4)
  set_tests_properties(testETSErrorControl testETSErrorControl_2rank
                       PROPERTIES TIMEOUT 300)

  # compile-checks GR/ and pins the Lebedev/SWSH table invariants
  if(TARGET dendro_gr)
    dendro_add_example(testGwExtract test/src/testGwExtract.cpp)
    target_link_libraries(testGwExtract PRIVATE dendro_gr)
    add_test(NAME testGwExtract COMMAND testGwExtract)

    dendro_add_example(testGwPole test/src/testGwPole.cpp)
    target_link_libraries(testGwPole PRIVATE dendro_gr)
    foreach(NP 1 3)
      add_test(NAME testGwPole_${NP}rank
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                       ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testGwPole>
                       ${MPIEXEC_POSTFLAGS})
      # both write the same files
      set_tests_properties(testGwPole_${NP}rank PROPERTIES TIMEOUT 300
                           RESOURCE_LOCK testGwPole)
    endforeach()

    dendro_add_example(testPunctureTracker test/src/testPunctureTracker.cpp)
    target_link_libraries(testPunctureTracker PRIVATE dendro_gr)
    foreach(NP 1 4)
      add_test(NAME testPunctureTracker_${NP}rank
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
                       ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testPunctureTracker>
                       ${MPIEXEC_POSTFLAGS})
      set_tests_properties(testPunctureTracker_${NP}rank PROPERTIES TIMEOUT 300)
    endforeach()
  endif()

  dendro_add_example(testLTSBlkVec ODE/examples/testLTSBlkVec.cpp)
  dendro_add_example(testBlkAsyncZeroInit test/src/testBlkAsyncZeroInit.cpp)
  dendro_add_example(dgVecTest FEM/examples/src/dgVecTest.cpp)
  dendro_add_example(testInterp FEM/examples/src/testInterp.cpp)
  dendro_add_example(meshLoop examples/src/meshLooping.cpp)
  dendro_add_example(refEl FEM/examples/src/refelExample.cpp)
  dendro_add_example(refElOctree FEM/examples/src/refelOctreeExample.cpp)
  dendro_add_example(transportEq ODE/examples/transportEq.cpp)
  dendro_add_example(laplaceEq FEM/examples/src/laplace.cpp)
  dendro_add_example(heatEq FEM/examples/src/heatMat.cpp FEM/examples/src/heatVec.cpp FEM/examples/src/heatEq.cpp)
  dendro_add_example(subDAExample FEM/examples/src/subdaExample.cpp)
  dendro_add_example(sfcLaplaceEq FEM/examples/src/sfcLaplace.cpp)

  # --- Derivative tests (require toml11 for config) ---
  # fetch toml11 if the parent project hasn't already provided it
  if(NOT TARGET toml11::toml11)
    FetchContent_Declare(
        toml11
        GIT_REPOSITORY https://github.com/ToruNiina/toml11.git
        GIT_TAG        v4.4.0
    )
    FetchContent_MakeAvailable(toml11)
  endif()
  function(dendro_add_deriv_test TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    target_link_libraries(${TARGET_NAME} PRIVATE dendro5 MPI::MPI_CXX toml11::toml11 m)
    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include/derivatives)
  endfunction()

  dendro_add_deriv_test(testCompactDerivs test/src/testCompactDerivs.cpp)
  dendro_add_deriv_test(testMatrixMul test/src/testMatMul.cpp)
  dendro_add_deriv_test(testNOVA test/src/testNova.cpp)
  dendro_add_deriv_test(testKODiss test/src/testKODiss.cpp)
  dendro_add_deriv_test(testDerivOnGrid test/src/derivativeConvergence.cpp test/src/derivativeCtx.cpp)
  dendro_add_deriv_test(buildGlobalMat test/src/globalMatrixBuilding.cpp test/src/derivativeCtx.cpp)
  dendro_add_deriv_test(testLibXSMMvBLAS test/src/testLibXSMMvBLAS.cpp)
  dendro_add_deriv_test(testAllDerivs test/src/testAllDerivs.cpp)
  dendro_add_deriv_test(testDerivConvergence test/src/testDerivConvergence.cpp)
  add_test(NAME testDerivConvergence_orderGate
           COMMAND testDerivConvergence convergence_results.csv --gate)
  set_tests_properties(testDerivConvergence_orderGate PROPERTIES TIMEOUT 900)
  # premerge tier (plain `ctest`, or scripts/premerge.sh): derivatives through
  # a real mesh's blocks, unzip padding and boundary flags
  dendro_add_deriv_test(testDerivOnMesh test/src/testDerivOnMesh.cpp)
  add_test(NAME testDerivOnMesh_2rank
           COMMAND ${CMAKE_COMMAND}
                   "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};2;${MPIEXEC_PREFLAGS};$<TARGET_FILE:testDerivOnMesh>;${MPIEXEC_POSTFLAGS}"
                   "-DEXPECT=testDerivOnMesh np 2: .*PASS"
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
  set_tests_properties(testDerivOnMesh_2rank PROPERTIES TIMEOUT 300
                       LABELS premerge)
  dendro_add_deriv_test(testZipAverage test/src/testZipAverage.cpp)
  # grain 1000000 keeps 2 of 3 ranks active
  foreach(CASE "1;10;1" "2;10;2" "3;1000000;2" "4;10;4")
    list(GET CASE 0 NP)
    list(GET CASE 1 GRAIN)
    list(GET CASE 2 ACT)
    add_test(NAME testZipAverage_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testZipAverage>;${MPIEXEC_POSTFLAGS};${GRAIN}"
                     "-DEXPECT=active ranks: ${ACT} of ${NP}.*testZipAverage np ${NP}: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testZipAverage_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  dendro_add_example(testL2Integral test/src/testL2Integral.cpp)
  # grain 1000000 keeps 2 of 3 ranks active
  foreach(CASE "1;10;1" "3;1000000;2" "4;10;4")
    list(GET CASE 0 NP)
    list(GET CASE 1 GRAIN)
    list(GET CASE 2 ACT)
    add_test(NAME testL2Integral_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testL2Integral>;${MPIEXEC_POSTFLAGS};${GRAIN}"
                     "-DEXPECT=active ranks: ${ACT} of ${NP}.*testL2Integral np ${NP}: PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testL2Integral_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  dendro_add_deriv_test(testBandedVsXSMM test/src/testBandedVsXSMM.cpp)
  dendro_add_deriv_test(testCCFD test/src/testCCFD.cpp)
  add_test(NAME testCCFD COMMAND testCCFD)
  dendro_add_deriv_test(testFusedMixed test/src/testFusedMixed.cpp)
  dendro_add_deriv_test(testRhsWorkflow test/src/testRhsWorkflow.cpp)
  dendro_add_deriv_test(testDerivSet test/src/testDerivSet.cpp)
  dendro_add_deriv_test(benchDerivBlockStage test/src/benchDerivBlockStage.cpp)
  dendro_add_deriv_test(testKOMatrix test/src/testKOMatrix.cpp)
  dendro_add_deriv_test(testExplicitSimd test/src/testExplicitSimd.cpp)
  dendro_add_deriv_test(testKOSimd test/src/testKOSimd.cpp)
  dendro_add_deriv_test(testMixedSetTrim test/src/testMixedSetTrim.cpp)
  add_test(NAME testMixedSetTrim COMMAND testMixedSetTrim)
  set_tests_properties(testMixedSetTrim PROPERTIES TIMEOUT 300)
  dendro_add_deriv_test(testKOSign test/src/testKOSign.cpp)
  # growth rates of every registered scheme at a physical wall
  dendro_add_deriv_test(testWallRowEigenvalues test/src/testWallRowEigenvalues.cpp)
  foreach(EO 6 8)
    add_test(NAME testWallRowEigenvalues_eO${EO}
             COMMAND testWallRowEigenvalues ${EO}
                     ${CMAKE_CURRENT_SOURCE_DIR}/test/wall_row_rates_eO${EO}.txt)
    set_tests_properties(testWallRowEigenvalues_eO${EO} PROPERTIES TIMEOUT 600
                         LABELS premerge)
  endforeach()
  dendro_add_deriv_test(testParamReader test/src/testParamReader.cpp)
  dendro_add_deriv_test(testBoundaryConditions test/src/testBoundaryConditions.cpp)
  dendro_add_deriv_test(testKimByu17 test/src/testKimByu17.cpp)
  add_test(NAME testKimByu17 COMMAND testKimByu17)
  dendro_add_deriv_test(testSchemeMoments test/src/testSchemeMoments.cpp)
  add_test(NAME testSchemeMoments COMMAND testSchemeMoments)
  dendro_add_deriv_test(testSchemeRows test/src/testSchemeRows.cpp)
  add_test(NAME testSchemeRows COMMAND testSchemeRows)
  dendro_add_deriv_test(testSchemeFitsEleOrder test/src/testSchemeFitsEleOrder.cpp)
  add_test(NAME testSchemeFitsEleOrder COMMAND testSchemeFitsEleOrder)
  # checkpoint round trip; 8 ranks carry the premerge label
  dendro_add_example(testCheckpointRoundTrip test/src/testCheckpointRoundTrip.cpp)
  foreach(NP 1 3 8)
    add_test(NAME testCheckpointRoundTrip_${NP}rank
             COMMAND ${CMAKE_COMMAND}
                     "-DCMD=${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};$<TARGET_FILE:testCheckpointRoundTrip>;${MPIEXEC_POSTFLAGS}"
                     "-DEXPECT=testCheckpointRoundTrip np ${NP}: 0 failed.*PASS"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(testCheckpointRoundTrip_${NP}rank PROPERTIES TIMEOUT 300)
  endforeach()
  set_tests_properties(testCheckpointRoundTrip_8rank PROPERTIES LABELS premerge)
  dendro_add_deriv_test(testCloneNewSize test/src/testCloneNewSize.cpp)
  dendro_add_deriv_test(testTimeIntegratorOrder test/src/testTimeIntegratorOrder.cpp)
  dendro_add_deriv_test(testMeshTimeIntegrator test/src/testMeshTimeIntegrator.cpp)

  # dendro_add_checked_test(<name> <ranks, 0 = no mpiexec> <regex> <target> [args])
  function(dendro_add_checked_test NAME NP EXPECT TARGET)
    set(CMD $<TARGET_FILE:${TARGET}>)
    if(NP GREATER 0)
      set(CMD "${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG};${NP};${MPIEXEC_PREFLAGS};${CMD};${MPIEXEC_POSTFLAGS}")
    endif()
    add_test(NAME ${NAME}
             COMMAND ${CMAKE_COMMAND} "-DCMD=${CMD};${ARGN}" "-DEXPECT=${EXPECT}"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/test/expect_pass.cmake)
    set_tests_properties(${NAME} PROPERTIES TIMEOUT 300)
  endfunction()

  dendro_add_checked_test(testTimeIntegratorOrder 0 "ALL CHECKS PASS"
                          testTimeIntegratorOrder)
  dendro_add_checked_test(testMeshTimeIntegrator 0 "ALL CHECKS PASS"
                          testMeshTimeIntegrator 4 6 both)
  foreach(NP 1 2 4)
    dendro_add_checked_test(testInterpFaceClamp_${NP}rank ${NP} "PASS"
                            testInterpFaceClamp)
  endforeach()
  dendro_add_checked_test(testAehBhahahaGuards_3rank 3
                          "testAehBhahahaGuards: PASS" testAehBhahahaGuards)
  # treesort options: 1 remove duplicates, 2 construct, 6 construct + balance
  foreach(OPT 1 2 6)
    foreach(NP 1 4)
      dendro_add_checked_test(testOctUtils_opt${OPT}_${NP}rank ${NP}
                              "testOctUtils options ${OPT}: 0 check"
                              testOctUtils 600 3 8 1e-5 0 ${OPT})
    endforeach()
  endforeach()
  dendro_add_checked_test(run_all_tests_4rank 4 "run_all_tests: 0 validator"
                          run_all_tests 8 1e-5 0.1 6)
  # crash checks only: these two print results but exit 0 whatever they find
  dendro_add_checked_test(meshE2NCheck_4rank 4 "." meshE2NCheck testing 100 3 8
                          1e-5 0 1 2)
  dendro_add_checked_test(testInterp_1rank 1 "." testInterp 8 1e-5 1e-5 6 0)
  # Poisson solves with an analytic solution (FEM_CG path)
  dendro_add_checked_test(heatEq_4rank 4 "heatEq: CG converged.*: PASS"
                          heatEq 8 1e-5 1e-5 6)
  # the iteration limit of 250 also catches a slowdown
  dendro_add_checked_test(laplaceEq_4rank 4 "laplaceEq: CG converged.*: PASS"
                          laplaceEq 8 1e-5 1e-5 6 250)

  if(WITH_CUDA)
    # cuda GPU tests
    # DVector as the host compiler builds it: no CUDA source in the executable
    dendro_add_example(testDvecDevice test/src/testDvecDevice.cpp)
    set_target_properties(testDvecDevice PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME testDvecDevice COMMAND testDvecDevice)
    add_executable(testDvecDeviceNvcc GPU/src/testDvecDeviceNvcc.cu)
    target_link_libraries(testDvecDeviceNvcc PRIVATE dendro5)
    set_target_properties(testDvecDeviceNvcc PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME testDvecDeviceNvcc COMMAND testDvecDeviceNvcc)
    foreach(T testDvecDevice testDvecDeviceNvcc)
      # ghosts exist on two ranks only
      add_test(NAME ${T}_2rank
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                       ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${T}> ${MPIEXEC_POSTFLAGS})
      add_test(NAME ${T}_mixed COMMAND ${T} mixed)
      add_test(NAME ${T}_layout COMMAND ${T} layout)
      add_test(NAME ${T}_padded COMMAND ${T} padded)
      set_tests_properties(${T}_mixed PROPERTIES PASS_REGULAR_EXPRESSION
                           "axpby needs x and y in the same location")
      set_tests_properties(${T}_layout PROPERTIES PASS_REGULAR_EXPRESSION
                           "axpby needs device vectors of the same layout")
      set_tests_properties(${T}_padded PROPERTIES PASS_REGULAR_EXPRESSION
                           "axpby on the local part of a device vector needs")
      # reaching the last line means nothing stopped the run
      set_tests_properties(${T}_mixed ${T}_layout ${T}_padded PROPERTIES
                           FAIL_REGULAR_EXPRESSION "(PASS|FAIL) testDvecDevice")
      set_tests_properties(${T} ${T}_2rank ${T}_mixed ${T}_layout ${T}_padded
                           PROPERTIES TIMEOUT 300 LABELS gpu)
    endforeach()
    add_executable(run_meshgpu_tests ${CMAKE_CURRENT_SOURCE_DIR}/GPU/src/run_meshgpu_tests.cu)
    target_link_libraries(run_meshgpu_tests PRIVATE dendro5) # dendro5_cuda)
    target_include_directories(run_meshgpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/GPU/include)
    # NOTE: CUDA_SEPARABLE_COMPILATION is a necessity for the refel stuff (keeps us from having to redefine it)
    set_target_properties(run_meshgpu_tests PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    add_executable(testMeshGpuVsCpu ${CMAKE_CURRENT_SOURCE_DIR}/GPU/src/testMeshGpuVsCpu.cu)
    target_link_libraries(testMeshGpuVsCpu PRIVATE dendro5)
    target_include_directories(testMeshGpuVsCpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/GPU/include)
    set_target_properties(testMeshGpuVsCpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    # order 2 is left out: the bump refinement yields a uniform mesh there, so the
    # run would not exercise a level jump
    add_test(NAME testMeshGpuVsCpu_eO4 COMMAND testMeshGpuVsCpu 5 1e-3 4)
    add_test(NAME testMeshGpuVsCpu_eO6 COMMAND testMeshGpuVsCpu 5 1e-3 6)
    add_test(NAME testMeshGpuVsCpu_eO8 COMMAND testMeshGpuVsCpu 5 1e-3 8)
    # two ranks is the only coverage the DG ghost packers get
    add_test(NAME testMeshGpuVsCpu_2rank
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:testMeshGpuVsCpu>
                     ${MPIEXEC_POSTFLAGS} 5 1e-3 8)
    set_tests_properties(testMeshGpuVsCpu_eO4 testMeshGpuVsCpu_eO6
                         testMeshGpuVsCpu_eO8 testMeshGpuVsCpu_2rank
                         PROPERTIES TIMEOUT 600 LABELS gpu
                                    SKIP_RETURN_CODE 77)

    add_executable(testDerivsBackToBack ${CMAKE_CURRENT_SOURCE_DIR}/GPU/src/testDerivsBackToBack.cu)
    target_link_libraries(testDerivsBackToBack PRIVATE dendro5)
    target_include_directories(testDerivsBackToBack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/GPU/include)
    add_test(NAME testDerivsBackToBack COMMAND testDerivsBackToBack 2048 10)
    set_tests_properties(testDerivsBackToBack PROPERTIES TIMEOUT 300 LABELS gpu
                                                         SKIP_RETURN_CODE 77)
  endif()
endif()
