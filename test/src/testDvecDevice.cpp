/**
 * @brief Host-compiled code allocates, copies and adds device DVectors.
 * GPU/src/testDvecDeviceNvcc.cu compiles this file with nvcc.
 * Oracle: exact integers; local_only leaves ghosts untouched.
 * Catches a DVector member that does nothing or reads a device pointer on the
 * host when the host compiler builds it.
 */
#include <cuda_runtime.h>
#include <mpi.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "dvec.h"
#include "meshUtils.h"
#include "octUtils.h"

// y = 3x - 2y on one vector type and location; returns the wrong values
template <typename T>
static unsigned int check_axpby(const ot::Mesh* mesh, ot::DVEC_TYPE type,
                                ot::DVEC_LOC loc, bool local_only,
                                bool ghosted) {
    using Vec              = ot::DVector<T, unsigned int>;
    const unsigned int dof = 2;
    Vec x, y;
    x.create_vector(mesh, type, loc, dof, ghosted);
    y.create_vector(mesh, type, loc, dof, ghosted);

    const unsigned int n = x.get_size();
    std::vector<T> x0(n), y0(n), out(n);
    for (unsigned int i = 0; i < n; i++) {
        x0[i] = i + 1;
        y0[i] = 5 * (i % 1000) + 7;
    }
    cudaMemcpy(x.get_vec_ptr(), x0.data(), sizeof(T) * n, cudaMemcpyDefault);
    cudaMemcpy(y.get_vec_ptr(), y0.data(), sizeof(T) * n, cudaMemcpyDefault);
    Vec::axpby(mesh, T(3), x, T(-2), y, local_only);
    cudaMemcpy(out.data(), y.get_vec_ptr(), sizeof(T) * n, cudaMemcpyDefault);

    const bool nodal       = type == ot::DVEC_TYPE::OCT_SHARED_NODES;
    const unsigned int npe = mesh->getNumNodesPerElement();
    const unsigned int nb  = nodal ? mesh->getNodeLocalBegin()
                                   : mesh->getElementLocalBegin() * npe;
    const unsigned int ne  = nodal ? mesh->getNodeLocalEnd()
                                   : mesh->getElementLocalEnd() * npe;
    const unsigned int per_dof = n / dof;
    unsigned int wrong         = 0;
    for (unsigned int i = 0; i < n; i++) {
        const unsigned int node = i % per_dof;
        const bool updated      = !local_only || !ghosted || (node >= nb && node < ne);
        wrong += out[i] != (updated ? 3 * x0[i] - 2 * y0[i] : y0[i]);
    }
    if (cudaGetLastError() != cudaSuccess) wrong++;
    // a rank with neighbors must have ghosts, or local_only is not tested
    if (ghosted && mesh->getMPICommSize() > 1 && ne - nb == per_dof) wrong++;

    x.destroy_vector();
    y.destroy_vector();
    if (wrong)
        std::printf("axpby: %u of %u wrong, %zu-byte type, vector type %d, "
                    "location %d, local_only %d, ghosted %d\n",
                    wrong, n, sizeof(T), (int)type, (int)loc, (int)local_only,
            (int)ghosted);
    return wrong;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    m_uiMaxDepth = 4;
    _InitializeHcurve(m_uiDim);

    std::vector<ot::TreeNode> octree;
    createRegularOctree(octree, 2, m_uiDim, m_uiMaxDepth, MPI_COMM_WORLD);
    ot::Mesh* mesh = ot::createMesh(octree.data(), octree.size(), 4,
                                    MPI_COMM_WORLD, 0, ot::SM_TYPE::FDM);

    using DVec = ot::DVector<DendroScalar, unsigned int>;
    const unsigned int dof = 2;
    DVec host, x, y;
    host.create_vector(mesh, ot::DVEC_TYPE::OCT_SHARED_NODES,
                       ot::DVEC_LOC::HOST, dof);
    x.create_vector(mesh, ot::DVEC_TYPE::OCT_SHARED_NODES,
                    ot::DVEC_LOC::DEVICE, dof);
    y.create_vector(mesh, ot::DVEC_TYPE::OCT_SHARED_NODES,
                    ot::DVEC_LOC::DEVICE, dof);
    if (!x.get_vec_ptr() || !y.get_vec_ptr()) {
        std::printf("FAIL testDvecDevice: the device vector was not allocated\n");
        std::fflush(stdout);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const unsigned int n      = host.get_size();
    const size_t bytes        = sizeof(DendroScalar) * n;
    DendroScalar* const value = host.get_vec_ptr();
    for (unsigned int i = 0; i < n; i++) value[i] = i;
    cudaMemcpy(x.get_vec_ptr(), value, bytes, cudaMemcpyHostToDevice);

    y.copy_data(x);
    DVec::axpy(mesh, 2.0, x, y, true);
    cudaMemcpy(value, y.get_vec_ptr(), bytes, cudaMemcpyDeviceToHost);

    const unsigned int per_dof = n / dof;
    unsigned int wrong         = 0;
    for (unsigned int v = 0; v < dof; v++)
        for (unsigned int node = mesh->getNodeLocalBegin();
             node < mesh->getNodeLocalEnd(); node++) {
            const unsigned int i = v * per_dof + node;
            wrong += value[i] != 3.0 * i;
        }
    if (cudaGetLastError() != cudaSuccess) wrong++;

    // each of these must stop with an error
    if (argc > 1) {
        const bool padded = !std::strcmp(argv[1], "padded");
        DVec z;
        z.create_vector(mesh,
                        padded ? ot::DVEC_TYPE::OCT_LOCAL_WITH_PADDING
                               : ot::DVEC_TYPE::OCT_LOCAL_NODES,
                        ot::DVEC_LOC::DEVICE, dof);
        const bool mixed = !std::strcmp(argv[1], "mixed");
        DVec::axpby(mesh, 3.0, mixed ? host : z, -2.0, padded ? z : y, true);
    }

    for (ot::DVEC_LOC loc : {ot::DVEC_LOC::HOST, ot::DVEC_LOC::DEVICE})
        for (ot::DVEC_TYPE type : {ot::DVEC_TYPE::OCT_SHARED_NODES,
                                   ot::DVEC_TYPE::OCT_LOCAL_NODES})
            for (bool local_only : {true, false}) {
                wrong += check_axpby<double>(mesh, type, loc, local_only, true);
                wrong += check_axpby<float>(mesh, type, loc, local_only, true);
                // the host path reads out of range without ghosts
                if (loc == ot::DVEC_LOC::HOST) continue;
                wrong += check_axpby<double>(mesh, type, loc, local_only, false);
                wrong += check_axpby<float>(mesh, type, loc, local_only, false);
            }

    host.destroy_vector();
    x.destroy_vector();
    y.destroy_vector();
    delete mesh;
    std::printf("%s testDvecDevice: %u values wrong\n",
                wrong ? "FAIL" : "PASS", wrong);
    MPI_Finalize();
    return wrong ? 1 : 0;
}
