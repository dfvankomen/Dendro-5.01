/**
 * @brief Host-compiled code allocates, copies and adds device DVectors.
 * Oracle: y = x, then y += 2x, read back: 3x on the local nodes.
 * Catches the host compiler's copy of a DVector member doing nothing.
 */
#include <cuda_runtime.h>
#include <mpi.h>

#include <cstdio>
#include <vector>

#include "dvec.h"
#include "meshUtils.h"
#include "octUtils.h"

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

    host.destroy_vector();
    x.destroy_vector();
    y.destroy_vector();
    delete mesh;
    std::printf("%s testDvecDevice: %u of %u values wrong\n",
                wrong ? "FAIL" : "PASS", wrong, dof * per_dof);
    MPI_Finalize();
    return wrong ? 1 : 0;
}
