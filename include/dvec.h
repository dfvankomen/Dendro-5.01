/**
 * @file dvec.h
 * @author Milinda Fernando
 * @brief Vector class with additional auxiliary information.
 * @version 0.1
 * @date 2019-12-19
 *
 * @copyright Copyright (c) 2019
 *
 */

#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "device.h"
#include "mathUtils.h"
#include "mesh.h"
#include "mpi.h"
namespace ot {
enum DVEC_TYPE {
    OCT_SHARED_NODES = 0,
    OCT_LOCAL_NODES,
    OCT_LOCAL_WITH_PADDING,
    OCT_CELL_CENTERED
};
enum DVEC_LOC { HOST = 0, DEVICE };

#ifdef WITH_CUDA
/**
 * @brief DVector's CUDA calls for float and double (GPU/src/dvec_gpu.cu).
 */
// NOTE: nvcc and the host compiler both compile DVector and the linker keeps
// either copy, so no member may depend on __CUDACC__.
template <typename T>
struct DVecCuda {
    static T* host_malloc(unsigned int n);
    static void host_free(T* ptr);
    static T* device_malloc(unsigned int n);
    static void device_free(T* ptr);
    static void device_copy(T* dst, const T* src, unsigned int n);
    static void device_axpy(unsigned int lb, unsigned int le,
                            unsigned int szpdof, unsigned int dof, T a,
                            const T* x, T* y);
    static void device_axpby(unsigned int lb, unsigned int le,
                             unsigned int szpdof, unsigned int dof, T a,
                             const T* x, T b, T* y);
};
#endif

template <typename T, typename I>
class DVector {
   protected:
    /**@brief ptr for the data*/
    T* m_data_ptr          = NULL;

    /**@brief size of the vector*/
    I m_size               = 0;

    /**@brief : true if allocated with ghost/halo regions, false otherwise */
    bool m_ghost_allocated = true;

    /**@brief: number of degrees of freedoms. */
    unsigned int m_dof;

    /**@brief : allocated vector type*/
    DVEC_TYPE m_vec_type;

    /**@brief : where the vector is allocated*/
    DVEC_LOC m_vec_loc;

    /**@brief: MPI Communicator for the vector*/
    MPI_Comm m_comm;

   public:
    /**@brief: default constructor*/
    DVector();

    /**@brief: destructor*/
    ~DVector();

    /**
     * @brief Construct a new vec create object
     *
     * @param pMesh : pointer to underlying ot::Mesh object
     * @param isGhosted : true if need to create a vector with halo regions.
     * @param isUnzip : true if this is unzip vector format (block local vector
     * format)
     * @param isElemental : true if this is elemental vector
     * @param dof : number of degrees of freedoms.
     */
    void create_vector(const ot::Mesh* pMesh, DVEC_TYPE type, DVEC_LOC loc,
                       unsigned int dof = 1, bool allocate_ghost = true);

    /**
     * @brief initialize a DVector object from already allocated ptr
     *
     * @param ptr allocated ptr
     * @param pMesh Mesh associated with the allocation
     * @param type DVector type
     * @param loc DVector location
     * @param dof DVector dof
     * @param allocate_ghost  DVector allocated ghost
     */
    void set_vec_ptr(T*& ptr, const ot::Mesh* pMesh, DVEC_TYPE type,
                     DVEC_LOC loc, unsigned int dof, bool allocate_ghost);

    /**@brief creates a similar vector as dvec*/
    void create_vector(const ot::DVector<T, I>& dvec);

    /**
     * @brief deallocates the vector object
     */
    void destroy_vector();

    /**@brief: returns the vec pointer*/
    inline T* get_vec_ptr() { return m_data_ptr; };
    inline const T* get_vec_ptr() const { return m_data_ptr; };

    /**
     * @brief update the vector pointer object.
     * @param vec : vec pointer
     */
    inline void restore_vec_ptr(T* vec) { m_data_ptr = vec; };

    /**
     * @brief : equal operator for the DVector
     *
     * @param other : DVector object
     * @return true if points to the same pointer.
     * @return false otherwise.
     */
    bool operator==(DVector<T, I>& other) const {
        return (m_data_ptr == (other.m_data_ptr));
    }

    /**@brief: returns the number of degrees of freedoms. */
    inline unsigned int get_dof() const { return m_dof; }

    inline MPI_Comm get_communicator() const { return m_comm; }
    inline DVEC_TYPE get_type() const { return m_vec_type; }
    inline DVEC_LOC get_loc() const { return m_vec_loc; }
    inline bool is_ghost_allocated() const { return m_ghost_allocated; }
    /**
     * @brief Get the Size vector
     * @return I
     */
    inline I get_size() const { return m_size; }

    /**
     * @brief returns the 2D vector. Note that the v2d assumeed to allocated no
     * need to be on the heap;
     * @param v2d
     */
    void to_2d(T** v2d);

    /**@brief: computes the min and max of the vector. */
    // void min_max(const ot::Mesh* pMesh, T& min, T& max, unsigned int dof=0);

    void copy_data(const DVector<T, I>& v);

    static void axpy(const ot::Mesh* const pMesh, T a, const DVector<T, I>& x,
                     DVector<T, I>& y, bool local_only = true);

    // Fused y += sum_{j<n} coeffs[j]*srcs[j] in one parallel region (vs one per
    // term). Order-j accumulation => bit-identical to sequential axpy; same
    // local_only semantics. Cuts per-RK-stage fork/joins.
    static void axpy_multi(const ot::Mesh* const pMesh, unsigned int n,
                           const T* coeffs, const DVector<T, I>* const* srcs,
                           DVector<T, I>& y);

    static void axpby(const ot::Mesh* const pMesh, T a, const DVector<T, I>& x,
                      T b, DVector<T, I>& y, bool local_only = true);

    static void grid_transfer(ot::Mesh* m_old, const ot::Mesh* m_new,
                              DVector<T, I>& v);
};

template <typename T, typename I>
DVector<T, I>::DVector() {
    m_data_ptr = NULL;
    m_size     = 0;
    m_dof      = 0;
    m_comm     = MPI_COMM_NULL;
}

template <typename T, typename I>
DVector<T, I>::~DVector() {}

template <typename T, typename I>
void DVector<T, I>::create_vector(const ot::Mesh* pMesh, DVEC_TYPE type,
                                  DVEC_LOC loc, unsigned int dof,
                                  bool allocate_ghost) {
    // set the internal fields based on input for storage
    m_dof             = dof;
    m_comm            = pMesh->getMPICommunicator();
    m_vec_type        = type;
    m_vec_loc         = loc;
    m_ghost_allocated = allocate_ghost;
    m_size            = 0;

    // sized in 64 bits so an overflow of I is caught below
    const unsigned long long dof64 = m_dof;
    unsigned long long sz          = 0;

    if (m_vec_type == DVEC_TYPE::OCT_SHARED_NODES)
        sz = (allocate_ghost) ? pMesh->getDegOfFreedom() * dof64
                              : pMesh->getNumLocalMeshNodes() * dof64;
    else if (m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES)
        sz = (allocate_ghost) ? pMesh->getDegOfFreedomDG() * dof64
                              : pMesh->getNumLocalMeshElements() * dof64 *
                                    pMesh->getNumNodesPerElement();
    else if (m_vec_type == DVEC_TYPE::OCT_LOCAL_WITH_PADDING)
        sz = pMesh->getDegOfFreedomUnZip() * dof64;
    else if (m_vec_type == DVEC_TYPE::OCT_CELL_CENTERED)
        sz = (allocate_ghost) ? pMesh->getAllElements().size() * dof64
                              : pMesh->getNumLocalMeshElements() * dof64;
    else {
        dendro_log(
            " unknown type in DVector, expected a value between 0 and 3, "
            "got: " +
            std::to_string(m_vec_type));
        MPI_Abort(m_comm, 1);
    }

    if (sz > std::numeric_limits<I>::max()) {
        std::cerr << "Error[DVector]: " << sz
                  << " entries on one rank do not fit the vector's index "
                     "type (max "
                  << std::numeric_limits<I>::max() << "), use more ranks"
                  << std::endl;
        MPI_Abort(m_comm, 1);
    }
    m_size = (I)sz;

    // NOTE: we don't want to allocate the memory if we're not active. But we
    // *must* have the vector initialized.
    if (!(pMesh->isActive())) return;

    if (m_vec_loc == DVEC_LOC::HOST) {
#ifdef WITH_CUDA
        m_data_ptr = DVecCuda<T>::host_malloc(m_size);
#ifdef DVEC_ZERO_ALLOC
        std::fill_n(m_data_ptr, m_size, T{});
#endif
#else

#if defined(DENDRO_HYBRID_OMP)
        // NUMA first-touch: malloc + parallel zero so pages land on the using
        // thread's node (matters on 2-socket nodes). Overwritten by init/unzip.
        m_data_ptr = (T*)malloc(sizeof(T) * m_size);
        if (m_data_ptr != nullptr) {
            T* __restrict__ p = m_data_ptr;
            bool block_ft     = false;
#if defined(_OPENMP)
            // Block-major first-touch for the unzip I/O buffers: place each
            // thread's contiguous block range on its own NUMA node so the RHS,
            // which consumes the SAME cost-balanced partition, streams local
            // (see the RHS NUMA Tax). The buffer is var-major -- [dof][NN] with
            // NN doubles per variable -- and within a variable region blocks are
            // laid out contiguously by offset, so a block-index partition maps to
            // contiguous byte stripes in every variable region. Only when the
            // BSSN layer explicitly asks for it and the layout is consistent;
            // otherwise fall back to the flat static fill below. Zeroing is
            // complete either way (boundaries span [0,NN]), so the result is
            // bit-identical to the flat fill.
            if (ot::g_padded_numa_first_touch &&
                m_vec_type == DVEC_TYPE::OCT_LOCAL_WITH_PADDING && m_dof > 0 &&
                (m_size % m_dof) == 0) {
                const std::vector<ot::Block>& blk = pMesh->getLocalBlockList();
                const unsigned int nb             = (unsigned int)blk.size();
                const int nt                      = omp_get_max_threads();
                if (nb > 0 && nt > 1) {
                    const size_t NN = m_size / m_dof;  // doubles per variable
                    std::vector<unsigned int> part(nt + 1);
                    ot::computeBalancedBlockPartition(blk.data(), nb,
                                                      (unsigned int)nt,
                                                      part.data());
                    // Per-variable byte boundaries with FULL coverage: [0..NN].
                    // Interior boundary t = the offset of the first block thread
                    // t owns; the ends are pinned to 0 and NN so no page is left
                    // unfaulted even if the block layout has leading/trailing
                    // padding not owned by any block.
                    std::vector<size_t> bnd(nt + 1);
                    bnd[0]  = 0;
                    bnd[nt] = NN;
                    bool okb = true;
                    for (int t = 1; t < nt; t++) {
                        const unsigned int fb = part[t];
                        bnd[t] = (fb < nb) ? (size_t)blk[fb].getOffset() : NN;
                    }
                    for (int t = 1; t <= nt; t++)
                        if (bnd[t] < bnd[t - 1] || bnd[t] > NN) okb = false;
                    if (okb) {
                        block_ft = true;
                        // Opt-in, one-time canary proving the block-major
                        // first-touch ran (BSSN_RHS_NUMA_VERBOSE=1).
                        static bool s_ft_canary = false;
                        if (!s_ft_canary &&
                            std::getenv("BSSN_RHS_NUMA_VERBOSE") != nullptr) {
                            s_ft_canary = true;
                            int r_ = 0;
                            MPI_Comm_rank(MPI_COMM_WORLD, &r_);
                            if (r_ == 0)
                                std::fprintf(
                                    stderr,
                                    "[dvec-numa] block-major first-touch ACTIVE: "
                                    "dof=%u NN=%zu nt=%d\n",
                                    m_dof, NN, nt);
                        }
#pragma omp parallel num_threads(nt)
                        {
                            const int t    = omp_get_thread_num();
                            const size_t a = bnd[t];
                            const size_t b = bnd[t + 1];
                            for (unsigned int v = 0; v < m_dof; v++) {
                                T* __restrict__ pv = p + (size_t)v * NN;
                                for (size_t i = a; i < b; i++) pv[i] = T{};
                            }
                        }
                    }
                }
            }
#endif
            if (!block_ft) {
                const size_t n_ = m_size;
#pragma omp parallel for
                for (size_t i = 0; i < n_; i++) p[i] = T{};
            }
        }
#elif defined(DVEC_ZERO_ALLOC)
        m_data_ptr = (T*)calloc(m_size, sizeof(T));
#else
        m_data_ptr = (T*)malloc(sizeof(T) * m_size);
#endif
// end DVEC_ZERO_ALLOC
#endif
        // end WITH_CUDA if

    } else if (m_vec_loc == DVEC_LOC::DEVICE) {
#ifdef WITH_CUDA
        m_data_ptr = DVecCuda<T>::device_malloc(m_size);
#else
        dendro_log("a device vector needs a build with WITH_CUDA=ON");
        MPI_Abort(m_comm, 1);
#endif

    } else {
        dendro_log(
            " unknown vector allocation location specified, should be HOST (0) "
            "or DEVICE (1), got: " +
            std::to_string(m_vec_loc));
        MPI_Abort(m_comm, 1);
    }
}

template <typename T, typename I>
void DVector<T, I>::set_vec_ptr(T*& ptr, const ot::Mesh* pMesh, DVEC_TYPE type,
                                DVEC_LOC loc, unsigned int dof,
                                bool allocate_ghost) {
    m_dof             = dof;
    m_comm            = pMesh->getMPICommunicator();
    m_vec_type        = type;
    m_vec_loc         = loc;
    m_ghost_allocated = allocate_ghost;
    m_size            = 0;

    if (m_vec_type == DVEC_TYPE::OCT_SHARED_NODES)
        (allocate_ghost) ? m_size = pMesh->getDegOfFreedom()* m_dof
                         : m_size = pMesh->getNumLocalMeshNodes() * m_dof;
    else if (m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES)
        (allocate_ghost) ? m_size = pMesh->getDegOfFreedomDG()* m_dof
                         : m_size = pMesh->getNumLocalMeshElements() *
                                    pMesh->getNumNodesPerElement() * m_dof;
    else if (m_vec_type == DVEC_TYPE::OCT_LOCAL_WITH_PADDING)
        (allocate_ghost) ? m_size = pMesh->getDegOfFreedomUnZip()* m_dof
                         : m_size = pMesh->getDegOfFreedomUnZip() * m_dof;
    else if (m_vec_type == DVEC_TYPE::OCT_CELL_CENTERED)
        (allocate_ghost) ? m_size = pMesh->getAllElements().size()* m_dof
                         : m_size = pMesh->getNumLocalMeshElements() * m_dof;
    else {
        dendro_log(" unknown type in DVector");
        MPI_Abort(m_comm, 1);
    }

    if (!(pMesh->isActive())) return;

    m_data_ptr = ptr;
    return;
}

template <typename T, typename I>
void DVector<T, I>::destroy_vector() {
    if (m_data_ptr == nullptr) return;

    if (m_vec_loc == DVEC_LOC::HOST) {
#ifdef WITH_CUDA
        DVecCuda<T>::host_free(m_data_ptr);
#else
        free(m_data_ptr);
#endif

    } else if (m_vec_loc == DVEC_LOC::DEVICE) {
#ifdef WITH_CUDA
        DVecCuda<T>::device_free(m_data_ptr);
#endif
    } else {
        dendro_log(" unknown vector deallocation location specified");
        MPI_Abort(m_comm, 1);
    }

    m_data_ptr = nullptr;
    m_size     = 0;
    m_dof      = 0;
}

template <typename T, typename I>
void DVector<T, I>::to_2d(T** v2d) {
    if (m_data_ptr == nullptr) return;

    assert((m_size % m_dof) == 0);
    const I sz_per_dof = m_size / m_dof;

    for (unsigned int i = 0; i < m_dof; i++)
        v2d[i] = m_data_ptr + i * sz_per_dof;

    return;
}

template <typename T, typename I>
void DVector<T, I>::copy_data(const DVector<T, I>& v) {
    if (m_data_ptr == nullptr) return;

    m_size            = v.m_size;
    m_dof             = v.m_dof;
    m_vec_type        = v.m_vec_type;
    m_vec_loc         = v.m_vec_loc;
    m_ghost_allocated = v.m_ghost_allocated;
    m_comm            = v.m_comm;

    T* dptr           = v.m_data_ptr;

    if (v.m_vec_loc == DVEC_LOC::HOST) {
#ifdef DENDRO_HYBRID_OMP
        // Threaded copy (was a serial memcpy): parallel bandwidth + NUMA
        // first-touch, mirroring axpy. Bit-identical.
        const size_t n            = m_size;
        T* __restrict__ dst       = m_data_ptr;
        const T* __restrict__ src = dptr;
#pragma omp parallel for
        for (size_t i = 0; i < n; i++) dst[i] = src[i];
#else
        std::memcpy(m_data_ptr, dptr, sizeof(T) * m_size);
#endif
    } else if (v.m_vec_loc == DVEC_LOC::DEVICE) {
#ifdef WITH_CUDA
        DVecCuda<T>::device_copy(m_data_ptr, v.m_data_ptr, m_size);
#endif
    }

    return;
}

template <typename T, typename I>
void DVector<T, I>::axpy(const ot::Mesh* const pMesh, T a,
                         const DVector<T, I>& x, DVector<T, I>& y,
                         bool local_only) {
    if (y.m_data_ptr == nullptr) return;

    // __restrict__ tells the compiler that x_ptr and y_ptr do not alias,
    // which removes the runtime alias check the compiler would otherwise
    // emit (with -O3 it emits versioned vectorized + scalar fallback loops).
    // Callers must not pass the same DVector as both x and y here — this is
    // a contract, not enforced.
    const T* __restrict__ x_ptr = x.m_data_ptr;
    T* __restrict__ y_ptr       = y.m_data_ptr;

    if (x.m_vec_loc == DVEC_LOC::HOST) {
        if (!local_only) {
            const unsigned int n = x.m_size;
            // node-independent stream op; threaded under the hybrid-OMP umbrella
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for
#endif
            for (unsigned int i = 0; i < n; i++) y_ptr[i] += a * x_ptr[i];

        } else {
            const unsigned int sz_dof = x.m_size / x.m_dof;
            const unsigned int npe    = pMesh->getNumNodesPerElement();
            if (x.m_vec_type == DVEC_TYPE::OCT_SHARED_NODES) {
                const unsigned int nb = pMesh->getNodeLocalBegin();
                const unsigned int ne = pMesh->getNodeLocalEnd();
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for collapse(2)
#endif
                for (unsigned int v = 0; v < x.m_dof; v++)
                    for (unsigned int node = nb; node < ne; node++)
                        y_ptr[v * sz_dof + node] +=
                            a * x_ptr[v * sz_dof + node];
            } else if (x.m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES) {
                const unsigned int nb = pMesh->getElementLocalBegin() * npe;
                const unsigned int ne = pMesh->getElementLocalEnd() * npe;
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for collapse(2)
#endif
                for (unsigned int v = 0; v < x.m_dof; v++)
                    for (unsigned int node = nb; node < ne; node++)
                        y_ptr[v * sz_dof + node] +=
                            a * x_ptr[v * sz_dof + node];
            }
        }

    } else if (x.m_vec_loc == DVEC_LOC::DEVICE) {
#ifdef WITH_CUDA
        if (x.m_dof == 0 || x.m_size == 0) return;
        DVecCuda<T>::device_axpy(
            pMesh->getNodeLocalBegin(), pMesh->getNodeLocalEnd(),
            x.m_size / x.m_dof, x.m_dof, a, x.m_data_ptr, y.m_data_ptr);
#endif
    }
}

template <typename T, typename I>
void DVector<T, I>::axpy_multi(const ot::Mesh* const pMesh, unsigned int n,
                               const T* coeffs,
                               const DVector<T, I>* const* srcs,
                               DVector<T, I>& y) {
    // Per-node sum in order j (one thread per node) => bit-identical to the
    // sequential axpy calls, one fork/join instead of n.
    if (n == 0 || y.m_data_ptr == nullptr) return;

    constexpr unsigned int MAXJ = 16;
    if (y.m_vec_loc != DVEC_LOC::HOST || n > MAXJ) {
        // Device path or unexpected term count: fall back to sequential axpy
        // (identical math, just without the fused single-region optimization).
        for (unsigned int j = 0; j < n; j++)
            DVector<T, I>::axpy(pMesh, coeffs[j], *srcs[j], y, true);
        return;
    }

    const unsigned int sz_dof = y.m_size / y.m_dof;
    const unsigned int npe    = pMesh->getNumNodesPerElement();
    unsigned int nb, ne;
    if (y.m_vec_type == DVEC_TYPE::OCT_SHARED_NODES) {
        nb = pMesh->getNodeLocalBegin();
        ne = pMesh->getNodeLocalEnd();
    } else if (y.m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES) {
        nb = pMesh->getElementLocalBegin() * npe;
        ne = pMesh->getElementLocalEnd() * npe;
    } else {
        return;
    }

    T* __restrict__ y_ptr = y.m_data_ptr;
    const T* sp[MAXJ];
    T cf[MAXJ];
    for (unsigned int j = 0; j < n; j++) {
        sp[j] = srcs[j]->m_data_ptr;
        cf[j] = coeffs[j];
    }

#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for collapse(2)
#endif
    for (unsigned int v = 0; v < y.m_dof; v++)
        for (unsigned int node = nb; node < ne; node++) {
            const unsigned int idx = v * sz_dof + node;
            T acc                  = y_ptr[idx];
            for (unsigned int j = 0; j < n; j++) acc += cf[j] * sp[j][idx];
            y_ptr[idx] = acc;
        }
}

template <typename T, typename I>
void DVector<T, I>::axpby(const ot::Mesh* const pMesh, T a,
                          const DVector<T, I>& x, T b, DVector<T, I>& y,
                          bool local_only) {
    if (y.m_data_ptr == nullptr) return;

    if (x.m_vec_loc != y.m_vec_loc) {
        dendro_log("axpby needs x and y in the same location (host or device)");
        MPI_Abort(y.m_comm, 1);
    }

    if (y.m_vec_loc == DVEC_LOC::DEVICE) {
#ifdef WITH_CUDA
        if (x.m_size != y.m_size || x.m_dof != y.m_dof ||
            x.m_vec_type != y.m_vec_type ||
            x.m_ghost_allocated != y.m_ghost_allocated) {
            dendro_log("axpby needs device vectors of the same layout");
            MPI_Abort(y.m_comm, 1);
        }
        if (x.m_dof == 0 || x.m_size == 0) return;
        const unsigned int sz_dof = x.m_size / x.m_dof;
        const unsigned int npe    = pMesh->getNumNodesPerElement();
        unsigned int lb = 0, le = sz_dof;
        if (local_only) {
            if (x.m_vec_type != DVEC_TYPE::OCT_SHARED_NODES &&
                x.m_vec_type != DVEC_TYPE::OCT_LOCAL_NODES) {
                dendro_log(
                    "axpby on the local part of a device vector needs shared "
                    "or element-local nodes, got vector type: " +
                    std::to_string(x.m_vec_type));
                MPI_Abort(y.m_comm, 1);
            }
            // without ghosts the whole vector is local
            if (x.m_ghost_allocated &&
                x.m_vec_type == DVEC_TYPE::OCT_SHARED_NODES) {
                lb = pMesh->getNodeLocalBegin();
                le = pMesh->getNodeLocalEnd();
            } else if (x.m_ghost_allocated) {
                lb = pMesh->getElementLocalBegin() * npe;
                le = pMesh->getElementLocalEnd() * npe;
            }
        }
        DVecCuda<T>::device_axpby(lb, le, sz_dof, x.m_dof, a, x.m_data_ptr, b,
                                  y.m_data_ptr);
        return;
#else
        dendro_log("a device vector needs a build with WITH_CUDA=ON");
        MPI_Abort(y.m_comm, 1);
#endif
    }

    // See note on axpy() above — __restrict__ promises x and y don't alias.
    const T* __restrict__ x_ptr = x.m_data_ptr;
    T* __restrict__ y_ptr       = y.m_data_ptr;

    if (!local_only) {
        const unsigned int n = x.m_size;
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for
#endif
        for (unsigned int i = 0; i < n; i++)
            y_ptr[i] = a * x_ptr[i] + b * y_ptr[i];

    } else {
        const unsigned int sz_dof = x.m_size / x.m_dof;
        const unsigned int npe    = pMesh->getNumNodesPerElement();
        if (x.m_vec_type == DVEC_TYPE::OCT_SHARED_NODES) {
            const unsigned int nb = pMesh->getNodeLocalBegin();
            const unsigned int ne = pMesh->getNodeLocalEnd();
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for collapse(2)
#endif
            for (unsigned int v = 0; v < x.m_dof; v++)
                for (unsigned int node = nb; node < ne; node++)
                    y_ptr[v * sz_dof + node] = a * x_ptr[v * sz_dof + node] +
                                               b * y_ptr[v * sz_dof + node];
        } else if (x.m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES) {
            const unsigned int nb = pMesh->getElementLocalBegin() * npe;
            const unsigned int ne = pMesh->getElementLocalEnd() * npe;
#ifdef DENDRO_HYBRID_OMP
#pragma omp parallel for collapse(2)
#endif
            for (unsigned int v = 0; v < x.m_dof; v++)
                for (unsigned int node = nb; node < ne; node++)
                    y_ptr[v * sz_dof + node] = a * x_ptr[v * sz_dof + node] +
                                               b * y_ptr[v * sz_dof + node];
        }
    }
}

template <typename T, typename I>
void DVector<T, I>::grid_transfer(ot::Mesh* m_old, const ot::Mesh* m_new,
                                  DVector<T, I>& dvec) {
    ot::DVector<T, I> vec_tmp = ot::DVector<T, I>();
    vec_tmp.create_vector(m_new, dvec.get_type(), dvec.get_loc(),
                          dvec.get_dof(), dvec.is_ghost_allocated());

    const unsigned int dof            = dvec.get_dof();

    T* in                             = dvec.get_vec_ptr();
    T* out                            = vec_tmp.get_vec_ptr();

    const unsigned int sz_per_dof_old = (dof != 0) ? dvec.get_size() / dof : 0;
    const unsigned int sz_per_dof_new =
        (dof != 0) ? vec_tmp.get_size() / dof : 0;

    if (dvec.m_vec_type == DVEC_TYPE::OCT_SHARED_NODES)
        m_old->interGridTransfer(in, out, m_new,
                                 ot::INTERGRID_TRANSFER_MODE::INJECTION, dof);
    else if (dvec.m_vec_type == DVEC_TYPE::OCT_LOCAL_NODES)
        m_old->interGridTransfer_DG(in, out, m_new, dof);
    else if (dvec.m_vec_type == DVEC_TYPE::OCT_CELL_CENTERED)
        m_old->interGridTransferCellVec(in, out, m_new, dof);
    else {
        dendro_log("Invalid vec mode for intergrid transfer");
        MPI_Abort(dvec.get_communicator(), 1);
    }

    // printf("%p\n", vec_tmp.get_vec_ptr());
    // printf("%p\n", dvec.get_vec_ptr());
    std::swap(vec_tmp, dvec);
    // printf("%p\n", vec_tmp.get_vec_ptr());
    // printf("%p\n", dvec.get_vec_ptr());
    vec_tmp.destroy_vector();

    return;
}

}  // end of namespace ot
