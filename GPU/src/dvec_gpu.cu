/**
 * @brief The one compiled definition of DVector's CUDA calls.
 */
#include "dvec.h"

namespace ot {

template <typename T>
T* DVecCuda<T>::host_malloc(unsigned int n) {
    return GPUDevice::host_malloc<T>(n);
}

template <typename T>
void DVecCuda<T>::host_free(T* ptr) {
    GPUDevice::host_free<T>(ptr);
}

template <typename T>
T* DVecCuda<T>::device_malloc(unsigned int n) {
    return GPUDevice::device_malloc<T>(n);
}

template <typename T>
void DVecCuda<T>::device_free(T* ptr) {
    GPUDevice::device_free<T>(ptr);
}

template <typename T>
void DVecCuda<T>::device_copy(T* dst, const T* src, unsigned int n) {
    GPUDevice::check_error(
        cudaMemcpy(dst, src, sizeof(T) * n, cudaMemcpyDeviceToDevice));
}

template <typename T>
void DVecCuda<T>::device_axpy(unsigned int lb, unsigned int le,
                              unsigned int szpdof, unsigned int dof, T a,
                              const T* x, T* y) {
    dim3 gb = dim3((le - lb) / GPU_MAX_THREADS_PER_BLOCK + 1, dof, 1);
    dim3 tb = dim3(GPU_MAX_THREADS_PER_BLOCK, 1, 1);
    axpy_cu_2d<<<gb, tb>>>(lb, le, szpdof, a, x, y);
    GPUDevice::device_synchronize();
    GPUDevice::check_last_error();
}

template struct DVecCuda<float>;
template struct DVecCuda<double>;

}  // namespace ot
