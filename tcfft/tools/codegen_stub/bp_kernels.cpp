// K8 back-projection kernels for tools/codegen_check.sh (device code only).
#include <tcsar/backprojection.h>
template __global__ void tcsar::bp::bp_tiled_kernel<32>(const tcsar::bp::cf*, const tcsar::bp::pos3*, tcsar::bp::geometry, tcsar::bp::cf*);
// naive kernel is a plain __global__ (instantiated by inclusion)
