// CUDA arm of the E8 placer (nvcc). Same program, CUDA backend only.
#include "e8_backend_cuda.h"
#ifndef __CUDA_ARCH__
namespace e8 { bool g_parallel = false; }
#endif
#include "e8gp_main.h"
int main(int argc, char** argv) { return e8::main_guarded(argc, argv); }
