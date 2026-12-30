# CUDA CNN training and inference

These are the ten source and build files from the label-corrected reference release. The tensor, model and arithmetic headers match the reference under `../competition/course_c3/basic_source` byte for byte. Fresh training changes the weights. The scheduling studies use the frozen model in `rtl/trial01/setup/model.bin.gz`.

On a CUDA host with CMake 3.18 or newer, adjust the GPU architecture if necessary. From this directory, use fresh build and model directories.

    cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=90
    cmake --build build --target train infer -j2
    mkdir model
    build/train train.f32 train.i32 60000 1 28 28 10 model
    COURSE_MODEL_DIR=model build/infer test.f32 10000 1 28 28 10

Inputs are contiguous little-endian float32 NCHW tensors and int32 class indices without IDX headers. The arguments after the filenames are N, C, H, W and number of classes. The example uses the original MNIST split. CUDA wall time, NutShellGPU simulated cycles and RTL grid ticks have different meanings.
