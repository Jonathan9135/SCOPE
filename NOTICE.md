# Provenance and rights

The software and data here have different origins. No new repository-wide license is assigned. Existing notices remain in force.

- NutShellGPU 1.4.0 simulator, ISA and tools retain their upstream credits and [Mulan PSL v2 license](cnn/third_party/nutshellgpu/LICENSE). The NutShellGPUbackend subset has its own [license](openroad/course/LICENSE). Attribution in their headers is retained.
- The OpenROAD comparison references OpenROAD b16bda7 and the gpl placement module. See [OpenROAD](openroad/LICENSE.OpenROAD) and [gpl](openroad/LICENSE.gpl-module) notices. The BiCGSTAB iteration in the E8 solver follows Eigen. See [attribution](solvers/e8/NOTICE.Eigen) and [MPL 2.0](solvers/e8/LICENSE.Eigen).
- The three-channel convolutional network and CUDA training sources correspond to the label-corrected course implementation. The simulator, isolated RTL and placement timings are separate experiments.
- MNIST is credited to Yann LeCun, Corinna Cortes and Christopher J. C. Burges. [MNIST](https://yann.lecun.com/exdb/mnist/) examples illustrate the paper. Derived records include class labels, logits, support counts, detector decisions and elapsed ticks. The 60,000 training images are represented by a support histogram.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is credited to Zalando Research. [Kuzushiji](https://github.com/rois-codh/kmnist) is credited to ROIS-DS Center for Open Data in the Humanities and the National Institute of Japanese Literature under CC BY-SA 4.0. The cross-dataset timing tables contain derived measurements.
- The transfer study used [TorchVision MnasNet 1.0](https://pytorch.org/vision/stable/models/mnasnet.html) and [Imagenette2-160](https://github.com/fastai/imagenette). Only derived measurements, generated designs and checks are needed for the public audit. The original photos and pretrained network are not distributed here.
- The original raw replay studies have digests in `studies.json`. The compact checks use the included records. Consult the license terms of the upstream toolchains and datasets before further distribution.
