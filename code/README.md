# LOD-Grasp source code

This directory contains the LOD-Grasp research implementation released from the paper review artifact. The package name and entry points are retained for compatibility.

- `configs/` contains the training, inference, and ablation configurations.
- `scripts/` contains the training and inference entry points.
- `lodgrasp/` contains the Python implementation and the PointNet++ CUDA extension.
- `dataset_tools/` contains dataset-processing utilities, and `data/splits/` contains the split manifests.

The supplied environment targets Python 3.11 and a CUDA-capable PyTorch setup. See `environment.yml` and `requirements-lock.txt` for dependencies. Training and inference require external data or checkpoints referenced by the configurations. This source directory contains no datasets, model checkpoints, or paper PDFs. See `python scripts/infer_lodgrasp.py --help` for the inference arguments after installing the dependencies.

## Third-party notices

This implementation builds on [NVIDIA GraspGen](https://github.com/NVlabs/GraspGen). The included GraspGen code and derivatives carry the [NVIDIA license](LICENSE), which limits use to noncommercial research or evaluation. The original copyright headers are retained.

The Panda gripper meshes match the corresponding files in the GraspGen asset directory. See [the upstream asset license notices](LICENSE_ASSETS.md) and [the Franka ROS notice](licenses/Franka-ROS-NOTICE.txt). The [PointNet2 PyTorch notice](licenses/PointNet2-PyTorch-UNLICENSE.txt) and [PyTorch3D license](licenses/PyTorch3D-LICENSE.txt) are included for the inherited implementation components.
