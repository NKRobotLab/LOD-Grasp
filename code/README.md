# LOD-Grasp source code


| Path | Contents |
| --- | --- |
| [`code/configs/`](code/configs/) | Training, inference, and ablation configurations |
| [`code/scripts/`](code/scripts/) | Training and inference entry points |
| [`code/lodgrasp/`](code/lodgrasp/) | Python implementation and PointNet++ CUDA extension |
| [`code/dataset_tools/`](code/dataset_tools/) | Dataset-processing utilities |
| [`code/data/splits/`](code/data/splits/) | Dataset split manifests |

The supplied environment targets Python 3.11 and a CUDA-capable PyTorch setup. See `environment.yml` and `requirements-lock.txt` for dependencies. See `python scripts/infer_lodgrasp.py --help` for the inference arguments after installing the dependencies.


## Third-party notices

This implementation builds on [NVIDIA GraspGen](https://github.com/NVlabs/GraspGen). The included GraspGen code and derivatives carry the [NVIDIA license](LICENSE), which limits use to noncommercial research or evaluation. The original copyright headers are retained.

The Panda gripper meshes match the corresponding files in the GraspGen asset directory. See [the upstream asset license notices](LICENSE_ASSETS.md) and [the Franka ROS notice](licenses/Franka-ROS-NOTICE.txt). The [PointNet2 PyTorch notice](licenses/PointNet2-PyTorch-UNLICENSE.txt) and [PyTorch3D license](licenses/PyTorch3D-LICENSE.txt) are included for the inherited implementation components.
