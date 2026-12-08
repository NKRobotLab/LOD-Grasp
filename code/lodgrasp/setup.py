from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent

setup(
    name="lodgrasp-review",
    version="1.0.0",
    description="Anonymous LOD-Grasp review artifact",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.10,<3.12",
)
