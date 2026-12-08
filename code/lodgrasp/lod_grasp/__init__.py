import os


def _promote_legacy_environment() -> None:
    """Accept legacy-prefixed overrides under the current environment names."""
    legacy_prefix = "GRASPGEN_"
    current_prefix = "LODGRASP_"
    for name, value in tuple(os.environ.items()):
        if name.startswith(legacy_prefix):
            os.environ.setdefault(current_prefix + name[len(legacy_prefix) :], value)


_promote_legacy_environment()

from lod_grasp.utils.logging_config import setup_logging

# Set up logging when the package is imported
setup_logging()

# Version info
__version__ = "0.1.0"
