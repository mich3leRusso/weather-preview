#!/bin/bash
set -e
# Change to the directory where this script is
cd "$(dirname "$0")" || exit 1
WD=$(pwd)

# Set your environment setings if required
# source cuda stuff

# Set options (required)
PYTHON="python3.12" # What version of python to use (uv-installed, in ~/.local/bin)
VENV_NAME="anemoi312"
VENV_DIR="/path/to/venvs"
GIT_DIR="/path/to/venvs/git"
# End of options

# Checks (both directories must be created by hand)
if [ ! -d "${VENV_DIR}" ] || [ ! -d "${GIT_DIR}" ]; then
    echo "Did not find ${VENV_DIR} and/or ${GIT_DIR}"
    exit 1
fi

# Set temporary directories for anemoi install
# (kept outside the project dir: its path contains spaces, which break some builds)
TMPDIR="${VENV_DIR}/tmp_install"
PIP_CACHE_DIR="${VENV_DIR}/pip_cache"
export TMPDIR PIP_CACHE_DIR
mkdir -p "$TMPDIR"
mkdir -p "$PIP_CACHE_DIR"


# Make venv
cd "${VENV_DIR}"
if [ ! -d "${VENV_NAME}" ]; then
    echo "Make a new venv at ${VENV_DIR}/${VENV_NAME}"
    ${PYTHON} -m venv ${VENV_NAME}
    # Run the patch script for pip and certifi
    cd "${WD}"
    if [ ! -f "patch_python_venv.sh" ]; then
        echo "Did not find patch_python_venv.sh"
        exit 1
    fi
    ./patch_python_venv.sh -i -p "${VENV_DIR}/${VENV_NAME}"
else
    echo "Using existing venv at ${VENV_DIR}/${VENV_NAME}"
fi

# Source venv and check pip and certifi
cd "${VENV_DIR}"
source "${VENV_NAME}/bin/activate"
pip_version=$(${PYTHON} -c "import pip; print(pip.__version__)")
cert_version=$(${PYTHON} -c "import certifi; print(certifi.__version__)")
if [ "$pip_version" != "26.2.2" ] && [ "$pip_version" != "26.3" ]; then
	echo "pip is at version $pip_version, you need to upgrade!"
	exit 1
else
	echo "pip is at version $pip_version, continue"
fi
cert_version=$(echo $cert_version | sed 's/\.//g')
if [ "$cert_version" -lt "20261019" ]; then
	echo "certifi version $cert_version is too old!"
	exit 1
else
	echo "certifi version $cert_version looks okay, continue"
fi

# Then install anemoi and related packages
pip install torch==2.10.0 torchvision==0.25.0 triton==3.6.0
cd "${GIT_DIR}"
mkdir -p anemoi_aug2026
cd anemoi_aug2026
[ -d anemoi-core ] || git clone https://github.com/ecmwf/anemoi-core.git
cd anemoi-core
git checkout c3c7a893f7555f74f2b7a917a34bd306ef7171b3
cd ../
pip install anemoi-datasets==0.5.41
pip install -e anemoi-core/graphs
pip install -e anemoi-core/models
pip install -e anemoi-core/training
[ -d anemoi-transform ] || git clone https://github.com/ecmwf/anemoi-transform.git
cd anemoi-transform
git checkout 59209e5dce2517b2840c2ce79f57d1808ae91449
pip install -e .
pip install anemoi-inference[netcdf]==0.12.0
pip install trimesh
pip install datashader
pip install cartopy
pip install "ray[tune]==2.60.1" optuna==5.1.0   # hyperparameter searches (hpo/)
deactivate

echo "Finished anemoi install in ${VENV_DIR}/${VENV_NAME}"
