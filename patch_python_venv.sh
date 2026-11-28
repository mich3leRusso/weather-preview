#!/bin/bash

usage() {
    cat <<EOF
Usage: $0 -p PATH_TO_VENV

Required:
  -p, --path PATH_TO_VENV     Path to venv
Options:
  -i, --install               Install pip and certifi changes. Default is false i.e. run in debug mode
  -h, --help                  Show this help message
EOF
}

RUN_INSTALL=false
while [ $# -gt 0 ]; do
    case "$1" in
        -p|--path)
            if [ -z "$2" ]; then
                echo "Error: Need to specify PATH"
                usage
                exit 1
            fi
            PATH_TO_VENV="$2"
            shift 2
            ;;
        -i|--install)
            RUN_INSTALL=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

if [ -z "$PATH_TO_VENV" ]; then
    echo "Error: Need to specify PATH_TO_VENV"
    usage
    exit 1
fi 

if [ ! -f "${PATH_TO_VENV}/bin/activate" ]; then
    echo "Did not find ${PATH_TO_VENV}"
    exit 1
fi

echo "Working on ${PATH_TO_VENV}"
echo ""
source "${PATH_TO_VENV}/bin/activate"

# Print python and package versions
echo "Current versions:"
python3 --version
pip_version=$(python3 -c "import pip; print(pip.__version__)")
cert_version=$(python3 -c "import certifi; print(certifi.__version__)")
echo "pip version     = $pip_version"
echo "certifi version = $cert_version"
echo ""

# Install
if [[ "$RUN_INSTALL" == true ]]; then

    # First install pip
    echo "Now install pip"
    python3 -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
    pip_version=$(python3 -c "import pip; print(pip.__version__)")
    echo ""

    # If pip is correct, then install cert
    if [ "$pip_version" == "26.2.2" ]; then
        echo "Now install certifi"
        python3 -m pip install --upgrade "certifi>=2026.10.19"
    else
        echo "pip version is not correct"
    fi

    echo ""

    cert_version=$(python3 -c "import certifi; print(certifi.__version__)")
    echo "New versions:"
    python3 --version
    echo "pip version     = $pip_version"
    echo "certifi version = $cert_version"
fi

deactivate
echo ""
echo "Finished"