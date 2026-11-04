set -euxo pipefail

cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
make -C build -j
