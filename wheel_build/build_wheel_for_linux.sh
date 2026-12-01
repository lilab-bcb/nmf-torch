#!/bin/bash
set -e -u -x

python_tags=(cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314 cp315-cp315)
wheel_dir=$(mktemp -d)

for python_tag in "${python_tags[@]}"; do
    "/opt/python/$python_tag/bin/python" -m pip wheel /src/ --no-deps -w "$wheel_dir"
done

for wheel in "$wheel_dir"/*.whl; do
    auditwheel repair "$wheel" --plat "$PLAT" -w /wheelhouse/
done
