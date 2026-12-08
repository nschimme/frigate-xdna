VENV ?= /mnt/downloads/frigate-xdna-venvs/dev
PY ?= $(VENV)/bin/python
SRC := $(CURDIR)/src
UPSTREAM := $(CURDIR)/tests/upstream

.PHONY: build-hostpass test-unit test-contract test-integration test coverage build-native image test-image-offline test-hardware test-frigate-e2e

test-unit:
	PYTHONPATH=$(SRC):$(CURDIR) $(PY) -m unittest discover -s tests/unit -t . -v

test-contract:
	PYTHONPATH=$(SRC):$(UPSTREAM) $(PY) -m unittest discover -s tests/contract -t . -v

test-integration:
	PYTHONPATH=$(SRC):$(CURDIR) $(PY) -m unittest discover -s tests/integration -t . -v

test: test-unit test-contract test-integration

# Hardware-free coverage across all suites (CI gate). `coverage report`
# enforces the fail_under floor from pyproject.toml [tool.coverage.report].
coverage:
	rm -f .coverage coverage.xml
	PYTHONPATH=$(SRC):$(CURDIR) $(PY) -m coverage run -m unittest discover -s tests/unit -t .
	PYTHONPATH=$(SRC):$(UPSTREAM) $(PY) -m coverage run --append -m unittest discover -s tests/contract -t .
	PYTHONPATH=$(SRC):$(CURDIR) $(PY) -m coverage run --append -m unittest discover -s tests/integration -t .
	$(PY) -m coverage xml
	$(PY) -m coverage report

# Native worker build (public path only). Requires the vendored XRT root
# (packaging/vendor-input/xrt, staged by tools/prepare_vendor_input.py)
# and FlexMLRT headers; fails fast with the CMake guard otherwise.
XRT_ROOT ?=
FLEXMLRT_DIR ?=

build-native:
	@if [ -z "$(XRT_ROOT)" ]; then \
	  echo "build-native: set XRT_ROOT to the vendored XRT root" >&2; exit 3; \
	fi
	cmake -S $(CURDIR)/native -B $(CURDIR)/build/native \
	  -DXRT_ROOT="$(XRT_ROOT)" \
	  $(if $(FLEXMLRT_DIR),-DFLEXMLRT_INCLUDE_DIR="$(FLEXMLRT_DIR)/include" -DFLEXMLRT_LIB="$(FLEXMLRT_DIR)/lib/libflexmlrt.so") \
	  -DCMAKE_BUILD_TYPE=Release
	cmake --build $(CURDIR)/build/native -j4

image:
	@echo "not yet implemented (Task 03/05: appliance image)" >&2; exit 3

test-image-offline:
	@echo "not yet implemented (Task 03: compiler appliance gate)" >&2; exit 3

test-hardware:
	@echo "refusing: hardware tests are explicit opt-in with device ownership (Task 04+)" >&2; exit 8

test-frigate-e2e:
	@echo "not yet implemented (Task 05: full Frigate gate)" >&2; exit 3

# Prebuilt XDNA1 host-pass library, shipped next to the module (package-data)
# so the worker never needs gcc or a writable build directory at runtime.
build-hostpass:
	PYTHONPATH=$(SRC) $(PY) -c "from frigate_xdna.backends.xdna1 import hostpass; hostpass.build('$(SRC)/frigate_xdna/backends/xdna1/libhostpass.so')"
