SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := test

PROTO_DIR := proto
PROTO_FILES := $(PROTO_DIR)/chatguard/v1/inference.proto
PY_STUB_OUT := gen/python
MYPY_TARGETS := ml $(if $(wildcard benchmarks/*.py benchmarks/*/*.py),benchmarks)
FUZZ_TARGETS := FuzzNormalizeIdempotent:./internal/deobfuscator FuzzFind:./internal/profanity FuzzParseChannel:./internal/policy
FUZZ_TIME ?= 60s
EXE := $(if $(filter Windows_NT,$(OS)),.exe,)
DEOBF_BIN := var/bin/deobf$(EXE)
SLOW_TESTS ?= slow and not gpu

.PHONY: setup doctor proto test-go test-ml test-ml-slow test test-integration lint fuzz perf data train-baseline train-bert calibrate serve-ml run bench-quality bench-load plots up

setup:
	uv sync
	go mod download
	git config core.hooksPath .githooks

doctor:
	@fail() { echo "doctor: $$1" >&2; exit 1; }; \
	command -v go >/dev/null || fail "go not found in PATH (install Go, version from go.mod)"; \
	command -v gcc >/dev/null || fail "gcc not found in PATH; go test -race needs MinGW gcc on Windows or build-essential on Linux"; \
	cgo=$$(go env CGO_ENABLED); \
	[ "$$cgo" = "1" ] || fail "go env CGO_ENABLED=$$cgo, expected 1 (set CGO_ENABLED=1; -race needs cgo)"; \
	command -v uv >/dev/null || fail "uv not found in PATH (https://docs.astral.sh/uv/)"; \
	uv python find 3.12 >/dev/null 2>&1 || fail "Python 3.12 not available to uv; run 'uv python install 3.12'"; \
	go tool buf --version >/dev/null 2>&1 || fail "buf does not build via 'go tool buf'; run 'go mod download' and check free disk space"; \
	echo "go:    $$(go version)"; \
	echo "gcc:   $$(gcc --version | head -n1)"; \
	echo "cgo:   CGO_ENABLED=$$cgo"; \
	echo "uv:    $$(uv --version)"; \
	echo "py:    $$(uv python find 3.12)"; \
	echo "buf:   $$(go tool buf --version)"; \
	echo "doctor: ok"

proto:
	go tool buf lint
	go tool buf generate
	mkdir -p $(PY_STUB_OUT)
	uv run python -m grpc_tools.protoc -I$(PROTO_DIR) \
		--python_out=$(PY_STUB_OUT) --pyi_out=$(PY_STUB_OUT) --grpc_python_out=$(PY_STUB_OUT) \
		$(PROTO_FILES)

test-go:
	go test -race -count=1 ./...

test-ml:
	uv run pytest -q -m "not slow and not gpu"

# Training smoke tests. local_model ones need var/; CI deselects them through SLOW_TESTS.
test-ml-slow:
	uv run pytest -q -m "$(SLOW_TESTS)"

test: test-go test-ml

lint:
	@unformatted=$$(gofmt -l $$(git ls-files '*.go' ':!gen/**')); \
	if [ -n "$$unformatted" ]; then echo "gofmt needed:" >&2; echo "$$unformatted" >&2; exit 1; fi
	go vet ./...
	go tool golangci-lint run ./...
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy --strict $(MYPY_TARGETS)

fuzz:
	@for target in $(FUZZ_TARGETS); do \
		go test -run '^$$' -fuzz "^$${target%%:*}\$$" -fuzztime $(FUZZ_TIME) "$${target#*:}"; \
	done

# Training text goes through the same normalizer binary the service links.
data:
	go build -o $(DEOBF_BIN) ./cmd/deobf
	uv run python -m ml.data --deobf $(DEOBF_BIN)

# Training sees train and val only; the second step is the one place the test split is read.
train-baseline:
	uv run python -m ml.train.baseline --c-grid 4 8 16
	uv run python -m ml.eval.baseline_report

# Export refuses a graph that differs from torch; the report is the one step that reads test.
train-bert:
	uv run python -m ml.train.bert
	uv run python -m ml.train.export_onnx
	uv run python -m ml.eval.baseline_report --models-dir var/models/rubert-tiny2 --report ml/reports/rubert_tiny2.json

# Thresholds come from val only; the Go test re-checks the policy invariants on the rewritten file.
calibrate:
	uv run python -m ml.eval.calibrate
	go test -count=1 -run '^TestRepoConfig$$' ./internal/policy

serve-ml:
	uv run python -m ml.server

# Without -race: the budgets are for production builds.
perf:
	go test -tags perf -run '^TestPerf$$' -count=1 -v ./internal/deobfuscator ./internal/profanity ./internal/window

run:
	go run ./cmd/chatguard -config configs/policy.yaml

# Both bench targets refuse a dirty tree or uncalibrated thresholds. Each adds its
# sections to the report of the current commit in benchmarks/results.
bench-quality:
	go build -o $(DEOBF_BIN) ./cmd/deobf
	uv run python -m benchmarks.bench_quality --deobf $(DEOBF_BIN)

# Starts ml.server and the service itself; ports 15051 and 18080 must be free.
bench-load:
	go build -o $(DEOBF_BIN) ./cmd/deobf
	go build -o var/bin/loadgen$(EXE) ./cmd/loadgen
	go build -o var/bin/chatguard$(EXE) ./cmd/chatguard
	uv run python -m benchmarks.load

plots:
	uv run python -m benchmarks.plots

up:
	docker compose -f deploy/docker-compose.yml up --build

# Starts `uv run python -m ml.server` with the newest var/models/baseline run.
test-integration:
	go test -race -count=1 -tags integration -run '^TestIntegration' ./cmd/chatguard
