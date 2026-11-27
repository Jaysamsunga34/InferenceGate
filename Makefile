.PHONY: all build build-gateway train run-mlx run-router run-gateway run-all stop-all test test-go test-py benchmark clean

GO ?= /Users/jayadityashah/.gemini/antigravity/scratch/tools/go/bin/go
PYTHON ?= python3

all: build

build-gateway:
	@echo "Building Go API Gateway..."
	@mkdir -p gateway/bin
	@cd gateway && $(GO) build -o ./bin/gateway ./cmd/server/main.go
	@echo "Gateway binary built at gateway/bin/gateway"

build: build-gateway

train:
	@echo "Training task classifier, quality predictor, and latency predictor..."
	@$(PYTHON) ml/datasets/benchmark_collector.py
	@$(PYTHON) ml/classifiers/task_classifier.py
	@$(PYTHON) ml/quality_predictor/quality_trainer.py
	@$(PYTHON) ml/latency_predictor/latency_trainer.py
	@echo "All ML model artifacts saved to ml/artifacts/"

benchmark:
	@echo "Executing benchmark suite (Experiments 1-9)..."
	@$(PYTHON) benchmarks/run_experiments.py

test-go:
	@echo "Running Go unit tests..."
	@cd gateway && $(GO) test -v ./tests/...

test-py:
	@echo "Running Python test suite..."
	@$(PYTHON) -m pytest tests/ -v

test: test-go test-py

run-mlx:
	@echo "Starting MLX local inference engine (Port 8081)..."
	@$(PYTHON) -m uvicorn inference.mlx_provider.server:app --host 127.0.0.1 --port 8081

run-router:
	@echo "Starting ML router service (Port 8082)..."
	@$(PYTHON) -m uvicorn ml.router_service:app --host 127.0.0.1 --port 8082

run-gateway: build-gateway
	@echo "Starting Go API gateway (Port 8080)..."
	@./gateway/bin/gateway

run-all:
	@bash scripts/start.sh

stop-all:
	@bash scripts/stop.sh

clean:
	@rm -rf gateway/bin .gocache .gopath
	@echo "Cleaned build artifacts."
