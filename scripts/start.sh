#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

echo "=========================================================="
echo " Starting InferenceGate Platform (Apple Silicon Metal GPU)"
echo "=========================================================="

# 1. Start MLX Local Inference Service
echo "[1/3] Launching MLX Metal GPU Engine (Port 8081)..."
python3 -m uvicorn inference.mlx_provider.server:app --host 127.0.0.1 --port 8081 --app-dir "$DIR" > /tmp/inferencegate_mlx.log 2>&1 &
echo $! > /tmp/inferencegate_mlx.pid

# 2. Start ML Router Service
echo "[2/3] Launching ML Router Service (Port 8082)..."
python3 -m uvicorn ml.router_service:app --host 127.0.0.1 --port 8082 --app-dir "$DIR" > /tmp/inferencegate_router.log 2>&1 &
echo $! > /tmp/inferencegate_router.pid

# 3. Build & Start Go Gateway
echo "[3/3] Launching Go API Gateway & Dashboard (Port 8080)..."
export PORT=8080
export INFERENCE_BACKEND_URL=http://127.0.0.1:8081
export ML_ROUTER_URL=http://127.0.0.1:8082

if [ ! -f "$DIR/gateway/bin/gateway" ]; then
    /Users/jayadityashah/.gemini/antigravity/scratch/tools/go/bin/go build -o "$DIR/gateway/bin/gateway" "$DIR/gateway/cmd/server/main.go"
fi

"$DIR/gateway/bin/gateway" > /tmp/inferencegate_gateway.log 2>&1 &
echo $! > /tmp/inferencegate_gateway.pid

sleep 2
echo "----------------------------------------------------------"
echo " All services running successfully!"
echo " Web Dashboard:        http://localhost:8080"
echo " OpenAI Chat Endpoint: http://localhost:8080/v1/chat/completions"
echo " Prometheus Metrics:   http://localhost:8080/metrics"
echo " Route Preview API:    http://localhost:8080/api/v1/route/preview"
echo " Stop all services:    bash scripts/stop.sh"
echo "=========================================================="
