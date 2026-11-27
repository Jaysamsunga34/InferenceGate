#!/usr/bin/env bash

echo "Stopping InferenceGate services..."

for pidfile in /tmp/inferencegate_gateway.pid /tmp/inferencegate_router.pid /tmp/inferencegate_mlx.pid; do
    if [ -f "$pidfile" ]; then
        PID=$(cat "$pidfile")
        if kill -0 "$PID" 2>/dev/null; then
            kill "$PID" 2>/dev/null || true
            echo "Killed process $PID ($pidfile)"
        fi
        rm -f "$pidfile"
    fi
done

# Fallback kill by port
pkill -f "inference.mlx_provider.server:app" 2>/dev/null || true
pkill -f "ml.router_service:app" 2>/dev/null || true
pkill -f "gateway/bin/gateway" 2>/dev/null || true

echo "All InferenceGate services stopped."
