#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Starting NeuroRoute Backend (FastAPI on :8000)..."
(cd "$ROOT_DIR/backend" && uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload) &
BACK_PID=$!

echo "Starting NeuroRoute Frontend (Vite on :5173)..."
(cd "$ROOT_DIR/frontend" && npm run dev) &
FRONT_PID=$!

trap 'kill $BACK_PID $FRONT_PID 2>/dev/null || true' EXIT INT TERM

echo ""
echo "NeuroRoute is running:"
echo "  Frontend Observatory : http://localhost:5173"
echo "  Backend API & Docs   : http://localhost:8000/docs"
echo ""
wait
