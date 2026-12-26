#!/usr/bin/env bash
# GPUmesh v2.1 cluster launcher (Linux / Git Bash on Windows).
# Starts CoordinatorMain (HTTP/SSE + mTLS NodeControl), an mTLS artifact server,
# and N enrolled gpumesh-worker-daemon workers until Ctrl+C.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [ -d "/c/msys64/ucrt64/bin" ]; then
  export PATH="/c/msys64/ucrt64/bin:$PATH"
fi

IS_WINDOWS=0
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) IS_WINDOWS=1 ;;
esac

EXE_SUFFIX=""
[ "$IS_WINDOWS" = "1" ] && EXE_SUFFIX=".exe"

MODE="mock"
WORKERS=4
HTTP_PORT=8080
MTLS_PORT=8443
ARTIFACT_PORT=8444
TOTAL_LAYERS=4
ARTIFACT_ROOT=""
BUILD_DIR="$REPO_ROOT/compute-engine/build"
CLASSES_DIR="$REPO_ROOT/backend/gpumesh-server/target/local-classes"
MOCK_WORKER="$BUILD_DIR/gpumesh_mock_worker$EXE_SUFFIX"
DAEMON_EXE="$BUILD_DIR/gpumesh-worker-daemon$EXE_SUFFIX"
PYTHON_BIN="$(command -v python3 || command -v python || true)"

usage() {
  cat <<'EOF'
Usage: run_v2_cluster.sh --artifact-root PATH [options]

Starts CoordinatorMain + mTLS artifact_server.py + enrolled worker daemons.

Required:
  --artifact-root PATH   Directory served by artifact_server.py (contains <model>/...)
Options:
  --workers N            Number of daemon workers to enroll (default: 4)
  --http-port N          Coordinator HTTP/SSE port (default: 8080)
  --mtls-port N          Coordinator mTLS NodeControl port (default: 8443)
  --artifact-port N      Artifact HTTPS port (default: 8444)
  --total-layers N       Coordinator mock pipeline layers (default: 4)
  --mode MODE            Coordinator mode: mock (default) or llama
  --mock-worker PATH     gpumesh_mock_worker executable
  --daemon PATH          gpumesh-worker-daemon executable
  --build-dir PATH       C++ build directory (default: compute-engine/build)
  --classes-dir PATH     Compiled Java classes (default: backend/gpumesh-server/target/local-classes)
  -h, --help             Show this help

Press Ctrl+C to stop the whole cluster. Logs are kept in the printed run directory.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --artifact-root) ARTIFACT_ROOT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --http-port) HTTP_PORT="$2"; shift 2 ;;
    --mtls-port) MTLS_PORT="$2"; shift 2 ;;
    --artifact-port) ARTIFACT_PORT="$2"; shift 2 ;;
    --total-layers) TOTAL_LAYERS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --mock-worker) MOCK_WORKER="$2"; shift 2 ;;
    --daemon) DAEMON_EXE="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; MOCK_WORKER="$BUILD_DIR/gpumesh_mock_worker$EXE_SUFFIX"; DAEMON_EXE="$BUILD_DIR/gpumesh-worker-daemon$EXE_SUFFIX"; shift 2 ;;
    --classes-dir) CLASSES_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

[ -n "$ARTIFACT_ROOT" ] || { echo "error: --artifact-root is required" >&2; usage; exit 2; }
[ -d "$ARTIFACT_ROOT" ] || { echo "error: artifact root not found: $ARTIFACT_ROOT" >&2; exit 2; }
[ -n "$PYTHON_BIN" ] || { echo "error: python3/python not found" >&2; exit 2; }
[ -f "$CLASSES_DIR/com/gpumesh/CoordinatorMain.class" ] || { echo "error: Java classes missing: $CLASSES_DIR (compile backend/gpumesh-server first)" >&2; exit 2; }
[ -x "$DAEMON_EXE" ] || { echo "error: daemon executable not found: $DAEMON_EXE" >&2; exit 2; }
[ -x "$MOCK_WORKER" ] || { echo "error: mock worker executable not found: $MOCK_WORKER" >&2; exit 2; }

RUN_DIR="${GPUMESH_RUN_DIR:-${TMPDIR:-/tmp}/gpumesh_cluster_$$}"
SOCK_DIR="${TMPDIR:-/tmp}/gmv2_$$"
mkdir -p "$RUN_DIR" "$SOCK_DIR"
if [ "$IS_WINDOWS" = "1" ]; then
  SOCK_DIR_WIN="$(cygpath -m "$SOCK_DIR")"
else
  SOCK_DIR_WIN="$SOCK_DIR"
fi

BASE_URL="http://127.0.0.1:$HTTP_PORT"
PIDS=()
IDENTITY_DIRS=()
NODE_IDS=()

stop_pid() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 0
  if [ "$IS_WINDOWS" = "1" ]; then
    MSYS2_ARG_CONV_EXCL='*' taskkill /F /T /PID "$pid" >/dev/null 2>&1 || kill "$pid" 2>/dev/null || true
  else
    kill "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  local rc=$?
  trap - INT TERM EXIT
  echo
  echo "[cluster] stopping workers and servers..."
  for pid in $(printf '%s\n' "${PIDS[@]:-}" | tac); do
    [ -n "$pid" ] && stop_pid "$pid"
  done
  if [ "$rc" = "0" ] || [ "$rc" = "130" ]; then
    rm -rf "$SOCK_DIR"
  fi
  echo "[cluster] stopped. Logs: $RUN_DIR"
  exit "$rc"
}
trap cleanup INT TERM EXIT

json_field() {
  "$PYTHON_BIN" -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "$1"
}

wait_http() {
  local deadline=$((SECONDS + 30))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if curl -fsS --max-time 1 "$BASE_URL/api/v1/cluster/status" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
      echo "error: CoordinatorMain exited early; log:" >&2
      tail -n 20 "$RUN_DIR/coordinator.log" >&2 || true
      exit 1
    fi
    sleep 0.25
  done
  echo "error: CoordinatorMain did not become ready" >&2
  exit 1
}

echo "[cluster] starting CoordinatorMain ($MODE mode, http=$HTTP_PORT, mtls=$MTLS_PORT)"
COORD_ARGS=(
  java -cp "$CLASSES_DIR" com.gpumesh.CoordinatorMain
  --host 127.0.0.1 --port "$HTTP_PORT" --mode "$MODE"
  --workers 4 --total-layers "$TOTAL_LAYERS"
  --mtls-port "$MTLS_PORT"
)
if [ "$MODE" = "mock" ]; then
  COORD_ARGS+=(--mock-worker "$MOCK_WORKER")
fi
"${COORD_ARGS[@]}" >"$RUN_DIR/coordinator.log" 2>&1 &
COORD_PID=$!
PIDS+=("$COORD_PID")
wait_http
echo "[cluster] CoordinatorMain ready at $BASE_URL"

for i in $(seq 1 "$WORKERS"); do
  TOKEN_JSON="$(curl -fsS --max-time 5 -X POST "$BASE_URL/api/v1/nodes/enrollment-tokens" \
    -H 'Content-Type: application/json' -d '{"createdBy":"run_v2_cluster"}')"
  TOKEN="$(printf '%s' "$TOKEN_JSON" | json_field token)"
  CA_PIN="$(printf '%s' "$TOKEN_JSON" | json_field caFingerprintSha256)"
  ID_DIR="$RUN_DIR/identity_$i"
  IDENTITY_DIRS+=("$ID_DIR")
  ENROLL_OUT="$("$DAEMON_EXE" enroll \
    --coordinator "127.0.0.1:$HTTP_PORT" \
    --token "$TOKEN" --ca-pin "$CA_PIN" \
    --node-name "cluster-node-$i" --platform "v2-cluster-script" \
    --identity-dir "$ID_DIR")"
  NODE_ID="$(printf '%s\n' "$ENROLL_OUT" | sed -n 's/.*Enrolled node: *//p' | head -n 1 | tr -d '\r')"
  [ -n "$NODE_ID" ] || { echo "error: failed to parse enrolled node id for worker $i: $ENROLL_OUT" >&2; exit 1; }
  NODE_IDS+=("$NODE_ID")
  "$DAEMON_EXE" run \
    --socket-path "$SOCK_DIR_WIN/d$i.sock" \
    --worker-exe "$MOCK_WORKER" \
    --identity-dir "$ID_DIR" \
    --coordinator-mtls "127.0.0.1:$MTLS_PORT" \
    --ca-pin "$CA_PIN" \
    --node-name "$NODE_ID" >"$RUN_DIR/daemon_$i.log" 2>&1 &
  PIDS+=("$!")
  echo "[cluster] enrolled cluster-node-$i -> $NODE_ID"
done

# Mint a self-signed serverAuth certificate for the artifact HTTPS endpoint.
# Client certificates are verified against the Coordinator cluster CA.
ART_CRT="$RUN_DIR/artifact_server.crt.pem"
ART_KEY="$RUN_DIR/artifact_server.key.pem"
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout "$ART_KEY" -out "$ART_CRT" -days 1 -subj "/CN=127.0.0.1" \
  -addext "subjectAltName=IP:127.0.0.1" \
  -addext "extendedKeyUsage=serverAuth" \
  -addext "keyUsage=digitalSignature" >/dev/null 2>&1
ART_CA="${IDENTITY_DIRS[0]}/ca.crt.pem"
"$PYTHON_BIN" "$REPO_ROOT/infrastructure/scripts/artifact_server.py" \
  --root "$ARTIFACT_ROOT" --host 127.0.0.1 --port "$ARTIFACT_PORT" --quiet \
  --tls-cert "$ART_CRT" --tls-key "$ART_KEY" --tls-ca "$ART_CA" \
  --require-spiffe-prefix "spiffe://gpumesh/gpumesh-local/node/" \
  >"$RUN_DIR/artifact.log" 2>&1 &
PIDS+=("$!")
sleep 0.5

echo "[cluster] artifact mTLS server: https://127.0.0.1:$ARTIFACT_PORT"
echo "[cluster] workers: $WORKERS  log dir: $RUN_DIR"
echo "[cluster] press Ctrl+C to stop"
while kill -0 "$COORD_PID" 2>/dev/null; do
  sleep 1
done
echo "[cluster] CoordinatorMain exited unexpectedly; log:" >&2
tail -n 20 "$RUN_DIR/coordinator.log" >&2 || true
exit 1
