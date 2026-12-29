#!/usr/bin/env bash
# GPUmesh worker container entrypoint.
#
# First start: enroll with GPUMESH_JOIN_TOKEN + GPUMESH_CA_PIN, then save the
# identity (node.key.pem, node.crt.pem, ca.crt.pem) in the identity volume.
# Later starts: skip enrollment and reuse the saved identity over mTLS.
set -euo pipefail

IDENTITY_DIR="${GPUMESH_IDENTITY_DIR:-/data/identity}"
SOCKET_PATH="${GPUMESH_SOCKET_PATH:-/run/gpumesh/worker.sock}"
WORKER_EXE="${GPUMESH_WORKER_EXE:-/usr/local/bin/gpumesh_mock_worker}"
COORDINATOR_HOST="${GPUMESH_COORDINATOR_HOST:-}"
HTTP_PORT="${GPUMESH_HTTP_PORT:-8080}"
USE_GRPC="${GPUMESH_USE_GRPC:-false}"
if [ "${USE_GRPC}" = "true" ]; then
  ENROLL_PORT="${GPUMESH_ENROLLMENT_PORT:-9444}"
  MTLS_PORT="${GPUMESH_MTLS_PORT:-9443}"
else
  ENROLL_PORT="${HTTP_PORT}"
  MTLS_PORT="${GPUMESH_MTLS_PORT:-8443}"
fi
NODE_NAME="${GPUMESH_NODE_NAME:-$(hostname)}"
PLATFORM="${GPUMESH_PLATFORM:-linux-docker}"
NODE_ID_FILE="${IDENTITY_DIR}/node_id"
CA_PIN_FILE="${IDENTITY_DIR}/ca_pin"

if [ -z "${COORDINATOR_HOST}" ]; then
  echo "[entrypoint] GPUMESH_COORDINATOR_HOST is required (Coordinator IP or DNS name)." >&2
  exit 2
fi

mkdir -p "${IDENTITY_DIR}" "$(dirname "${SOCKET_PATH}")"
chmod 0700 "${IDENTITY_DIR}" 2>/dev/null || true

CA_PIN="${GPUMESH_CA_PIN:-}"
if [ -z "${CA_PIN}" ] && [ -f "${CA_PIN_FILE}" ]; then
  CA_PIN="$(tr -d '\r\n' < "${CA_PIN_FILE}")"
fi

if [ ! -f "${IDENTITY_DIR}/node.crt.pem" ] \
    || [ ! -f "${IDENTITY_DIR}/node.key.pem" ] \
    || [ ! -f "${IDENTITY_DIR}/ca.crt.pem" ]; then
  if [ -z "${GPUMESH_JOIN_TOKEN:-}" ] || [ -z "${CA_PIN}" ]; then
    echo "[entrypoint] No node identity in ${IDENTITY_DIR}." >&2
    echo "[entrypoint] Set GPUMESH_JOIN_TOKEN and GPUMESH_CA_PIN for the first start." >&2
    exit 2
  fi
  if [ "${USE_GRPC}" = "true" ]; then
    echo "[entrypoint] Enrolling node '${NODE_NAME}' via TLS gRPC ${COORDINATOR_HOST}:${ENROLL_PORT}"
    ENROLL_OUT="$(gpumesh-worker-daemon enroll --grpc \
      --coordinator "${COORDINATOR_HOST}:${ENROLL_PORT}" \
      --token "${GPUMESH_JOIN_TOKEN}" \
      --ca-pin "${CA_PIN}" \
      --node-name "${NODE_NAME}" \
      --platform "${PLATFORM}" \
      --identity-dir "${IDENTITY_DIR}")"
  else
    echo "[entrypoint] Enrolling node '${NODE_NAME}' with http://${COORDINATOR_HOST}:${ENROLL_PORT}"
    ENROLL_OUT="$(gpumesh-worker-daemon enroll \
      --coordinator "${COORDINATOR_HOST}:${ENROLL_PORT}" \
      --token "${GPUMESH_JOIN_TOKEN}" \
      --ca-pin "${CA_PIN}" \
      --node-name "${NODE_NAME}" \
      --platform "${PLATFORM}" \
      --identity-dir "${IDENTITY_DIR}")"
  fi
  echo "${ENROLL_OUT}"
  NODE_ID="$(printf '%s\n' "${ENROLL_OUT}" | sed -n 's/^Enrolled node: *//p' | head -n 1 | tr -d '\r')"
  if [ -z "${NODE_ID}" ]; then
    echo "[entrypoint] Enrollment succeeded but the node id was not found in the output." >&2
    exit 3
  fi
  printf '%s\n' "${NODE_ID}" > "${NODE_ID_FILE}"
  printf '%s\n' "${CA_PIN}" > "${CA_PIN_FILE}"
fi

NODE_ID=""
if [ -f "${NODE_ID_FILE}" ]; then
  NODE_ID="$(tr -d '\r\n' < "${NODE_ID_FILE}")"
fi
if [ -z "${NODE_ID}" ]; then
  NODE_ID="${NODE_NAME}"
fi
if [ -z "${CA_PIN}" ]; then
  echo "[entrypoint] CA pin is missing; set GPUMESH_CA_PIN or re-enroll the node." >&2
  exit 2
fi

if [ "${USE_GRPC}" = "true" ]; then
  echo "[entrypoint] Starting daemon node=${NODE_ID} grpc-mtls=${COORDINATOR_HOST}:${MTLS_PORT}"
  exec gpumesh-worker-daemon run \
    --socket-path "${SOCKET_PATH}" \
    --worker-exe "${WORKER_EXE}" \
    --identity-dir "${IDENTITY_DIR}" \
    --coordinator-grpc "${COORDINATOR_HOST}:${MTLS_PORT}" \
    --ca-pin "${CA_PIN}" \
    --node-name "${NODE_ID}"
else
  echo "[entrypoint] Starting daemon node=${NODE_ID} mtls=${COORDINATOR_HOST}:${MTLS_PORT}"
  exec gpumesh-worker-daemon run \
    --socket-path "${SOCKET_PATH}" \
    --worker-exe "${WORKER_EXE}" \
    --identity-dir "${IDENTITY_DIR}" \
    --coordinator-mtls "${COORDINATOR_HOST}:${MTLS_PORT}" \
    --ca-pin "${CA_PIN}" \
    --node-name "${NODE_ID}"
fi
