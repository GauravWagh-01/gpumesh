#!/usr/bin/env bash
# Configure Linux ufw firewall rules for GPUmesh (ARCHITECTURE_v2.1.md §19.2).
set -euo pipefail

ROLE="all"
SUBNET="192.168.1.0/24"
ACTION="apply"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: configure_firewall.sh [OPTIONS]

Configure ufw inbound TCP firewall rules for GPUmesh (§19.2).

Options:
  --role <coordinator|node|all>   Target host role (default: all)
  --subnet <cidr>                 Allowed source subnet CIDR (default: 192.168.1.0/24)
  --action <apply|remove>         Apply or remove rules (default: apply)
  --dry-run                       Print ufw commands without modifying the firewall
  -h, --help                      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --role)
            [[ $# -ge 2 ]] || { echo "error: --role requires an argument" >&2; exit 2; }
            ROLE="$2"
            shift 2
            ;;
        --subnet)
            [[ $# -ge 2 ]] || { echo "error: --subnet requires an argument" >&2; exit 2; }
            SUBNET="$2"
            shift 2
            ;;
        --action)
            [[ $# -ge 2 ]] || { echo "error: --action requires an argument" >&2; exit 2; }
            ACTION="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ROLE" in
    coordinator|node|all) ;;
    *)
        echo "error: invalid --role '$ROLE' (expected coordinator, node, or all)" >&2
        exit 2
        ;;
esac

case "$ACTION" in
    apply|remove) ;;
    *)
        echo "error: invalid --action '$ACTION' (expected apply or remove)" >&2
        exit 2
        ;;
esac

if [[ -z "$SUBNET" ]]; then
    echo "error: --subnet must not be empty" >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! command -v ufw >/dev/null 2>&1; then
        echo "error: ufw command not found (pass --dry-run to preview commands)" >&2
        exit 1
    fi
    if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
        echo "error: root privileges are required to modify ufw rules (run with sudo or pass --dry-run)" >&2
        exit 1
    fi
fi

RULES=()
if [[ "$ROLE" == "coordinator" || "$ROLE" == "all" ]]; then
    RULES+=(
        "8443|GPUmesh Coordinator REST"
        "8444|GPUmesh Artifact Server"
        "9443|GPUmesh Control gRPC"
        "9444|GPUmesh Enrollment"
    )
fi
if [[ "$ROLE" == "node" || "$ROLE" == "all" ]]; then
    RULES+=(
        "50100:50199|GPUmesh Data Plane"
    )
fi

run_ufw() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] ufw'
        for arg in "$@"; do
            printf ' %q' "$arg"
        done
        printf '\n'
    else
        ufw "$@"
    fi
}

for entry in "${RULES[@]}"; do
    port="${entry%%|*}"
    comment="${entry#*|}"
    if [[ "$ACTION" == "apply" ]]; then
        run_ufw allow from "$SUBNET" to any port "$port" proto tcp comment "$comment"
    else
        run_ufw delete allow from "$SUBNET" to any port "$port" proto tcp
    fi
done
