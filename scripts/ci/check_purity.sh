#!/usr/bin/env bash
# Check dependency purity, facade isolation, and layer direction for Nexar workspace crates.
#
#   scripts/ci/check_purity.sh [--include-facade]
#
# Checks:
#   1. No forbidden C/crypto/build crates in normal or build dependency graphs.
#   2. `nexar-core` does not depend on async runtimes.
#   3. Layer direction is strictly acyclic and downward across all workspace crates.
#   4. `nexar-rdma` and `nexar-nccl` default builds stay pure-Rust (no bindgen/cmake/C crypto).
#   5. With `--include-facade`, `nexar --features full` stays pure and
#      `nexar --no-default-features --features fleet` excludes cluster/RDMA/NCCL crates.

set -euo pipefail

TMP_ERR=""
cleanup() {
    if [[ -n "$TMP_ERR" ]]; then
        rm -f "$TMP_ERR"
    fi
}
trap cleanup EXIT

INCLUDE_FACADE=0
for arg in "$@"; do
    case "$arg" in
        --include-facade) INCLUDE_FACADE=1 ;;
        *)
            echo "error: unknown argument '$arg'" >&2
            echo "usage: check_purity.sh [--include-facade]" >&2
            exit 2
            ;;
    esac
done

CRATES=(
    nexar-core
    nexar-transport
    nexar-session
    nexar-cluster
    nexar-rdma
    nexar-nccl
    nexar-sim
)

FORBIDDEN_DEPS=(
    ring
    aws-lc-sys
    aws-lc-fips-sys
    aws-lc-rs
    zstd-sys
    openssl
    openssl-sys
    cmake
    bindgen
    serde_json
)

FLEET_FORBIDDEN_DEPS=(
    nexar-cluster
    nexar-rdma
    nexar-nccl
    sonic-rs
    postcard
    rkyv
    lz4_flex
    ruzstd
    signal-hook-registry
)

FLEET_FORBIDDEN_TOKIO_FEATURES=(
    full
    process
    signal
    io-std
    rt-multi-thread
)

ASYNC_RUNTIMES=(
    tokio
    async-std
    smol
)

FAILED=0

check_tree_absent() {
    local pkg="$1"
    local edges="$2"
    local label="$3"
    local extra_flags="$4"
    shift 4
    local banned=("$@")

    local -a flag_arr=()
    if [[ -n "$extra_flags" ]]; then
        read -r -a flag_arr <<< "$extra_flags"
    fi

    local tree
    tree=$(cargo tree -p "$pkg" "${flag_arr[@]}" -e "$edges" --prefix none --format "{p}")

    for dep in "${banned[@]}"; do
        if grep -E "^${dep} v" <<< "$tree" >/dev/null; then
            echo "FAIL [$label] ($edges): forbidden dependency '$dep' found" >&2
            FAILED=1
        fi
    done
}

check_cc_purity() {
    local pkg="$1"
    local label="$2"
    local extra_flags="${3:-}"

    local -a flag_arr=()
    if [[ -n "$extra_flags" ]]; then
        read -r -a flag_arr <<< "$extra_flags"
    fi

    # cc is always forbidden in normal dependencies.
    local normal_tree
    normal_tree=$(cargo tree -p "$pkg" "${flag_arr[@]}" -e normal --prefix none --format "{p}")
    if grep -E "^cc v" <<< "$normal_tree" >/dev/null; then
        echo "FAIL [$label] (normal): forbidden dependency 'cc' found" >&2
        FAILED=1
        return
    fi

    # In build dependencies, cc is only allowed as a direct build-dep of blake3 with `pure`.
    local cc_tree cc_rc=0
    TMP_ERR=$(mktemp)
    cc_tree=$(cargo tree -p "$pkg" "${flag_arr[@]}" -e normal,build -i cc --depth 1 --prefix none --format "{p}" 2>"$TMP_ERR") || cc_rc=$?
    if [[ "$cc_rc" -ne 0 ]]; then
        if grep -E "did not match any packages" "$TMP_ERR" >/dev/null; then
            rm -f "$TMP_ERR"
            TMP_ERR=""
            return
        fi
        cat "$TMP_ERR" >&2
        rm -f "$TMP_ERR"
        TMP_ERR=""
        FAILED=1
        return
    fi
    rm -f "$TMP_ERR"
    TMP_ERR=""
    if [[ -z "$cc_tree" ]]; then
        return
    fi

    local parents
    parents=$(grep -vE "^cc v" <<< "$cc_tree" | grep -vE "^$" || true)
    local bad_parent=0
    while IFS= read -r line; do
        if [[ -n "$line" ]] && ! grep -E "^blake3 v" <<< "$line" >/dev/null; then
            echo "FAIL [$label] (build): forbidden 'cc' pulled in by '$line'" >&2
            FAILED=1
            bad_parent=1
        fi
    done <<< "$parents"

    if [[ "$bad_parent" -eq 0 ]] && [[ -n "$parents" ]]; then
        local blake3_features
        blake3_features=$(cargo tree -p "$pkg" "${flag_arr[@]}" -e normal,build -i blake3 --depth 0 --prefix none --format "{f}")
        if [[ -z "$blake3_features" ]]; then
            echo "FAIL [$label] (build): 'blake3' pulls in 'cc' but feature list is empty" >&2
            FAILED=1
        else
            local line
            while IFS= read -r line; do
                if [[ -n "$line" ]] && ! grep -E "(^|,| )pure(,| |$)" <<< "$line" >/dev/null; then
                    echo "FAIL [$label] (build): 'blake3' pulls in 'cc' without 'pure' feature (features: '$line')" >&2
                    FAILED=1
                fi
            done <<< "$blake3_features"
        fi
    fi
}

# 1. Forbidden C/crypto/build dependencies for default workspace crates.
for pkg in "${CRATES[@]}"; do
    check_tree_absent "$pkg" "normal,build" "$pkg" "" "${FORBIDDEN_DEPS[@]}"
    check_cc_purity "$pkg" "$pkg" ""
done

# 2. Facade purity and fleet profile isolation checks.
CHECKED_LABELS=("${CRATES[@]}")
if [[ "$INCLUDE_FACADE" -eq 1 ]]; then
    check_tree_absent "nexar" "normal,build" "nexar[full]" "--features full" "${FORBIDDEN_DEPS[@]}"
    check_cc_purity "nexar" "nexar[full]" "--features full"
    check_tree_absent "nexar" "normal,build" "nexar[fleet]" "--no-default-features --features fleet" "${FORBIDDEN_DEPS[@]}"
    check_tree_absent "nexar" "normal,build" "nexar[fleet]" "--no-default-features --features fleet" "${FLEET_FORBIDDEN_DEPS[@]}"
    check_cc_purity "nexar" "nexar[fleet]" "--no-default-features --features fleet"
    tokio_features=$(cargo tree -p nexar --no-default-features --features fleet -e normal -i tokio --depth 0 --prefix none --format "{f}")
    if [[ -n "$tokio_features" ]]; then
        for feat in "${FLEET_FORBIDDEN_TOKIO_FEATURES[@]}"; do
            if grep -E "(^|,| )${feat}(,| |$)" <<< "$tokio_features" >/dev/null; then
                echo "FAIL [nexar[fleet]] (normal): forbidden tokio feature '$feat' enabled (features: '$tokio_features')" >&2
                FAILED=1
            fi
        done
    fi
    CHECKED_LABELS+=("nexar[full]" "nexar[fleet]")
fi

# 3. nexar-core must stay runtime-free.
check_tree_absent "nexar-core" "normal,build" "nexar-core" "" "${ASYNC_RUNTIMES[@]}"

# 4. Layer direction checks.
check_tree_absent "nexar-core" "normal,build" "nexar-core" "" nexar-transport nexar-session nexar-cluster nexar-rdma nexar-nccl nexar-sim nexar
check_tree_absent "nexar-transport" "normal,build" "nexar-transport" "" nexar-session nexar-cluster nexar-rdma nexar-nccl nexar-sim nexar
check_tree_absent "nexar-session" "normal,build" "nexar-session" "" nexar-cluster nexar-rdma nexar-nccl nexar-sim nexar
check_tree_absent "nexar-cluster" "normal,build" "nexar-cluster" "" nexar-rdma nexar-nccl nexar-sim nexar
check_tree_absent "nexar-rdma" "normal,build" "nexar-rdma" "" nexar-nccl nexar-sim nexar
check_tree_absent "nexar-nccl" "normal,build" "nexar-nccl" "" nexar-sim nexar

if [[ "$FAILED" -ne 0 ]]; then
    echo "Purity check failed." >&2
    exit 1
fi

echo "Purity check passed for: ${CHECKED_LABELS[*]}"
