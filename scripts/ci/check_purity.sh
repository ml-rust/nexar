#!/usr/bin/env bash
# Check dependency purity and layer direction for Nexar workspace crates.
#
#   scripts/ci/check_purity.sh [--include-facade]
#
# Checks:
#   1. No forbidden C/crypto/build crates in normal or build dependency graphs.
#   2. `nexar-core` does not depend on async runtimes.
#   3. Layer direction is strictly acyclic and downward.

set -euo pipefail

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
    nexar-sim
)
if [[ "$INCLUDE_FACADE" -eq 1 ]]; then
    CRATES+=(nexar)
fi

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
    shift 2
    local banned=("$@")

    local tree
    tree=$(cargo tree -p "$pkg" -e "$edges" --prefix none --format "{p}")

    for dep in "${banned[@]}"; do
        if printf '%s\n' "$tree" | grep -Eq "^${dep} v"; then
            echo "FAIL [$pkg] ($edges): forbidden dependency '$dep' found" >&2
            FAILED=1
        fi
    done
}

check_cc_purity() {
    local pkg="$1"

    # cc is always forbidden in normal dependencies.
    local normal_tree
    normal_tree=$(cargo tree -p "$pkg" -e normal --prefix none --format "{p}")
    if printf '%s\n' "$normal_tree" | grep -Eq "^cc v"; then
        echo "FAIL [$pkg] (normal): forbidden dependency 'cc' found" >&2
        FAILED=1
        return
    fi

    # In build dependencies, cc is only allowed as a direct build-dep of blake3 with `pure`.
    local cc_tree cc_err cc_rc=0
    cc_err=$(mktemp)
    cc_tree=$(cargo tree -p "$pkg" -e normal,build -i cc --depth 1 --prefix none --format "{p}" 2>"$cc_err") || cc_rc=$?
    if [[ "$cc_rc" -ne 0 ]]; then
        if grep -q "did not match any packages" "$cc_err"; then
            rm -f "$cc_err"
            return
        fi
        cat "$cc_err" >&2
        rm -f "$cc_err"
        FAILED=1
        return
    fi
    rm -f "$cc_err"
    if [[ -z "$cc_tree" ]]; then
        return
    fi

    local parents
    parents=$(printf '%s\n' "$cc_tree" | grep -vE "^cc v" | grep -vE "^$" || true)
    local bad_parent=0
    while IFS= read -r line; do
        if [[ -n "$line" ]] && ! printf '%s\n' "$line" | grep -Eq "^blake3 v"; then
            echo "FAIL [$pkg] (build): forbidden 'cc' pulled in by '$line'" >&2
            FAILED=1
            bad_parent=1
        fi
    done <<< "$parents"

    if [[ "$bad_parent" -eq 0 ]] && [[ -n "$parents" ]]; then
        local blake3_features
        blake3_features=$(cargo tree -p "$pkg" -e normal,build -i blake3 --depth 0 --prefix none --format "{f}")
        if [[ -z "$blake3_features" ]]; then
            echo "FAIL [$pkg] (build): 'blake3' pulls in 'cc' but feature list is empty" >&2
            FAILED=1
        else
            local line
            while IFS= read -r line; do
                if [[ -n "$line" ]] && ! printf '%s\n' "$line" | grep -Eq "(^|,| )pure(,| |$)"; then
                    echo "FAIL [$pkg] (build): 'blake3' pulls in 'cc' without 'pure' feature (features: '$line')" >&2
                    FAILED=1
                fi
            done <<< "$blake3_features"
        fi
    fi
}

# 1. Forbidden C/crypto/build dependencies.
for pkg in "${CRATES[@]}"; do
    check_tree_absent "$pkg" "normal,build" "${FORBIDDEN_DEPS[@]}"
    check_cc_purity "$pkg"
done

# 2. nexar-core must stay runtime-free.
check_tree_absent "nexar-core" "normal,build" "${ASYNC_RUNTIMES[@]}"

# 3. Layer direction checks.
check_tree_absent "nexar-core" "normal,build" nexar-transport nexar-session nexar-cluster nexar-sim nexar
check_tree_absent "nexar-transport" "normal,build" nexar-session nexar-cluster nexar-sim nexar
check_tree_absent "nexar-session" "normal,build" nexar-cluster nexar-sim nexar
check_tree_absent "nexar-cluster" "normal,build" nexar-sim nexar

if [[ "$FAILED" -ne 0 ]]; then
    echo "Purity check failed." >&2
    exit 1
fi

echo "Purity check passed for: ${CRATES[*]}"
