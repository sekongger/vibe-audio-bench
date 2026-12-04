#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BUILD_TARGET="${1:-all}"

EXTRA_NO_PROXY="mirrors.zju.edu.cn,mirrors.tuna.tsinghua.edu.cn,pypi.tuna.tsinghua.edu.cn,registry.npmmirror.com,npmmirror.com,cdn.npmmirror.com"
EFFECTIVE_NO_PROXY="${no_proxy:+${no_proxy},}${EXTRA_NO_PROXY}"

PROXY_ARGS=()
for var in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; do
  if [[ -n "${!var:-}" ]]; then
    PROXY_ARGS+=(--build-arg "${var}=${!var}")
  fi
done
PROXY_ARGS+=(--build-arg "no_proxy=${EFFECTIVE_NO_PROXY}" --build-arg "NO_PROXY=${EFFECTIVE_NO_PROXY}")
if [[ -n "${APT_MIRROR:-http://mirrors.zju.edu.cn/ubuntu}" ]]; then
  PROXY_ARGS+=(--build-arg "APT_MIRROR=${APT_MIRROR:-http://mirrors.zju.edu.cn/ubuntu}")
fi
if [[ -n "${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" ]]; then
  PROXY_ARGS+=(--build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}")
fi
if [[ -n "${NPM_REGISTRY:-https://registry.npmmirror.com}" ]]; then
  PROXY_ARGS+=(--build-arg "NPM_REGISTRY=${NPM_REGISTRY:-https://registry.npmmirror.com}")
fi
if [[ -n "${PLAYWRIGHT_DOWNLOAD_HOST:-https://npmmirror.com/mirrors/playwright}" ]]; then
  PROXY_ARGS+=(--build-arg "PLAYWRIGHT_DOWNLOAD_HOST=${PLAYWRIGHT_DOWNLOAD_HOST:-https://npmmirror.com/mirrors/playwright}")
fi

build_sandbox() {
  echo "[build_images] Building av-code-bench-sandbox:latest ..."
  docker build \
    --pull=false \
    --network=host \
    "${PROXY_ARGS[@]}" \
    -f docker/Dockerfile.sandbox \
    -t av-code-bench-sandbox:latest \
    .
}

build_verifier() {
  mkdir -p cache/models/faster-whisper
  echo "[build_images] Building av-code-bench-verifier:latest ..."
  docker build \
    --pull=false \
    --network=host \
    "${PROXY_ARGS[@]}" \
    -f docker/Dockerfile.verifier \
    -t av-code-bench-verifier:latest \
    .
}

case "$BUILD_TARGET" in
  sandbox)
    build_sandbox
    ;;
  verifier)
    build_verifier
    ;;
  all)
    build_sandbox
    build_verifier
    ;;
  *)
    echo "Usage: $0 [sandbox|verifier|all]" >&2
    exit 1
    ;;
esac

echo "[build_images] Done."
