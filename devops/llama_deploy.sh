#!/bin/bash

set -euo pipefail


SRC_DIR=~/opencode/kv-cache-qwen/llama.cpp-kv-qwen/llama.cpp/build-vulkan/
DST_DIR=~/llama.cpp-kvlive/

# fail-fast: the rm -rf below deletes files a RUNNING service from the deploy
# tree has mapped/open - that can crash or corrupt it mid-flight (and a
# restart during the copy would mix old and new trees). refuse to run while
# any process's executable lives inside DST_DIR. /proc/*/exe is the reliable
# source (the command line need not contain the path); "(deleted)" suffixes
# from a previous deploy still match, which is exactly the danger case.
running=()
for exepath in /proc/[0-9]*/exe; do
    tgt="$(readlink "$exepath" 2>/dev/null)" || continue
    case "$tgt" in
        "$DST_DIR"*)
            pid="${exepath#/proc/}"; pid="${pid%%/*}"
            running+=("pid ${pid}: ${tgt}")
            ;;
    esac
done
if [ "${#running[@]}" -gt 0 ]; then
    echo "refusing to deploy: running service(s) from ${DST_DIR}:" >&2
    printf '  %s\n' "${running[@]}" >&2
    echo "stop them first, then re-run llama_deploy.sh." >&2
    exit 1
fi

rm -rf "${DST_DIR}/build-vulkan/" # retain dir: kvcache
mkdir -p "${DST_DIR}"
cp -r "${SRC_DIR}" "${DST_DIR}"

cd "${DST_DIR}" && find .

echo "Deployed to: ${DST_DIR}"