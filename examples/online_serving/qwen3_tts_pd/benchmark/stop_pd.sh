#!/usr/bin/env bash
# Stop the Qwen3-TTS PD server started by this benchmark only.
#
# 默认只杀本 benchmark results/ 目录里 pid 文件对应的进程树，并且校验进程
# cwd/cmdline，避免误杀同机其他人的 vLLM 服务。不会全局 pkill vllm，也不会
# fuser -k bootstrap 端口。
#
# 用法:
#   bash stop_pd.sh
#   bash stop_pd.sh 8091
#
# 如确实要强制清理占用 API 端口的本仓库进程：FORCE_PORT_KILL=1 bash stop_pd.sh
# 如确实要清理 IPC/SHM 残段：CLEAN_IPC=1 bash stop_pd.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results}"
PORT="${1:-${PORT:-8091}}"
BOOTSTRAP_PORTS=(25201 25202 25203 25204 25205 25206)

find_repo_root() {
    local d="$SCRIPT_DIR"
    while [[ "$d" != "/" ]]; do
        if [[ -d "$d/vllm_omni" ]]; then
            echo "$d"
            return 0
        fi
        d="$(dirname "$d")"
    done
    return 1
}
VLLM_OMNI_DIR="${VLLM_OMNI_DIR:-$(find_repo_root 2>/dev/null || true)}"

read_proc_cwd() {
    readlink -f "/proc/$1/cwd" 2>/dev/null || true
}

read_proc_cmdline() {
    tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null || true
}

is_ours_pid() {
    local pid="$1"
    [[ -n "$pid" ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1

    local cwd cmd
    cwd="$(read_proc_cwd "$pid")"
    cmd="$(read_proc_cmdline "$pid")"

    # 最安全：由本脚本从仓库根目录启动的 vllm serve，cwd 应该是 VLLM_OMNI_DIR。
    if [[ -n "$VLLM_OMNI_DIR" && "$cwd" == "$VLLM_OMNI_DIR"* ]]; then
        return 0
    fi

    # 兼容极少数 cwd 丢失/变化的情况：只接受明确带本 benchmark 配置路径的命令。
    if [[ -n "$VLLM_OMNI_DIR" && "$cmd" == *"$VLLM_OMNI_DIR/vllm_omni/deploy/qwen3_tts_pd_"* ]]; then
        return 0
    fi

    return 1
}

kill_process_tree() {
    local root_pid="$1"
    [[ -z "$root_pid" ]] && return
    local pids_to_kill=() stack=("$root_pid")
    while (( ${#stack[@]} > 0 )); do
        local pid="${stack[-1]}"
        unset 'stack[-1]'
        pids_to_kill+=("$pid")
        local children
        children="$(pgrep -P "$pid" 2>/dev/null || true)"
        for c in $children; do
            stack+=("$c")
        done
    done
    local n=${#pids_to_kill[@]}
    for (( i=n-1; i>=0; i-- )); do
        kill "${pids_to_kill[i]}" 2>/dev/null || true
    done
    sleep 2
    for (( i=n-1; i>=0; i-- )); do
        kill -9 "${pids_to_kill[i]}" 2>/dev/null || true
    done
}

port_in_use() {
    local p="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn "( sport = :$p )" 2>/dev/null | grep -q ":$p"
    elif command -v lsof >/dev/null 2>&1; then
        lsof -iTCP:"$p" -sTCP:LISTEN -t >/dev/null 2>&1
    else
        fuser -n tcp "$p" >/dev/null 2>&1
    fi
}

echo "==> [stop] 清理当前 benchmark PD server (api_port=$PORT, results=$RESULTS_DIR)"

# 1) 只处理当前 results 目录里的 pid 文件；不再扫描 /tmp/server_*.pid。
shopt -s nullglob
for pf in "$RESULTS_DIR"/server_*.pid; do
    old_pid="$(cat "$pf" 2>/dev/null || true)"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
        if is_ours_pid "$old_pid"; then
            echo "    [stop] kill own pid=$old_pid (from $pf) + 子孙"
            kill_process_tree "$old_pid"
        else
            echo "    ⚠️  skip pid=$old_pid from $pf: not started from this repo; not killing"
        fi
    fi
    rm -f "$pf"
done
shopt -u nullglob

# 2) API 端口默认只检查不杀，避免误杀别人服务。需要时显式 FORCE_PORT_KILL=1。
port_pids="$(lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
for pid in $port_pids; do
    if is_ours_pid "$pid"; then
        if [[ "${FORCE_PORT_KILL:-0}" == "1" ]]; then
            echo "    [stop] FORCE_PORT_KILL=1 kill own listener pid=$pid on API port $PORT + 子孙"
            kill_process_tree "$pid"
        else
            echo "    ⚠️  own listener still on API port $PORT: pid=$pid; set FORCE_PORT_KILL=1 to kill by port"
        fi
    else
        echo "    ⚠️  API port $PORT occupied by unrelated pid=$pid; not killing"
    fi
done

# 3) 可选 IPC 清理。默认不删 /dev/shm，避免影响同用户其他任务。
if [[ "${CLEAN_IPC:-0}" == "1" ]]; then
    find /dev/shm -maxdepth 1 \
        \( -name 'psm_*' -o -name 'wnsm_*' -o -name 'vllm_omni*' \) \
        -user "$(whoami)" -delete 2>/dev/null || true
    find /tmp -maxdepth 1 -name 'zmq-*.sock' -user "$(whoami)" -delete 2>/dev/null || true
    find /tmp -maxdepth 2 -name '*.ipc' -user "$(whoami)" -delete 2>/dev/null || true
fi

sleep 1

busy=""
for p in "$PORT" "${BOOTSTRAP_PORTS[@]}"; do
    port_in_use "$p" && busy="$busy $p"
done
if [[ -z "$busy" ]]; then
    echo "    ✅ [stop] 相关端口均已释放: $PORT ${BOOTSTRAP_PORTS[*]}"
else
    echo "    ⚠️  仍有端口被占用:${busy}；为避免误杀，未执行全局 fuser/pkill"
fi

echo "==> [stop] done"
