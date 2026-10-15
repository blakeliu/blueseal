#!/usr/bin/env bash
# ==============================================================================
# BlueSeal RK3588 RKNPU2 Real-time Dashboard Monitor
# Features:
#   - Real-time 3-Core NPU Load (%) with visual progress bars
#   - NPU Frequency (MHz) & Governor status
#   - Temperature (NPU / SoC)
#   - System Memory Allocation & Active Inference Processes
#   - Supports continuous dashboard, single-shot (--once), and auto-set-perf (--set-perf)
# ==============================================================================

INTERVAL="${1:-0.5}"
ONCE=false
SET_PERF=false

# ANSI Color Codes
C_RESET="\033[0m"
C_BOLD="\033[1m"
C_DIM="\033[2m"
C_CYAN="\033[1;36m"
C_BLUE="\033[1;34m"
C_GREEN="\033[1;32m"
C_YELLOW="\033[1;33m"
C_RED="\033[1;31m"
C_MAGENTA="\033[1;35m"
C_WHITE="\033[1;37m"
C_GRAY="\033[90m"

print_usage() {
    cat << EOF
${C_BOLD}用法:${C_RESET}
    $0 [刷新间隔(秒)] [选项]

${C_BOLD}选项:${C_RESET}
    0.5, 1.0, 2.0    刷新频率，默认 0.5 秒
    -1, --once       单次打印当前 NPU 状态并退出
    -p, --set-perf   一键将 NPU 及 CPU 锁定在 performance 最高性能模式 (需 sudo)
    -h, --help       显示帮助信息

${C_BOLD}示例:${C_RESET}
    sudo $0          # [推荐] 实时监控 3 核使用率、频率与温度
    sudo $0 1.0      # 每 1 秒刷新一次
    sudo $0 --once   # 抓取单次当前快照
    sudo $0 -p       # 一键定频至最高性能
EOF
}

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            print_usage
            exit 0
            ;;
        -1|--once)
            ONCE=true
            ;;
        -p|--set-perf)
            SET_PERF=true
            ;;
        *)
            if [[ "$arg" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
                INTERVAL="$arg"
            fi
            ;;
    esac
done

# Handler for --set-perf
if [ "$SET_PERF" = true ]; then
    echo -e "${C_CYAN}--> 正在锁定 RK3588 NPU 与 CPU 至 Performance 性能模式...${C_RESET}"
    if [ "$(id -u)" -ne 0 ]; then
        echo -e "${C_RED}[Error] 设置性能模式需要 root 权限，请使用 sudo $0 -p 运行！${C_RESET}"
        exit 1
    fi

    # Lock NPU
    if [ -f "/sys/class/devfreq/fdab0000.npu/governor" ]; then
        echo "performance" > /sys/class/devfreq/fdab0000.npu/governor
        echo -e "${C_GREEN}✓ NPU Governor 设为: performance${C_RESET}"
    fi

    # Lock CPU policies
    for p in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
        if [ -f "$p" ]; then
            echo "performance" > "$p"
        fi
    done
    echo -e "${C_GREEN}✓ CPU All Policies 设为: performance${C_RESET}"

    # Print status
    if [ -f "/sys/class/devfreq/fdab0000.npu/cur_freq" ]; then
        npu_cur=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq)
        echo -e "${C_CYAN}✓ 当前 NPU 频率已锁定至: $((npu_cur / 1000000)) MHz${C_RESET}"
    fi
    exit 0
fi

# Helper: Render ASCII Load Bar
render_bar() {
    local val="${1:-0}"
    local width=20
    if [ "$val" -gt 100 ]; then val=100; fi
    if [ "$val" -lt 0 ]; then val=0; fi

    local filled=$(( val * width / 100 ))
    local empty=$(( width - filled ))
    local bar=""
    for ((i=0; i<filled; i++)); do bar="${bar}█"; done
    for ((i=0; i<empty; i++)); do bar="${bar}░"; done

    local color="$C_GREEN"
    if [ "$val" -ge 80 ]; then
        color="$C_RED"
    elif [ "$val" -ge 40 ]; then
        color="$C_YELLOW"
    fi
    printf "${color}%s${C_RESET}" "[$bar]"
}

# Helper: Get Thermal
get_temp() {
    local temp="N/A"
    for tz in /sys/class/thermal/thermal_zone*; do
        if [ -f "$tz/type" ]; then
            local t_type
            t_type=$(cat "$tz/type" 2>/dev/null)
            if [[ "$t_type" == *"npu"* || "$t_type" == *"soc"* ]]; then
                local raw
                raw=$(cat "$tz/temp" 2>/dev/null)
                if [ -n "$raw" ] && [ "$raw" -gt 0 ]; then
                    temp=$(awk "BEGIN {printf \"%.1f°C\", $raw/1000}")
                    break
                fi
            fi
        fi
    done
    echo "$temp"
}

cleanup() {
    tput cnorm 2>/dev/null || true
    echo -e "\n${C_RESET}Exited NPU monitor."
    exit 0
}
trap cleanup SIGINT SIGTERM

if [ "$ONCE" = false ]; then
    tput civis 2>/dev/null || true
fi

while true; do
    # 1. Fetch NPU Load
    raw_load=""
    perm_warning=false
    npu_found=false

    if [ -f "/sys/kernel/debug/rknpu/load" ]; then
        npu_found=true
        if [ -r "/sys/kernel/debug/rknpu/load" ]; then
            raw_load=$(cat /sys/kernel/debug/rknpu/load 2>/dev/null)
        else
            perm_warning=true
        fi
    elif [ -f "/sys/class/devfreq/fdab0000.npu/load" ]; then
        npu_found=true
        raw_load=$(cat /sys/class/devfreq/fdab0000.npu/load 2>/dev/null)
    fi

    c0=0; c1=0; c2=0
    if [ -n "$raw_load" ]; then
        c0=$(echo "$raw_load" | grep -o 'Core0:[ ]*[0-9]*' | awk -F: '{print $2}' | tr -d ' ')
        c1=$(echo "$raw_load" | grep -o 'Core1:[ ]*[0-9]*' | awk -F: '{print $2}' | tr -d ' ')
        c2=$(echo "$raw_load" | grep -o 'Core2:[ ]*[0-9]*' | awk -F: '{print $2}' | tr -d ' ')
        c0=${c0:-0}
        c1=${c1:-0}
        c2=${c2:-0}
    fi

    # 2. Fetch Frequency & Governor
    freq_mhz="N/A"
    if [ -f "/sys/class/devfreq/fdab0000.npu/cur_freq" ]; then
        raw_freq=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq 2>/dev/null)
        if [ -n "$raw_freq" ]; then
            freq_mhz="$(( raw_freq / 1000000 )) MHz"
        fi
    fi

    governor="N/A"
    if [ -f "/sys/class/devfreq/fdab0000.npu/governor" ]; then
        governor=$(cat /sys/class/devfreq/fdab0000.npu/governor 2>/dev/null)
    fi

    # 3. Fetch Power State
    power_state="N/A"
    if [ -f "/sys/kernel/debug/rknpu/power" ]; then
        power_state=$(cat /sys/kernel/debug/rknpu/power 2>/dev/null | tr -d '\n')
    fi

    # 4. Thermal
    temp=$(get_temp)

    # 5. Active processes
    proc_info=$(ps -eo pid,pcpu,pmem,comm,args 2>/dev/null | grep -E "blueseal_detect|rknn|python.*predict" | grep -v grep | head -n 3)

    # 6. Memory status
    mem_info=$(LC_ALL=C free -m 2>/dev/null | awk '/Mem:/ {printf "%d / %d MB (%.1f%%)", $3, $2, $3*100/$2}')

    # Output screen
    if [ "$ONCE" = false ]; then
        printf "\033[H\033[J"
    fi

    echo -e "${C_CYAN}╔════════════════════════════════════════════════════════════════════╗${C_RESET}"
    echo -e "${C_CYAN}║${C_RESET}  ${C_BOLD}${C_WHITE}🚀 BlueSeal RK3588 RKNPU2 Real-Time Multi-Core Monitor${C_RESET}            ${C_CYAN}║${C_RESET}"
    echo -e "${C_CYAN}╠════════════════════════════════════════════════════════════════════╣${C_RESET}"
    printf "${C_CYAN}║${C_RESET}  %-14s: %-18s %-12s: %-16s ${C_CYAN}║${C_RESET}\n" "NPU Freq" "$freq_mhz" "Governor" "$governor"
    printf "${C_CYAN}║${C_RESET}  %-14s: %-18s %-12s: %-16s ${C_CYAN}║${C_RESET}\n" "Temperature" "$temp" "Power State" "$power_state"
    printf "${C_CYAN}║${C_RESET}  %-14s: %-48s ${C_CYAN}║${C_RESET}\n" "System Memory" "$mem_info"
    echo -e "${C_CYAN}╠════════════════════════════════════════════════════════════════════╣${C_RESET}"
    echo -e "${C_CYAN}║${C_RESET}  ${C_BOLD}NPU Physical Cores Utilization:${C_RESET}                                   ${C_CYAN}║${C_RESET}"

    if [ "$perm_warning" = true ]; then
        echo -e "${C_CYAN}║${C_RESET}    ${C_YELLOW}⚠ 权限不足无法读取 /sys/kernel/debug/rknpu/load${C_RESET}               ${C_CYAN}║${C_RESET}"
        echo -e "${C_CYAN}║${C_RESET}    ${C_YELLOW}  请使用 'sudo $0' 运行以完整监控 3 核实时负载！${C_RESET}          ${C_CYAN}║${C_RESET}"
    elif [ "$npu_found" = false ]; then
        echo -e "${C_CYAN}║${C_RESET}    ${C_DIM}未检测到 RKNN NPU 驱动节点（非 RK3588/RKNN 环境或未挂载）${C_RESET}      ${C_CYAN}║${C_RESET}"
    else
        bar0=$(render_bar "$c0")
        bar1=$(render_bar "$c1")
        bar2=$(render_bar "$c2")

        printf "${C_CYAN}║${C_RESET}    • Core 0: %s %3d%%                                    ${C_CYAN}║${C_RESET}\n" "$bar0" "$c0"
        printf "${C_CYAN}║${C_RESET}    • Core 1: %s %3d%%                                    ${C_CYAN}║${C_RESET}\n" "$bar1" "$c1"
        printf "${C_CYAN}║${C_RESET}    • Core 2: %s %3d%%                                    ${C_CYAN}║${C_RESET}\n" "$bar2" "$c2"
    fi
    echo -e "${C_CYAN}╠════════════════════════════════════════════════════════════════════╣${C_RESET}"

    if [ -n "$proc_info" ]; then
        echo -e "${C_CYAN}║${C_RESET}  ${C_BOLD}Active Inference Processes:${C_RESET}                                       ${C_CYAN}║${C_RESET}"
        while IFS= read -r line; do
            p_pid=$(echo "$line" | awk '{print $1}')
            p_cpu=$(echo "$line" | awk '{print $2}')
            p_cmd=$(echo "$line" | awk '{print $4}')
            printf "${C_CYAN}║${C_RESET}    PID: %-7s CPU: %-6s Bin: %-37s ${C_CYAN}║${C_RESET}\n" "$p_pid" "${p_cpu}%" "$p_cmd"
        done <<< "$proc_info"
    else
        echo -e "${C_CYAN}║${C_RESET}  ${C_DIM}No active YOLO inference process running (Idle)${C_RESET}                   ${C_CYAN}║${C_RESET}"
    fi

    echo -e "${C_CYAN}╚════════════════════════════════════════════════════════════════════╝${C_RESET}"
    if [ "$ONCE" = false ]; then
        echo -e "${C_GRAY}刷新周期: ${INTERVAL}s | 按 Ctrl+C 退出 | 提示: 运行 'sudo $0 -p' 锁定最高性能${C_RESET}"
        sleep "$INTERVAL"
    else
        break
    fi
done
