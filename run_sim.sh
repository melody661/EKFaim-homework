#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
sim=${SIM_DIR:-"$root/simulator"}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  echo "用法：$0 [s1_public ... s6_public]，默认运行全部公开场景。"
  echo "可通过 SIM_DIR 指定仿真器根目录。"
  exit 0
fi
if [[ ! -f "$sim/eval/run_exam.py" ]]; then
  echo '请将 SIM_DIR 指向已编译的仿真器 exam 分支根目录。' >&2
  exit 1
fi
if pgrep -x daedalus >/dev/null || pgrep -f '(^|/)rm_auto_aim_bevy( |$)' >/dev/null; then
  echo '有程序正在使用仿真共享内存，请先结束上一轮。' >&2
  exit 1
fi
"$root/build.sh"
export RUST_LOG=info
if (( $# == 0 )); then set -- s1_public s2_public s3_public s4_public s5_public s6_public; fi
cd "$sim"
exec python3 -u eval/run_exam.py --scenarios "$@" \
  --autoaim-cmd "$root/build/rm_auto_aim_bevy" --autoaim-cwd "$root"
