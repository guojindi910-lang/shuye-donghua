#!/bin/sh
# 找一个装齐了 opencv、numpy、Pillow 的 Python 来跑 shuye.py。用法：sh run.sh 命令 参数…
D=$(cd "$(dirname "$0")" && pwd)
L="$HOME/.venvs/shuye-donghua/libs"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
try() {
  [ -n "$1" ] && command -v "$1" >/dev/null 2>&1 || return 1
  "$1" -c 'import cv2,numpy,PIL' >/dev/null 2>&1 && return 0
  [ -d "$L" ] && PYTHONPATH="$L${PYTHONPATH:+:$PYTHONPATH}" "$1" -c 'import cv2,numpy,PIL' >/dev/null 2>&1 && { PYTHONPATH="$L${PYTHONPATH:+:$PYTHONPATH}"; export PYTHONPATH; return 0; }
  return 1
}
for P in "$SHUYE_PY" "$HOME/.venvs/shuye-donghua/bin/python" python3 python; do
  if try "$P"; then if nice -n 8 true 2>/dev/null && [ -z "$(nice -n 8 true 2>&1)" ]; then exec nice -n 8 "$P" "$D/shuye.py" "$@"; else exec "$P" "$D/shuye.py" "$@"; fi; fi
done
cat >&2 <<'T'
没找到能用的 Python（要有 opencv、numpy、Pillow）。装一次就行，约 100 MB，从 PyPI 下载，装之前先问用户：
  python3 -m venv ~/.venvs/shuye-donghua
  ~/.venvs/shuye-donghua/bin/pip install opencv-python-headless numpy pillow pypdf
还要有 ffmpeg（Mac：brew install ffmpeg）。
T
exit 3
