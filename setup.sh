#!/bin/bash
# Local toolchain for model/: Python 3.11 and Apache TVM.
# Kernel headers, gcc, and pahole are expected from the system.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
TOOLS="$ROOT/.tools"
PY_PREFIX="$TOOLS/python"
UV="$TOOLS/uv/uv"
PY="$PY_PREFIX/bin/python3"

mkdir -p "$TOOLS"

if ! command -v gcc >/dev/null || ! command -v make >/dev/null; then
	echo "gcc and make are required" >&2
	exit 1
fi
if ! command -v pahole >/dev/null; then
	echo "pahole is required to emit module BTF for kfuncs" >&2
	exit 1
fi

KDIR="/lib/modules/$(uname -r)/build"
if [[ ! -d "$KDIR" ]]; then
	echo "kernel build tree not found: $KDIR" >&2
	exit 1
fi

if [[ ! -x "$UV" ]]; then
	echo "installing uv"
	curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS/uv" sh
fi

if [[ ! -x "$PY" ]]; then
	echo "installing CPython 3.11 into $PY_PREFIX"
	"$UV" python install 3.11
	PYBIN="$("$UV" python find 3.11)"
	"$UV" venv --python "$PYBIN" "$PY_PREFIX"
fi

echo "installing apache-tvm and numpy"
"$UV" pip install --python "$PY" 'apache-tvm' numpy

"$PY" - <<'PY'
import tvm
print("tvm", tvm.__version__)
PY

echo
echo "Python: $PY"
echo "KDIR:   $KDIR"
if [[ -e /sys/kernel/btf/vmlinux ]]; then
	echo "BTF:    /sys/kernel/btf/vmlinux (make -C model will link it into \$KDIR if needed)"
elif readelf -S "$KDIR/vmlinux" 2>/dev/null | grep -q '\.BTF'; then
	echo "BTF:    $KDIR/vmlinux already has .BTF"
else
	echo "BTF:    this kernel has no /sys/kernel/btf/vmlinux and $KDIR/vmlinux has no .BTF section."
	echo "        kfunc registration needs CONFIG_DEBUG_INFO_BTF=y. The module still builds;"
	echo "        make prints the reason if it cannot attach BTF."
fi
echo "next:   make -C $ROOT/model"
