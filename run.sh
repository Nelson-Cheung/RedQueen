#!/bin/bash
# ./run.sh drop <ifname> <dport>
# ./run.sh ebpf <ifname> <dport>
# ./run.sh lkm  <ifname> <dport>
# drop: drop the port, no inference.
# ebpf: bpf_infer is the MLP inside the XDP programs.
# lkm:  bpf_infer is the kfunc; the model is whatever model/ compiled.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

usage() {
	echo "usage: $0 drop <ifname> <dport>" >&2
	echo "       $0 ebpf <ifname> <dport>" >&2
	echo "       $0 lkm  <ifname> <dport>" >&2
	echo "example: $0 drop eth1 3000" >&2
	echo "         $0 ebpf eth1 3000" >&2
	echo "         $0 lkm  eth1 3000" >&2
}

if [[ $# -ne 3 ]]; then
	usage
	exit 1
fi

mode="$1"
ifname="$2"
port="$3"

if [[ "$mode" != drop && "$mode" != ebpf && "$mode" != lkm ]]; then
	usage
	exit 1
fi
if [[ ! "$port" =~ ^[1-9][0-9]*$ ]] || [[ "$port" -gt 65535 ]]; then
	echo "bad port $port" >&2
	usage
	exit 1
fi

if [[ "$mode" == drop ]]; then
	make -C "$ROOT/xdp" drop
	exec sudo "$ROOT/build/xdp_drop" "$ifname" "$port"
fi

if [[ "$mode" == ebpf ]]; then
	make -C "$ROOT/xdp"
	exec sudo "$ROOT/build/xdp" "$ifname" "$port"
fi

make -C "$ROOT/kmod"
make -C "$ROOT/xdp" lkm

loaded=0
cleanup() {
	local i
	[[ "$loaded" -eq 1 ]] || return 0
	for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
		if sudo rmmod bpf_infer 2>/dev/null; then
			loaded=0
			return 0
		fi
		sleep 0.05
	done
	sudo rmmod bpf_infer || true
	loaded=0
}
trap cleanup EXIT

sudo rmmod bpf_infer 2>/dev/null || true
sudo insmod "$ROOT/build/kmod/bpf_infer.ko"
loaded=1
sudo "$ROOT/build/xdp_lkm" "$ifname" "$port"
