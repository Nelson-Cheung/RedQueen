# NN-eBPF

Fixed-point MLP on XDP, random Q16.16 weights, every packet returns `XDP_PASS`.

`8,32,16,4,2` means `8 → 32 → ReLU → 16 → ReLU → 4 → ReLU → 2`. The first number is the input width. Hidden layers use ReLU. The last layer is linear. Default is `8,32,32,2`. Each width is 1..32, at most 8 layers.

Inputs are eight header fields (length, ethertype, protocol, IP length, TTL, ports, TCP flags). Missing fields are 0. `y0 >= y1` is class 0.

```sh
make
sudo ./build/xdp --verify 1 8,32,16,4,2
sudo ./build/xdp eth1 42 8,32,16,4,2
```

Arguments are interface, seed, layer list. `--verify` does not attach. Ctrl-C detaches. Driver mode, then generic mode. An existing XDP program is left in place.

`avg_ns` is inference time for that second, including tail calls. `pps` follows traffic on the interface.

Each layer runs as a fully unrolled 32×32 tile (`xdp_l0`..`xdp_l7`). Narrower layers are zero-padded, so they cost the same. Adding a layer adds one tile and one tail call.

## TVM module

`setup.sh` installs a local Python 3.11 and Apache TVM. Edit `model/model.py`, then `make -C model`. Generated C, objects, and `nn_infer.ko` go to `build/model/`. The XDP kfunc is `nn_infer`. `make test` checks that C against the NumPy network.

Module BTF is generated from `$(KDIR)/vmlinux`. If that file is missing, make copies `/sys/kernel/btf/vmlinux` (or the debug vmlinux) into the kernel build tree first. This kernel image has no BTF, so the module still builds and the kfunc is not published until `CONFIG_DEBUG_INFO_BTF` is enabled.

## Paper

This repository is the artifact for [Real-Time Intrusion Detection and Prevention with Neural Network in Kernel using eBPF](https://doi.org/10.1109/DSN58291.2024.00048) (DSN 2024).

```bibtex
@inproceedings{zhang2024nn-ebpf,
  author    = {Zhang, Junyu and Chen, Pengfei and He, Zilong and Chen, Hongyang and Li, Xiaoyun},
  title     = {Real-Time Intrusion Detection and Prevention with Neural Network in Kernel using {eBPF}},
  booktitle = {2024 54th Annual IEEE/IFIP International Conference on Dependable Systems and Networks (DSN)},
  year      = {2024},
  pages     = {416--428},
  address   = {Brisbane, Australia},
  publisher = {IEEE},
  doi       = {10.1109/DSN58291.2024.00048}
}
```
