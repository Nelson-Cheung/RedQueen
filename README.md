# NN-eBPF

XDP drops TCP and UDP packets to one destination port and runs them through `bpf_infer`. Other packets are passed.

```sh
./run.sh drop eth1 3000
./run.sh ebpf eth1 3000
./run.sh lkm  eth1 3000
```

`drop` only drops that port, with no inference. `pps` there is the baseline drop rate. `ebpf` implements `bpf_infer` as the fixed-point MLP inside the XDP programs (`8,32,32,2`, Q16.16, seed 1). `lkm` loads `kmod/`, whose only kfunc is `bpf_infer`, and an XDP program that calls it. The network behind that kfunc is `model/model.py`.

Eight header fields are the input (length, ethertype, protocol, IP length, TTL, ports, TCP flags). Missing fields are 0. Class 0 means the first logit is greater than or equal to the second.

Ctrl-C detaches. Driver mode, then generic mode. An existing XDP program is left in place. `pps` counts packets to that port. `avg_ns` is the inference time for those packets.

## Test

Start one of the three commands above on the XDP host. From this host, SSH to the traffic generator and send UDP at the same port:

```sh
python3 client.py --client 21.130.209.230 --client-port 36000 \
    --server 21.130.209.150 --server-port 3000 \
    --workers 128 --conns 8
```

Steady rates on that path, 64-byte frames to UDP port 3000. `ebpf` is the fixed-point `8-32-32-2` network. `lkm` is now the same shape in float. The `lkm` row below was measured with the previous `8-32-16-4-2` network.

| mode | pps | per packet |
| --- | --- | --- |
| drop | 14.6 Mpps | — |
| lkm | 11.8 Mpps | 1.40 µs |
| ebpf | 7.8 Mpps | 3.60 µs |

## Layout

`xdp/` handles the port and the drop. `kmod/` publishes `bpf_infer`. `model/` is the only part that changes when the LKM network changes. `setup.sh` installs a local Python 3.11 and Apache TVM. `make test` checks the generated C against NumPy.

Module BTF is generated from `$(KDIR)/vmlinux`. If that file is missing, `kmod` copies a BTF vmlinux into the kernel build tree first.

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
