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
