// SPDX-License-Identifier: GPL-2.0
/* Per-packet MLP on XDP. This tail-call chain is the eBPF bpf_infer.
 * Packets whose destination port matches nn_cfg.dport are inferred and dropped.
 * Every other packet is passed.
 *
 * Tail calls: xdp_mlp -> xdp_l0 -> xdp_l1 -> ... for each configured matrix.
 * xdp_lN always owns weight slot N. Unused slots are not entered.
 */
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>
#include "mlp.h"

#define ETH_P_IP 0x0800
#define IPPROTO_TCP 6
#define IPPROTO_UDP 17

struct nn_act {
	__s32 cur[NN_MAX];
	__s32 nxt[NN_MAX];
	__u64 t0;
};

struct bpf_map_def SEC("maps") nn_cfg = {
	.type = BPF_MAP_TYPE_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(struct nn_cfg),
	.max_entries = 1,
};

struct bpf_map_def SEC("maps") nn_weights = {
	.type = BPF_MAP_TYPE_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(struct nn_weights),
	.max_entries = 1,
};

struct bpf_map_def SEC("maps") nn_act = {
	.type = BPF_MAP_TYPE_PERCPU_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(struct nn_act),
	.max_entries = 1,
};

struct bpf_map_def SEC("maps") nn_stats = {
	.type = BPF_MAP_TYPE_PERCPU_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(struct nn_stats),
	.max_entries = 1,
};

struct bpf_map_def SEC("maps") progs = {
	.type = BPF_MAP_TYPE_PROG_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(__u32),
	.max_entries = NN_MAX_LAYERS,
};

/* NN_FEAT fields, missing headers stay 0. The rest of cur[] stays 0.
 * pkt_len, ethertype, ip_proto, ip_len, ttl, sport, dport, tcp_flags
 */
static __always_inline void load_features(struct xdp_md *ctx, __s32 *x)
{
	void *data = (void *)(long)ctx->data;
	void *data_end = (void *)(long)ctx->data_end;
	__u32 len = (__u32)((__u64)data_end - (__u64)data);

#pragma clang loop unroll(full)
	for (int i = 0; i < NN_MAX; i++)
		x[i] = 0;

	x[0] = len > 0xffff ? 0xffff : (__s32)len;

	struct ethhdr *eth = data;
	if ((void *)(eth + 1) > data_end)
		return;

	x[1] = bpf_ntohs(eth->h_proto);
	if (eth->h_proto != bpf_htons(ETH_P_IP))
		return;

	struct iphdr *ip = (void *)(eth + 1);
	if ((void *)(ip + 1) > data_end)
		return;

	x[2] = ip->protocol;
	x[3] = bpf_ntohs(ip->tot_len);
	x[4] = ip->ttl;

	__u8 *l4 = (void *)(ip + 1);
	if (ip->protocol == IPPROTO_TCP) {
		if ((void *)(l4 + 14) > data_end)
			return;
		x[5] = ((__u16)l4[0] << 8) | l4[1];
		x[6] = ((__u16)l4[2] << 8) | l4[3];
		x[7] = l4[13];
	} else if (ip->protocol == IPPROTO_UDP) {
		if ((void *)(l4 + 4) > data_end)
			return;
		x[5] = ((__u16)l4[0] << 8) | l4[1];
		x[6] = ((__u16)l4[2] << 8) | l4[3];
	}
}

static __always_inline __u16 packet_dport(struct xdp_md *ctx)
{
	void *data = (void *)(long)ctx->data;
	void *data_end = (void *)(long)ctx->data_end;
	struct ethhdr *eth = data;
	struct iphdr *ip;
	__u8 *l4;

	if ((void *)(eth + 1) > data_end)
		return 0;
	if (eth->h_proto != bpf_htons(ETH_P_IP))
		return 0;
	ip = (void *)(eth + 1);
	if ((void *)(ip + 1) > data_end)
		return 0;
	l4 = (void *)(ip + 1);
	if (ip->protocol != IPPROTO_TCP && ip->protocol != IPPROTO_UDP)
		return 0;
	if ((void *)(l4 + 4) > data_end)
		return 0;
	return ((__u16)l4[2] << 8) | l4[3];
}

static __always_inline void finish(struct nn_act *a, __s32 y0, __s32 y1)
{
	__u32 key = 0;
	__u64 dt = bpf_ktime_get_ns() - a->t0;
	struct nn_stats *st = bpf_map_lookup_elem(&nn_stats, &key);

	if (!st)
		return;
	st->packets++;
	st->infer_ns += dt;
	if (dt > st->infer_ns_max)
		st->infer_ns_max = dt;
	if (y0 >= y1)
		st->class0++;
	else
		st->class1++;
}

/* DST/SRC are the ping-pong buffers. Even slots read cur and write nxt. */
#define DEFINE_LAYER(N, DST, SRC, NEXT_OK)                                    \
	SEC("xdp")                                                            \
	int xdp_l##N(struct xdp_md *ctx)                                      \
	{                                                                     \
		__u32 key = 0;                                                \
		struct nn_cfg *cfg = bpf_map_lookup_elem(&nn_cfg, &key);      \
		struct nn_weights *w = bpf_map_lookup_elem(&nn_weights, &key);\
		struct nn_act *a = bpf_map_lookup_elem(&nn_act, &key);        \
		__s32 relu_mask;                                              \
		__s32 y0, y1;                                                 \
                                                                              \
		if (!cfg || !w || !a)                                         \
			return XDP_DROP;                                      \
		relu_mask = -(__s32)(cfg->layers[N].relu & 1);                \
		NN_TILE(a->DST, a->SRC, w->w, (N) * NN_MAX * NN_MAX,          \
			relu_mask);                                           \
		y0 = a->DST[0];                                               \
		y1 = a->DST[1];                                               \
		if ((__u32)(N) + 1 >= cfg->nlayers) {                         \
			finish(a, y0, y1);                                    \
			return XDP_DROP;                                      \
		}                                                             \
		if (NEXT_OK)                                                  \
			bpf_tail_call(ctx, &progs, (N) + 1);                  \
		return XDP_DROP;                                              \
	}

DEFINE_LAYER(0, nxt, cur, 1)
DEFINE_LAYER(1, cur, nxt, 1)
DEFINE_LAYER(2, nxt, cur, 1)
DEFINE_LAYER(3, cur, nxt, 1)
DEFINE_LAYER(4, nxt, cur, 1)
DEFINE_LAYER(5, cur, nxt, 1)
DEFINE_LAYER(6, nxt, cur, 1)
DEFINE_LAYER(7, cur, nxt, 0)

SEC("xdp")
int xdp_mlp(struct xdp_md *ctx)
{
	__u32 key = 0;
	struct nn_cfg *cfg = bpf_map_lookup_elem(&nn_cfg, &key);
	struct nn_act *a;
	__u16 dport = packet_dport(ctx);

	if (!cfg || !dport || dport != cfg->dport)
		return XDP_PASS;
	a = bpf_map_lookup_elem(&nn_act, &key);
	if (!a)
		return XDP_DROP;

	load_features(ctx, a->cur);
	a->t0 = bpf_ktime_get_ns();
	bpf_tail_call(ctx, &progs, 0);
	return XDP_DROP;
}

char __license[] SEC("license") = "GPL";
