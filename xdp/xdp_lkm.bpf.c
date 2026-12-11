// SPDX-License-Identifier: GPL-2.0
/* XDP calls bpf_infer. The model behind that kfunc is not visible here. */
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>

#include "bpf_infer.h"

#define ETH_P_IP 0x0800
#define IPPROTO_TCP 6
#define IPPROTO_UDP 17

struct nn_stats {
	__u64 packets;
	__u64 infer_ns;
	__u64 infer_ns_max;
	__u64 class0;
	__u64 class1;
	__u64 errors;
};

extern int bpf_infer(const struct bpf_infer_in *in) __ksym;

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(key_size, sizeof(__u32));
	__uint(value_size, sizeof(__u32));
	__uint(max_entries, 1);
} infer_cfg SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(key_size, sizeof(__u32));
	__uint(value_size, sizeof(struct nn_stats));
	__uint(max_entries, 1);
} nn_stats SEC(".maps");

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

static __always_inline void load_features(struct xdp_md *ctx, struct bpf_infer_in *in)
{
	void *data = (void *)(long)ctx->data;
	void *data_end = (void *)(long)ctx->data_end;
	struct ethhdr *eth = data;
	struct iphdr *ip = (void *)(eth + 1);
	__u8 *l4 = (void *)(ip + 1);
	__u32 len = (__u32)((__u64)data_end - (__u64)data);
	int i;

	for (i = 0; i < BPF_INFER_FEAT; i++)
		in->x[i] = 0;
	in->x[0] = len > 0xffff ? 0xffff : (__s32)len;
	if ((void *)(eth + 1) > data_end)
		return;
	in->x[1] = bpf_ntohs(eth->h_proto);
	if (eth->h_proto != bpf_htons(ETH_P_IP) || (void *)(ip + 1) > data_end)
		return;
	in->x[2] = ip->protocol;
	in->x[3] = bpf_ntohs(ip->tot_len);
	in->x[4] = ip->ttl;
	if (ip->protocol == IPPROTO_TCP && (void *)(l4 + 14) <= data_end) {
		in->x[5] = ((__u16)l4[0] << 8) | l4[1];
		in->x[6] = ((__u16)l4[2] << 8) | l4[3];
		in->x[7] = l4[13];
	} else if (ip->protocol == IPPROTO_UDP && (void *)(l4 + 4) <= data_end) {
		in->x[5] = ((__u16)l4[0] << 8) | l4[1];
		in->x[6] = ((__u16)l4[2] << 8) | l4[3];
	}
}

SEC("xdp")
int xdp_lkm(struct xdp_md *ctx)
{
	struct bpf_infer_in in = {};
	__u32 key = 0;
	__u32 *port = bpf_map_lookup_elem(&infer_cfg, &key);
	__u16 dport = packet_dport(ctx);
	__u64 t0, dt;
	int rc;

	if (!port || !dport || dport != *port)
		return XDP_PASS;

	load_features(ctx, &in);
	t0 = bpf_ktime_get_ns();
	rc = bpf_infer(&in);
	dt = bpf_ktime_get_ns() - t0;

	struct nn_stats *st = bpf_map_lookup_elem(&nn_stats, &key);
	if (st) {
		if (rc < 0) {
			st->errors++;
		} else {
			st->packets++;
			st->infer_ns += dt;
			if (dt > st->infer_ns_max)
				st->infer_ns_max = dt;
			if (rc == 0)
				st->class0++;
			else
				st->class1++;
		}
	}
	return XDP_DROP;
}

char __license[] SEC("license") = "GPL";
