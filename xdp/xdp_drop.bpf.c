// SPDX-License-Identifier: GPL-2.0
/* Drop TCP/UDP packets to one destination port. No inference. */
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>

#define ETH_P_IP 0x0800
#define IPPROTO_TCP 6
#define IPPROTO_UDP 17

struct bpf_map_def SEC("maps") drop_cfg = {
	.type = BPF_MAP_TYPE_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(__u32),
	.max_entries = 1,
};

struct bpf_map_def SEC("maps") drop_stats = {
	.type = BPF_MAP_TYPE_PERCPU_ARRAY,
	.key_size = sizeof(__u32),
	.value_size = sizeof(__u64),
	.max_entries = 1,
};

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

SEC("xdp")
int xdp_drop(struct xdp_md *ctx)
{
	__u32 key = 0;
	__u32 *port = bpf_map_lookup_elem(&drop_cfg, &key);
	__u64 *pkts;
	__u16 dport = packet_dport(ctx);

	if (!port || !dport || dport != *port)
		return XDP_PASS;
	pkts = bpf_map_lookup_elem(&drop_stats, &key);
	if (pkts)
		(*pkts)++;
	return XDP_DROP;
}

char __license[] SEC("license") = "GPL";
