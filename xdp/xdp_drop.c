#define _GNU_SOURCE
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <linux/if_link.h>
#include <net/if.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t exiting;
static int ifindex;
static __u32 xdp_flags;

static void on_signal(int sig)
{
	(void)sig;
	exiting = 1;
}

static int obj_path(char *out, size_t sz)
{
	char exe[4096];
	ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
	char *slash;

	if (n < 0)
		return -1;
	exe[n] = 0;
	slash = strrchr(exe, '/');
	if (!slash)
		return -1;
	*slash = 0;
	return snprintf(out, sz, "%s/xdp_drop.bpf.o", exe) < (int)sz ? 0 : -1;
}

static int parse_port(const char *s, __u32 *port)
{
	char *end = NULL;
	unsigned long v;

	if (!s || !*s)
		return -1;
	v = strtoul(s, &end, 10);
	if (!end || *end || v == 0 || v > 65535)
		return -1;
	*port = (__u32)v;
	return 0;
}

static int attach_xdp(int prog_fd)
{
	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_DRV_MODE;
	if (!bpf_set_link_xdp_fd(ifindex, prog_fd, xdp_flags)) {
		printf("attached XDP driver mode\n");
		return 0;
	}
	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_SKB_MODE;
	if (!bpf_set_link_xdp_fd(ifindex, prog_fd, xdp_flags)) {
		printf("attached XDP generic (skb) mode\n");
		return 0;
	}
	fprintf(stderr, "attach failed: %s\n", strerror(errno));
	return -1;
}

static void detach_xdp(void)
{
	__u32 flags = xdp_flags & ~XDP_FLAGS_UPDATE_IF_NOEXIST;

	if (bpf_set_link_xdp_fd(ifindex, -1, flags) != 0)
		fprintf(stderr, "detach failed: %s\n", strerror(errno));
	else
		printf("detached\n");
}

static int read_pkts(int fd, unsigned long long *out)
{
	int ncpus = libbpf_num_possible_cpus();
	unsigned long long *vals;
	__u32 key = 0;
	int i;

	if (ncpus < 0)
		return -1;
	vals = calloc((size_t)ncpus, sizeof(*vals));
	if (!vals)
		return -1;
	if (bpf_map_lookup_elem(fd, &key, vals) != 0) {
		free(vals);
		return -1;
	}
	*out = 0;
	for (i = 0; i < ncpus; i++)
		*out += vals[i];
	free(vals);
	return 0;
}

int main(int argc, char **argv)
{
	struct bpf_object *obj = NULL;
	struct bpf_program *prog;
	struct bpf_map *cfg, *stats;
	struct sigaction sa = {};
	char path[4096];
	__u32 key = 0, dport = 0;
	unsigned long long prev = 0, now = 0;
	int attached = 0;
	int err = 1;

	if (argc != 3 || parse_port(argv[2], &dport)) {
		fprintf(stderr, "usage: %s <ifname> <dport>\n", argv[0]);
		return 1;
	}
	ifindex = (int)if_nametoindex(argv[1]);
	if (!ifindex) {
		fprintf(stderr, "unknown interface %s\n", argv[1]);
		return 1;
	}
	if (obj_path(path, sizeof(path)))
		return 1;

	obj = bpf_object__open_file(path, NULL);
	if (!obj) {
		fprintf(stderr, "open %s failed\n", path);
		return 1;
	}
	prog = bpf_object__find_program_by_name(obj, "xdp_drop");
	if (!prog) {
		fprintf(stderr, "program xdp_drop not found\n");
		goto out;
	}
	bpf_program__set_type(prog, BPF_PROG_TYPE_XDP);
	if (bpf_object__load(obj)) {
		fprintf(stderr, "load failed\n");
		goto out;
	}
	cfg = bpf_object__find_map_by_name(obj, "drop_cfg");
	stats = bpf_object__find_map_by_name(obj, "drop_stats");
	if (!cfg || !stats || bpf_map_update_elem(bpf_map__fd(cfg), &key, &dport, BPF_ANY)) {
		fprintf(stderr, "map setup failed\n");
		goto out;
	}
	if (attach_xdp(bpf_program__fd(prog)))
		goto out;
	attached = 1;
	if (read_pkts(bpf_map__fd(stats), &prev))
		goto out;

	sa.sa_handler = on_signal;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	printf("interface %s, drop dport %u, no inference, Ctrl-C to detach\n", argv[1], dport);
	while (!exiting) {
		struct timespec a, b;
		unsigned long long pkts;
		double sec, pps;

		clock_gettime(CLOCK_MONOTONIC, &a);
		if (sleep(1) && exiting)
			break;
		clock_gettime(CLOCK_MONOTONIC, &b);
		if (read_pkts(bpf_map__fd(stats), &now))
			break;
		sec = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
		pkts = now - prev;
		pps = sec > 0 ? (double)pkts / sec : 0;
		printf("pkts=%llu  pps=%.0f\n", pkts, pps);
		fflush(stdout);
		prev = now;
	}
	err = 0;
out:
	if (attached)
		detach_xdp();
	bpf_object__close(obj);
	return err;
}
