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

struct nn_stats {
	unsigned long long packets;
	unsigned long long infer_ns;
	unsigned long long infer_ns_max;
	unsigned long long class0;
	unsigned long long class1;
	unsigned long long errors;
};

static volatile sig_atomic_t exiting;
static int ifindex;
static unsigned int xdp_flags;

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
	return snprintf(out, sz, "%s/xdp_lkm.bpf.o", exe) < (int)sz ? 0 : -1;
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

static int attach(int prog_fd)
{
	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_DRV_MODE;
	if (!bpf_xdp_attach(ifindex, prog_fd, xdp_flags, NULL)) {
		printf("attached XDP driver mode\n");
		return 0;
	}
	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_SKB_MODE;
	if (!bpf_xdp_attach(ifindex, prog_fd, xdp_flags, NULL)) {
		printf("attached XDP generic (skb) mode\n");
		return 0;
	}
	fprintf(stderr, "attach failed: %s\n", strerror(errno));
	return -1;
}

static void detach(void)
{
	unsigned int flags = xdp_flags & ~XDP_FLAGS_UPDATE_IF_NOEXIST;

	if (bpf_xdp_detach(ifindex, flags, NULL))
		fprintf(stderr, "detach failed: %s\n", strerror(errno));
	else
		printf("detached\n");
}

static int read_totals(int fd, struct nn_stats *out)
{
	int ncpus = libbpf_num_possible_cpus();
	struct nn_stats *vals;
	unsigned int key = 0;
	int i;

	if (ncpus < 0)
		return -1;
	vals = calloc((size_t)ncpus, sizeof(*vals));
	if (!vals)
		return -1;
	if (bpf_map_lookup_elem(fd, &key, vals)) {
		free(vals);
		return -1;
	}
	memset(out, 0, sizeof(*out));
	for (i = 0; i < ncpus; i++) {
		out->packets += vals[i].packets;
		out->infer_ns += vals[i].infer_ns;
		out->class0 += vals[i].class0;
		out->class1 += vals[i].class1;
		out->errors += vals[i].errors;
		if (vals[i].infer_ns_max > out->infer_ns_max)
			out->infer_ns_max = vals[i].infer_ns_max;
	}
	free(vals);
	return 0;
}

int main(int argc, char **argv)
{
	struct bpf_object *obj = NULL;
	struct bpf_program *prog;
	struct bpf_map *stats, *cfg;
	struct nn_stats prev, now;
	struct sigaction sa = {};
	char path[4096];
	__u32 key = 0, dport = 0;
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
	prog = bpf_object__find_program_by_name(obj, "xdp_lkm");
	if (!prog) {
		fprintf(stderr, "program xdp_lkm not found\n");
		goto out;
	}
	bpf_program__set_type(prog, BPF_PROG_TYPE_XDP);
	if (bpf_object__load(obj)) {
		fprintf(stderr, "load failed; bpf_infer must already be registered\n");
		goto out;
	}
	cfg = bpf_object__find_map_by_name(obj, "infer_cfg");
	if (!cfg || bpf_map_update_elem(bpf_map__fd(cfg), &key, &dport, BPF_ANY)) {
		fprintf(stderr, "port map update failed\n");
		goto out;
	}
	if (attach(bpf_program__fd(prog)))
		goto out;
	attached = 1;
	stats = bpf_object__find_map_by_name(obj, "nn_stats");
	if (!stats || read_totals(bpf_map__fd(stats), &prev))
		goto out;

	sa.sa_handler = on_signal;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);
	printf("interface %s, drop dport %u, XDP calls bpf_infer, Ctrl-C to detach\n",
	       argv[1], dport);
	while (!exiting) {
		struct timespec a, b;
		unsigned long long pkts, ns;
		double sec, pps, avg;

		clock_gettime(CLOCK_MONOTONIC, &a);
		if (sleep(1) && exiting)
			break;
		clock_gettime(CLOCK_MONOTONIC, &b);
		if (read_totals(bpf_map__fd(stats), &now))
			break;
		sec = (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
		pkts = now.packets - prev.packets;
		ns = now.infer_ns - prev.infer_ns;
		pps = sec > 0 ? (double)pkts / sec : 0;
		avg = pkts ? (double)ns / (double)pkts : 0;
		printf("pkts=%llu  pps=%.0f  avg_ns=%.0f  max_ns=%llu  class0=%llu  class1=%llu  errors=%llu\n",
		       pkts, pps, avg, now.infer_ns_max,
		       now.class0 - prev.class0, now.class1 - prev.class1,
		       now.errors - prev.errors);
		fflush(stdout);
		prev = now;
	}
	err = 0;
out:
	if (attached)
		detach();
	bpf_object__close(obj);
	return err;
}
