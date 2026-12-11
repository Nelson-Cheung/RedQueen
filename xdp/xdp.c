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

#include "mlp.h"
#include "weights.h"

static volatile sig_atomic_t exiting;
static int ifindex;
static __u32 xdp_flags;

static const __u32 k_default_dims[] = {8, 32, 32, 2};

static int libbpf_print(enum libbpf_print_level level, const char *fmt, va_list args)
{
	if (level == LIBBPF_DEBUG)
		return 0;
	return vfprintf(stderr, fmt, args);
}

static void on_signal(int sig)
{
	(void)sig;
	exiting = 1;
}

static int bpf_obj_path(char *out, size_t sz)
{
	char exe[4096];
	ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
	char *slash;
	int wr;

	if (n < 0)
		return -1;
	exe[n] = 0;
	slash = strrchr(exe, '/');
	if (!slash)
		return -1;
	*slash = 0;
	wr = snprintf(out, sz, "%s/xdp.bpf.o", exe);
	if (wr < 0 || (size_t)wr >= sz)
		return -1;
	return 0;
}

static int parse_dim_token(const char *tok, __u32 *out)
{
	char *end = NULL;
	unsigned long v;

	if (!tok || !*tok)
		return -1;
	v = strtoul(tok, &end, 10);
	if (!end || *end || v == 0 || v > NN_MAX)
		return -1;
	*out = (__u32)v;
	return 0;
}

/* "8,32,16,2" or a single integer token. */
static int parse_dims(char *spec, __u32 *dims, __u32 *ndims)
{
	char *tok;

	*ndims = 0;
	for (tok = strtok(spec, ","); tok; tok = strtok(NULL, ",")) {
		if (*ndims >= NN_MAX_LAYERS + 1)
			return -1;
		if (parse_dim_token(tok, &dims[*ndims]) != 0)
			return -1;
		(*ndims)++;
	}
	return *ndims >= 2 ? 0 : -1;
}

static void apply_layer(const struct nn_weights *w, const struct nn_layer *L,
			const __s32 *src, __s32 *dst)
{
	for (__u32 i = 0; i < NN_MAX; i++) {
		__s64 acc = 0;
		__s32 v;

		if (i >= L->out) {
			dst[i] = 0;
			continue;
		}
		for (__u32 j = 0; j < L->in && j < NN_MAX; j++)
			acc += (__s64)w->w[L->w_off + i * NN_MAX + j] * (__s64)src[j];
		v = (__s32)(acc >> NN_FP_SHIFT);
		dst[i] = L->relu ? nn_relu(v) : v;
	}
}

static void smoke(const struct nn_cfg *cfg, const struct nn_weights *w)
{
	__s32 cur[NN_MAX] = {64, 0x0800, 6, 64, 64, 12345, 80, 0x10};
	__s32 nxt[NN_MAX];

	for (__u32 L = 0; L < cfg->nlayers; L++) {
		apply_layer(w, &cfg->layers[L], cur, nxt);
		memcpy(cur, nxt, sizeof(cur));
	}
	printf("userspace smoke logits: %d %d\n", cur[0], cur[1]);
}

static void print_shape(const __u32 *dims, __u32 ndims, __u32 seed)
{
	printf("MLP ");
	for (__u32 i = 0; i < ndims; i++)
		printf("%s%u", i ? "-" : "", dims[i]);
	printf("  Q%d  seed=%u  layers=%u  tile=%d\n",
	       NN_FP_SHIFT, seed, ndims - 1, NN_MAX);
}

struct totals {
	__u64 packets;
	__u64 infer_ns;
	__u64 infer_ns_max;
	__u64 class0;
	__u64 class1;
};

static int read_totals(int fd, struct totals *out)
{
	int ncpus = libbpf_num_possible_cpus();
	struct nn_stats *vals;
	__u32 key = 0;

	if (ncpus < 0)
		return -1;
	vals = calloc((size_t)ncpus, sizeof(*vals));
	if (!vals)
		return -1;
	if (bpf_map_lookup_elem(fd, &key, vals) != 0) {
		free(vals);
		return -1;
	}
	memset(out, 0, sizeof(*out));
	for (int i = 0; i < ncpus; i++) {
		out->packets += vals[i].packets;
		out->infer_ns += vals[i].infer_ns;
		out->class0 += vals[i].class0;
		out->class1 += vals[i].class1;
		if (vals[i].infer_ns_max > out->infer_ns_max)
			out->infer_ns_max = vals[i].infer_ns_max;
	}
	free(vals);
	return 0;
}

static void print_interval(const struct totals *now, const struct totals *prev, double sec)
{
	__u64 pkts = now->packets - prev->packets;
	__u64 ns = now->infer_ns - prev->infer_ns;
	double pps = sec > 0 ? (double)pkts / sec : 0;
	double avg = pkts ? (double)ns / (double)pkts : 0;

	printf("pkts=%llu  pps=%.0f  avg_ns=%.0f  max_ns=%llu  class0=%llu  class1=%llu\n",
	       (unsigned long long)pkts, pps, avg,
	       (unsigned long long)now->infer_ns_max,
	       (unsigned long long)(now->class0 - prev->class0),
	       (unsigned long long)(now->class1 - prev->class1));
	fflush(stdout);
}

static int attach_xdp(int prog_fd)
{
	int err;

	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_DRV_MODE;
	err = bpf_set_link_xdp_fd(ifindex, prog_fd, xdp_flags);
	if (!err) {
		printf("attached XDP driver mode\n");
		return 0;
	}
	xdp_flags = XDP_FLAGS_UPDATE_IF_NOEXIST | XDP_FLAGS_SKB_MODE;
	err = bpf_set_link_xdp_fd(ifindex, prog_fd, xdp_flags);
	if (!err) {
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

static void usage(const char *argv0)
{
	fprintf(stderr,
		"usage: %s <ifname> [seed] [d0,d1,d2,...]\n"
		"       %s --verify [seed] [d0,d1,d2,...]\n"
		"\n"
		"d0 is the input width, each following number is the next layer.\n"
		"Hidden layers use ReLU, the last layer is linear. Each width is\n"
		"1..%d, and there are at most %d matrices. Default is 8,32,32,2.\n"
		"The kernel tile is always %dx%d; widths outside the list are zero.\n"
		"Packets are always passed. Ctrl-C detaches.\n",
		argv0, argv0, NN_MAX, NN_MAX_LAYERS, NN_MAX, NN_MAX);
}

int main(int argc, char **argv)
{
	struct bpf_object *obj = NULL;
	struct bpf_program *prog;
	struct bpf_map *wmap, *smap, *cmap;
	struct nn_weights weights = {};
	struct nn_cfg cfg = {};
	struct totals prev = {}, now = {};
	struct sigaction sa = {};
	char obj_path[4096];
	char spec_buf[256];
	__u32 dims[NN_MAX_LAYERS + 1];
	__u32 ndims = 0;
	const char *ifname = NULL;
	uint32_t seed;
	int verify_only = 0;
	int stats_fd = -1;
	int err = 1;
	int attached = 0;
	int argi;

	if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
		usage(argv[0]);
		return argc < 2 ? 1 : 0;
	}
	if (!strcmp(argv[1], "--verify")) {
		verify_only = 1;
		argi = 2;
	} else {
		ifname = argv[1];
		argi = 2;
		ifindex = (int)if_nametoindex(ifname);
		if (!ifindex) {
			fprintf(stderr, "unknown interface %s\n", ifname);
			return 1;
		}
	}

	seed = (uint32_t)time(NULL);
	memcpy(dims, k_default_dims, sizeof(k_default_dims));
	ndims = sizeof(k_default_dims) / sizeof(k_default_dims[0]);
	if (argi < argc && !strchr(argv[argi], ',')) {
		seed = (uint32_t)strtoul(argv[argi], NULL, 0);
		argi++;
	}
	if (argi < argc) {
		snprintf(spec_buf, sizeof(spec_buf), "%s", argv[argi]);
		if (parse_dims(spec_buf, dims, &ndims) != 0) {
			fprintf(stderr, "bad layer list %s\n", argv[argi]);
			usage(argv[0]);
			return 1;
		}
	}
	if (seed == 0)
		seed = 1;
	if (nn_build(&cfg, &weights, dims, ndims, seed) != 0) {
		fprintf(stderr, "layer list does not fit (max %d layers, width <= %d)\n",
			NN_MAX_LAYERS, NN_MAX);
		return 1;
	}

	libbpf_set_print(libbpf_print);
	if (bpf_obj_path(obj_path, sizeof(obj_path)) < 0) {
		fprintf(stderr, "cannot locate xdp.bpf.o\n");
		return 1;
	}

	obj = bpf_object__open_file(obj_path, NULL);
	if (!obj) {
		fprintf(stderr, "open %s failed\n", obj_path);
		return 1;
	}
	struct bpf_program *slots[NN_MAX_LAYERS];

	prog = bpf_object__find_program_by_name(obj, "xdp_mlp");
	if (!prog) {
		fprintf(stderr, "program xdp_mlp not found\n");
		goto out;
	}
	bpf_program__set_type(prog, BPF_PROG_TYPE_XDP);
	for (int i = 0; i < NN_MAX_LAYERS; i++) {
		char name[16];

		snprintf(name, sizeof(name), "xdp_l%d", i);
		slots[i] = bpf_object__find_program_by_name(obj, name);
		if (!slots[i]) {
			fprintf(stderr, "program %s not found\n", name);
			goto out;
		}
		bpf_program__set_type(slots[i], BPF_PROG_TYPE_XDP);
	}

	if (bpf_object__load(obj) != 0) {
		fprintf(stderr, "load/verify failed\n");
		goto out;
	}

	{
		struct bpf_map *pmap = bpf_object__find_map_by_name(obj, "progs");

		if (!pmap) {
			fprintf(stderr, "prog array not found\n");
			goto out;
		}
		for (int i = 0; i < NN_MAX_LAYERS; i++) {
			__u32 idx = (__u32)i;
			int fd = bpf_program__fd(slots[i]);

			if (fd < 0 || bpf_map_update_elem(bpf_map__fd(pmap), &idx, &fd, BPF_ANY) != 0) {
				fprintf(stderr, "tail call setup for xdp_l%d failed: %s\n",
					i, strerror(errno));
				goto out;
			}
		}
	}

	wmap = bpf_object__find_map_by_name(obj, "nn_weights");
	cmap = bpf_object__find_map_by_name(obj, "nn_cfg");
	smap = bpf_object__find_map_by_name(obj, "nn_stats");
	if (!wmap || !cmap || !smap) {
		fprintf(stderr, "maps not found\n");
		goto out;
	}

	{
		__u32 key = 0;

		if (bpf_map_update_elem(bpf_map__fd(cmap), &key, &cfg, BPF_ANY) != 0 ||
		    bpf_map_update_elem(bpf_map__fd(wmap), &key, &weights, BPF_ANY) != 0) {
			fprintf(stderr, "config update failed: %s\n", strerror(errno));
			goto out;
		}
	}

	print_shape(dims, ndims, seed);
	smoke(&cfg, &weights);

	if (verify_only) {
		printf("verifier accepted the program\n");
		err = 0;
		goto out;
	}

	sa.sa_handler = on_signal;
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);

	if (attach_xdp(bpf_program__fd(prog)) != 0)
		goto out;
	attached = 1;
	stats_fd = bpf_map__fd(smap);

	printf("interface %s, Ctrl-C to detach\n", ifname);
	if (read_totals(stats_fd, &prev) != 0) {
		fprintf(stderr, "stats read failed: %s\n", strerror(errno));
		goto out;
	}
	while (!exiting) {
		struct timespec a, b;

		clock_gettime(CLOCK_MONOTONIC, &a);
		if (sleep(1) != 0 && exiting)
			break;
		clock_gettime(CLOCK_MONOTONIC, &b);
		if (read_totals(stats_fd, &now) != 0) {
			fprintf(stderr, "stats read failed: %s\n", strerror(errno));
			break;
		}
		double sec = (double)(b.tv_sec - a.tv_sec) +
			     (double)(b.tv_nsec - a.tv_nsec) / 1e9;
		print_interval(&now, &prev, sec);
		prev = now;
	}
	err = 0;

out:
	if (attached)
		detach_xdp();
	bpf_object__close(obj);
	return err;
}
