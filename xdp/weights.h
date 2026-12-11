#ifndef WEIGHTS_H
#define WEIGHTS_H

#include "nn.h"

/* Same generator for every run of a seed, independent of layer shape.
 * Only the configured in*out weights consume random numbers; padding stays 0.
 */

static inline __u32 nn_rng_next(__u32 *s)
{
	__u32 x = *s;

	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	if (x == 0)
		x = 0x6d2b79f5u;
	*s = x;
	return x;
}

/* About +/- 0.25 in Q16.16. Small enough that 32-wide sums stay in int32. */
static inline __s32 nn_rand_weight(__u32 *s)
{
	return (__s32)(nn_rng_next(s) & 32767) - 16384;
}

/* dims[0] is the input width. Each following value is the next layer's out.
 * Hidden layers use ReLU. The last layer is linear. Returns 0 or -1.
 */
static inline int nn_build(struct nn_cfg *cfg, struct nn_weights *w,
			   const __u32 *dims, __u32 ndims, __u32 seed)
{
	__u32 s = seed ? seed : 1;
	__u32 off;
	__u32 nlayers;

	if (ndims < 2 || ndims > NN_MAX_LAYERS + 1)
		return -1;

	for (int i = 0; i < NN_W_CAP; i++)
		w->w[i] = 0;
	for (int i = 0; i < NN_MAX_LAYERS; i++)
		cfg->layers[i] = (__typeof__(cfg->layers[i])){};

	nlayers = ndims - 1;
	cfg->nlayers = nlayers;
	cfg->dport = 0;

	for (__u32 L = 0; L < nlayers; L++) {
		__u32 in = dims[L];
		__u32 out = dims[L + 1];
		__u32 slots;

		if (in == 0 || out == 0 || in > NN_MAX || out > NN_MAX)
			return -1;
		/* Each slot owns a fixed NN_MAX*NN_MAX block so the BPF program
		 * for that slot can use a compile-time weight base.
		 */
		off = L * NN_MAX * NN_MAX;
		slots = out * NN_MAX;
		if (off > NN_W_CAP || slots > NN_W_CAP - off)
			return -1;

		cfg->layers[L].in = in;
		cfg->layers[L].out = out;
		cfg->layers[L].w_off = off;
		cfg->layers[L].relu = (L + 1 == nlayers) ? 0 : 1;

		for (__u32 i = 0; i < out; i++) {
			for (__u32 j = 0; j < in; j++)
				w->w[off + i * NN_MAX + j] = nn_rand_weight(&s);
		}
	}
	return 0;
}

#endif
