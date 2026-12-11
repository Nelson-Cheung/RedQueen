#ifndef NN_H
#define NN_H

/*
 * Layer widths are not compiled in. Userspace writes struct nn_cfg and the
 * matching weights; one XDP program applies every matrix and tail-calls
 * itself for the next layer.
 *
 * The verifier cannot walk a variable-length 32x32 loop (it burns the 1e6
 * instruction budget) and a runtime weight index spills past the 512-byte
 * stack. There are NN_MAX_LAYERS programs, one per slot. Slot L always reads
 * weights at L * NN_MAX * NN_MAX, fully unrolled. Which slots run, and the
 * real in/out of each, come from struct nn_cfg. Columns and rows past the
 * configured width are zero, so the numeric result is the network that was
 * requested. Every used slot still costs one full 32-wide tile plus one tail
 * call. A layer width must be in 1..NN_MAX.
 */

#define NN_MAX 32
#define NN_MAX_LAYERS 8
#define NN_FEAT 8
#define NN_FP_SHIFT 16
#define NN_W_CAP (NN_MAX_LAYERS * NN_MAX * NN_MAX)

#ifndef __s32
#include <linux/types.h>
#endif

struct nn_layer {
	__u32 in;
	__u32 out;
	__u32 w_off;
	__u32 relu;
};

struct nn_cfg {
	__u32 nlayers;
	__u32 dport;
	struct nn_layer layers[NN_MAX_LAYERS];
};

struct nn_weights {
	__s32 w[NN_W_CAP];
};

struct nn_stats {
	__u64 packets;
	__u64 infer_ns;
	__u64 infer_ns_max;
	__u64 class0;
	__u64 class1;
};

#endif
