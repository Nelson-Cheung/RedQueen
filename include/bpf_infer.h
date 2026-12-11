#ifndef BPF_INFER_H
#define BPF_INFER_H

#include <linux/types.h>

/* Fixed entry used by every XDP program. The model behind it can change. */
#define BPF_INFER_FEAT 8

struct bpf_infer_in {
	__s32 x[BPF_INFER_FEAT];
};

#endif
