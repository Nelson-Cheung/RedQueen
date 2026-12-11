// SPDX-License-Identifier: GPL-2.0
/* XDP kfunc wrapper around the TVM-generated MLP. */
#include <linux/bpf.h>
#include <linux/btf.h>
#include <linux/btf_ids.h>
#include <linux/module.h>
#include <asm/fpu/api.h>

#include "io.h"

struct nn_in {
	s32 x[NN_IN];
};

struct nn_out {
	s32 y[NN_OUT];
};

extern int nn_model_run(const s32 *in, s32 *out);

__bpf_kfunc_start_defs();

__bpf_kfunc int nn_infer(const struct nn_in *in, struct nn_out *out)
{
	int rc;

	if (!in || !out)
		return -EINVAL;
	if (!irq_fpu_usable())
		return -EBUSY;

	/* Float and AVX live in the TVM object. This file is built with
	 * the kernel's -mno-sse flags, so it only passes integer pointers.
	 */
	kernel_fpu_begin();
	rc = nn_model_run(in->x, out->y);
	kernel_fpu_end();
	return rc;
}

__bpf_kfunc_end_defs();

BTF_KFUNCS_START(nn_kfunc_ids)
BTF_ID_FLAGS(func, nn_infer, 0)
BTF_KFUNCS_END(nn_kfunc_ids)

static const struct btf_kfunc_id_set nn_kfunc_set = {
	.owner = THIS_MODULE,
	.set = &nn_kfunc_ids,
	.filter = NULL,
};

static int __init nn_init(void)
{
	return register_btf_kfunc_id_set(BPF_PROG_TYPE_XDP, &nn_kfunc_set);
}

static void __exit nn_exit(void)
{
}

module_init(nn_init);
module_exit(nn_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("TVM MLP called from XDP through nn_infer");
