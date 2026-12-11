// SPDX-License-Identifier: GPL-2.0
/* bpf_infer is the only kfunc XDP calls. The body is whatever model/ compiled. */
#include <linux/bpf.h>
#include <linux/btf.h>
#include <linux/btf_ids.h>
#include <linux/module.h>
#include <linux/types.h>
#include <asm/fpu/api.h>

#include "bpf_infer.h"
#include "io.h"

extern int nn_model_run(const s32 *in, s32 *out);

__bpf_kfunc_start_defs();

__bpf_kfunc int bpf_infer(const struct bpf_infer_in *in)
{
	s32 feat[NN_IN];
	s32 y[NN_OUT];
	int i, n, rc;

	if (!in)
		return -EINVAL;
	if (!irq_fpu_usable())
		return -EBUSY;

	n = NN_IN < BPF_INFER_FEAT ? NN_IN : BPF_INFER_FEAT;
	for (i = 0; i < NN_IN; i++)
		feat[i] = 0;
	for (i = 0; i < n; i++)
		feat[i] = in->x[i];

	/* Float and AVX live in the model object. This file is built with
	 * the kernel's -mno-sse flags, so it only passes integer pointers.
	 */
	kernel_fpu_begin();
	rc = nn_model_run(feat, y);
	kernel_fpu_end();
	if (rc)
		return rc;
	if (NN_OUT < 2)
		return y[0] > 0 ? 1 : 0;
	return y[0] >= y[1] ? 0 : 1;
}

__bpf_kfunc_end_defs();

BTF_KFUNCS_START(bpf_infer_ids)
BTF_ID_FLAGS(func, bpf_infer, 0)
BTF_KFUNCS_END(bpf_infer_ids)

static const struct btf_kfunc_id_set bpf_infer_set = {
	.owner = THIS_MODULE,
	.set = &bpf_infer_ids,
	.filter = NULL,
};

static int __init bpf_infer_init(void)
{
	return register_btf_kfunc_id_set(BPF_PROG_TYPE_XDP, &bpf_infer_set);
}

static void __exit bpf_infer_exit(void)
{
}

module_init(bpf_infer_init);
module_exit(bpf_infer_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("bpf_infer kfunc for XDP");
