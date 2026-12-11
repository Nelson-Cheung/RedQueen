#ifndef MLP_H
#define MLP_H

#include "nn.h"

/* Branchless ReLU. A compare would fork the verifier once per neuron. */
static __attribute__((always_inline)) __s32 nn_relu(__s32 v)
{
	return v & ~(v >> 31);
}

/*
 * One NN_MAX x NN_MAX layer. BASE is a compile-time byte into the weight
 * array (slot * NN_MAX * NN_MAX). RELU_MASK is 0 or -1.
 *
 * Fully unrolled with constant indices. A runtime index, or a real loop,
 * either spills past the 512-byte stack or burns the verifier's 1e6 budget.
 * Rows and columns past the configured width are zero in the map.
 */
#define NN_TILE(dst, src, W, BASE, RELU_MASK)                                 \
	do {                                                                  \
		_Pragma("clang loop unroll(full)")                            \
		for (int _i = 0; _i < NN_MAX; _i++) {                         \
			__s64 _acc = 0;                                       \
			_Pragma("clang loop unroll(full)")                    \
			for (int _j = 0; _j < NN_MAX; _j++) {                 \
				_acc += (__s64)(W)[(BASE) + _i * NN_MAX + _j] * \
					(__s64)(src)[_j];                 \
			}                                                     \
			__s32 _v = (__s32)(_acc >> NN_FP_SHIFT);              \
			__s32 _r = nn_relu(_v);                               \
			(dst)[_i] = (_v & ~(__s32)(RELU_MASK)) |              \
				    (_r & (__s32)(RELU_MASK));                \
		}                                                             \
	} while (0)

#endif
