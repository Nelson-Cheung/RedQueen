# Compile model.py into a kernel object. The network lives only in this directory.
MODEL_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD := $(abspath $(MODEL_DIR)/../build/model)
PY ?= $(MODEL_DIR)/../.tools/python/bin/python3
TVM_INC := $(shell $(PY) -c 'import pathlib, tvm; print(pathlib.Path(tvm.__file__).resolve().parents[1])')

KFLAGS := -O3 -mavx2 -mfma -mcmodel=kernel -mno-red-zone -fno-pic -fno-pie \
	-fno-stack-protector -fno-asynchronous-unwind-tables \
	-mpreferred-stack-boundary=3 -fno-strict-aliasing \
	-mindirect-branch=thunk-extern -mindirect-branch-register \
	-mfunction-return=thunk-extern \
	-I$(TVM_INC)/tvm/include -I$(TVM_INC)/tvm_ffi/include

.PHONY: all clean layers-check

all: layers-check
	$(MAKE) $(BUILD)/tvm_prebuilt.o

layers-check:
	@set -e; \
	mkdir -p $(BUILD); \
	printf '%s\n' '$(NN_LAYERS)' > $(BUILD)/nn.layers.new; \
	if ! cmp -s $(BUILD)/nn.layers.new $(BUILD)/nn.layers \
		|| [ ! -f $(BUILD)/kernels.c ] \
		|| [ model.py -nt $(BUILD)/kernels.c ] \
		|| [ compile.py -nt $(BUILD)/kernels.c ]; then \
		PYTHONDONTWRITEBYTECODE=1 $(PY) compile.py $(BUILD); \
		mv $(BUILD)/nn.layers.new $(BUILD)/nn.layers; \
	else \
		rm -f $(BUILD)/nn.layers.new; \
	fi

$(BUILD)/tvm_prebuilt.o: $(BUILD)/kernels.c $(BUILD)/nn_entry.c tvm_stub.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/kernels.o $(BUILD)/kernels.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/nn_entry.o $(BUILD)/nn_entry.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/tvm_stub.o tvm_stub.c
	$(LD) -r -o $@ $(BUILD)/kernels.o $(BUILD)/nn_entry.o $(BUILD)/tvm_stub.o

clean:
	rm -rf $(BUILD)
