# Build the TVM model into nn_infer.ko.
#
# Module BTF, required to publish a kfunc, is produced by
# scripts/gen-btf.sh --btf_base $(KDIR)/vmlinux.
# Distro kernel-devel trees often ship headers without that file.
# If it is missing, copy /sys/kernel/btf/vmlinux (or the debug vmlinux)
# into the kernel build tree before the module link.

MODEL_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD := $(abspath $(MODEL_DIR)/../build/model)
KDIR ?= /lib/modules/$(shell uname -r)/build

ifneq ($(KERNELRELEASE),)

obj-m := nn_infer.o
nn_infer-y := nn_kfunc.o tvm_blob.o
ccflags-y += -I$(BUILD)

# Prebuilt by the outer make. An explicit rule wins over %.o: %.c,
# which would otherwise demand a missing tvm_blob.c.
$(obj)/tvm_blob.o: $(BUILD)/tvm_prebuilt.o FORCE
	$(call if_changed,copy)

targets += tvm_blob.o

else

PY ?= $(MODEL_DIR)/../.tools/python/bin/python3
TVM_INC := $(shell $(PY) -c 'import pathlib, tvm; print(pathlib.Path(tvm.__file__).resolve().parents[1])')

# Match arch/x86/Makefile so objtool accepts the AVX object:
# retpoline thunks, no red zone, kernel code model.
KFLAGS := -O3 -mavx2 -mfma -mcmodel=kernel -mno-red-zone -fno-pic -fno-pie \
	-fno-stack-protector -fno-asynchronous-unwind-tables \
	-mpreferred-stack-boundary=3 -fno-strict-aliasing \
	-mindirect-branch=thunk-extern -mindirect-branch-register \
	-mfunction-return=thunk-extern \
	-I$(TVM_INC)/tvm/include -I$(TVM_INC)/tvm_ffi/include

.PHONY: all clean ensure-vmlinux-btf

all: ensure-vmlinux-btf $(BUILD)/tvm_prebuilt.o
	mkdir -p $(BUILD)
	$(MAKE) -C $(KDIR) M=$(MODEL_DIR) MO=$(BUILD) modules

ensure-vmlinux-btf:
	@set -e; \
	dest="$(KDIR)/vmlinux"; \
	sys=/sys/kernel/btf/vmlinux; \
	dbg="/usr/lib/debug/lib/modules/$(shell uname -r)/vmlinux"; \
	has_btf() { readelf -S "$$1" 2>/dev/null | grep -q ' \.BTF'; }; \
	if [ -f "$$dest" ] && has_btf "$$dest"; then \
		echo "BTF base: $$dest"; \
	elif [ ! -e "$$dest" ] && [ -f "$$dbg" ] && has_btf "$$dbg"; then \
		cp -a "$$dbg" "$$dest"; \
		echo "copied $$dbg -> $$dest"; \
	elif [ ! -e "$$dest" ] && [ -f "$$sys" ]; then \
		cp -a "$$sys" "$$dest"; \
		echo "copied $$sys -> $$dest"; \
	else \
		echo "kfunc BTF: no .BTF section in $$dest, and /sys/kernel/btf/vmlinux is absent."; \
		echo "scripts/gen-btf.sh needs that file as --btf_base."; \
		echo "Enable CONFIG_DEBUG_INFO_BTF and CONFIG_DEBUG_INFO_BTF_MODULES, then rebuild vmlinux."; \
		echo "Continuing; nn_infer.ko will load, but nn_infer will not be published as a kfunc."; \
	fi

$(BUILD)/kernels.c $(BUILD)/nn_entry.c $(BUILD)/io.h: model.py compile.py $(PY)
	mkdir -p $(BUILD)
	PYTHONDONTWRITEBYTECODE=1 $(PY) compile.py $(BUILD)

$(BUILD)/tvm_prebuilt.o: $(BUILD)/kernels.c $(BUILD)/nn_entry.c tvm_stub.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/kernels.o $(BUILD)/kernels.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/nn_entry.o $(BUILD)/nn_entry.c
	$(CC) $(KFLAGS) -c -o $(BUILD)/tvm_stub.o tvm_stub.c
	$(LD) -r -o $@ $(BUILD)/kernels.o $(BUILD)/nn_entry.o $(BUILD)/tvm_stub.o

clean:
	$(MAKE) -C $(KDIR) M=$(MODEL_DIR) MO=$(BUILD) clean || true
	rm -rf $(BUILD)
	rm -rf gen *.o *.ko *.mod *.mod.c .*.cmd Module.symvers modules.order .module-common.o

endif
