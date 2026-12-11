# Link model/ into bpf_infer.ko. XDP only sees the bpf_infer kfunc.
#
# Module BTF comes from scripts/gen-btf.sh --btf_base $(KDIR)/vmlinux.
# If that ELF is missing, copy a BTF vmlinux into the kernel build tree first.

KMOD_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MODEL_DIR := $(abspath $(KMOD_DIR)/../model)
MODEL_BUILD := $(abspath $(KMOD_DIR)/../build/model)
BUILD := $(abspath $(KMOD_DIR)/../build/kmod)
INFER_INC := $(abspath $(KMOD_DIR)/../include)
KDIR ?= /lib/modules/$(shell uname -r)/build

ifneq ($(KERNELRELEASE),)

obj-m := bpf_infer.o
bpf_infer-y := infer.o tvm_blob.o
ccflags-y += -I$(INFER_INC) -I$(MODEL_BUILD)

$(obj)/tvm_blob.o: $(MODEL_BUILD)/tvm_prebuilt.o FORCE
	$(call if_changed,copy)

targets += tvm_blob.o

else

.PHONY: all clean ensure-vmlinux-btf

all: ensure-vmlinux-btf
	$(MAKE) -C $(MODEL_DIR)
	mkdir -p $(BUILD)
	$(MAKE) -C $(KDIR) M=$(KMOD_DIR) MO=$(BUILD) modules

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
		exit 1; \
	fi

clean:
	$(MAKE) -C $(KDIR) M=$(KMOD_DIR) MO=$(BUILD) clean || true
	rm -rf $(BUILD)

endif
