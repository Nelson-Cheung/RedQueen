OUTPUT := $(abspath ../build)
INC := $(abspath ../include)
CLANG ?= clang
KDIR ?= /lib/modules/$(shell uname -r)/build
KSRC := $(abspath $(KDIR))
LIBBPF_BUILD := $(OUTPUT)/libbpf
LIBBPF_PREFIX := $(OUTPUT)/libbpf-dist
LIBBPF_A := $(LIBBPF_PREFIX)/lib64/libbpf.a

BPF_CFLAGS := -O2 -g -target bpf -D__TARGET_ARCH_x86 -Wall -Wno-unused-function -I$(INC)
USER_CFLAGS := -O2 -g -Wall -Wextra

.PHONY: all lkm drop clean

all: $(OUTPUT)/xdp $(OUTPUT)/xdp.bpf.o

lkm: $(OUTPUT)/xdp_lkm

drop: $(OUTPUT)/xdp_drop

$(LIBBPF_A):
	mkdir -p $(LIBBPF_BUILD) $(LIBBPF_PREFIX)
	$(MAKE) -C $(KSRC)/tools/lib/bpf OUTPUT=$(LIBBPF_BUILD)/ prefix=$(LIBBPF_PREFIX) install

$(OUTPUT)/xdp_lkm.bpf.o: xdp_lkm.bpf.c $(INC)/bpf_infer.h | $(OUTPUT)
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

$(OUTPUT)/xdp_lkm: xdp_lkm.c $(LIBBPF_A) $(OUTPUT)/xdp_lkm.bpf.o
	$(CLANG) $(USER_CFLAGS) -I$(LIBBPF_PREFIX)/include xdp_lkm.c $(LIBBPF_A) -lelf -lz -o $@

$(OUTPUT):
	mkdir -p $(OUTPUT)

$(OUTPUT)/xdp.bpf.o: xdp.bpf.c mlp.h nn.h | $(OUTPUT)
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

$(OUTPUT)/xdp: xdp.c mlp.h nn.h weights.h $(OUTPUT)/xdp.bpf.o | $(OUTPUT)
	$(CLANG) $(USER_CFLAGS) xdp.c -o $@ -lbpf -lelf -lz

$(OUTPUT)/xdp_drop.bpf.o: xdp_drop.bpf.c | $(OUTPUT)
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

$(OUTPUT)/xdp_drop: xdp_drop.c $(OUTPUT)/xdp_drop.bpf.o | $(OUTPUT)
	$(CLANG) $(USER_CFLAGS) xdp_drop.c -o $@ -lbpf -lelf -lz

clean:
	rm -f $(OUTPUT)/xdp $(OUTPUT)/xdp.bpf.o $(OUTPUT)/xdp_lkm $(OUTPUT)/xdp_lkm.bpf.o \
		$(OUTPUT)/xdp_drop $(OUTPUT)/xdp_drop.bpf.o
