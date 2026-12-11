OUTPUT := $(abspath ../build)
CLANG ?= clang

BPF_CFLAGS := -O2 -target bpf -D__TARGET_ARCH_x86 -Wall -Wno-unused-function
USER_CFLAGS := -O2 -g -Wall -Wextra

.PHONY: all clean

all: $(OUTPUT)/xdp $(OUTPUT)/xdp.bpf.o

$(OUTPUT):
	mkdir -p $(OUTPUT)

$(OUTPUT)/xdp.bpf.o: xdp.bpf.c mlp.h nn.h | $(OUTPUT)
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

$(OUTPUT)/xdp: xdp.c mlp.h nn.h weights.h $(OUTPUT)/xdp.bpf.o | $(OUTPUT)
	$(CLANG) $(USER_CFLAGS) xdp.c -o $@ -lbpf -lelf -lz

clean:
	rm -f $(OUTPUT)/xdp $(OUTPUT)/xdp.bpf.o
