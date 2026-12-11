.PHONY: all clean model kmod test

all:
	$(MAKE) -C xdp

model:
	$(MAKE) -C model

kmod:
	$(MAKE) -C kmod

test:
	$(MAKE) -C test

clean:
	$(MAKE) -C xdp clean
	$(MAKE) -C model clean
	$(MAKE) -C kmod clean
