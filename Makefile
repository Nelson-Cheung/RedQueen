.PHONY: all clean model test

all:
	$(MAKE) -C xdp

model:
	$(MAKE) -C model

test:
	$(MAKE) -C test

clean:
	$(MAKE) -C xdp clean
	$(MAKE) -C model clean
