# The engine's command-line tool (parity dumps, greedy decoding, chat generation, measurements)
# and the tokenizer test driver. The server and the iOS app build the same headers through the
# Swift package in ../Packages/WatershedNextCore.
CC = clang
CFLAGS = -O2 -Wall -Wextra -Wno-unused-function -fobjc-arc -DACCELERATE_NEW_LAPACK
HEADERS = qwen4_ref.h qwen4_gpu.h qwen4_bpe.h qwen4_tokenizer.h qwen4_unicode.h qwen4_chat.h

all: qwen4_ref qwen4_tok_test

qwen4_ref: qwen4_cli.m $(HEADERS) qwen4_kernels.metal
	$(CC) $(CFLAGS) -framework Foundation -framework Accelerate -framework Metal qwen4_cli.m -o $@

qwen4_tok_test: qwen4_tok_test.m qwen4_bpe.h qwen4_tokenizer.h qwen4_unicode.h
	$(CC) $(CFLAGS) -framework Foundation qwen4_tok_test.m -o $@

clean:
	rm -f qwen4_ref qwen4_tok_test

.PHONY: all clean
