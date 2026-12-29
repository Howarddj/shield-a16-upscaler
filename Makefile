CFLAGS ?= -O2 -Wall -Wextra
# For Android: make android NDK=/path/to/android-ndk
NDKCC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android30-clang

upscaler: bench/upscaler.c
	$(CC) $(CFLAGS) $< -o $@ -lEGL -lGLESv2

android: bench/upscaler.c
	$(NDKCC) $(CFLAGS) $< -o upscaler-arm64 -lEGL -lGLESv3

export:
	python3 train/export.py

test: upscaler
	python3 test/verify.py
	python3 test/levels.py
