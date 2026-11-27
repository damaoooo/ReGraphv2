# coreutils 9.5 build environment: Debian 13 (trixie) gcc-14 / clang-19, cross toolchains for the 8 dataset archs.
# The released coreutils binaries carry ".comment = GCC: (Debian 14.2.0-19) 14.2.0 / Debian clang version 19.1.7 (3+b1)".
FROM debian:trixie
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential make perl python3 file wget xz-utils ca-certificates \
      gcc-14 clang-19 lld-19 \
      gcc-14-i686-linux-gnu libc6-dev-i386-cross \
      gcc-14-arm-linux-gnueabihf libc6-dev-armhf-cross gcc-14-arm-linux-gnueabi libc6-dev-armel-cross \
      gcc-14-aarch64-linux-gnu libc6-dev-arm64-cross \
      gcc-14-mips-linux-gnu libc6-dev-mips-cross \
      gcc-14-mips64-linux-gnuabi64 libc6-dev-mips64-cross \
      gcc-14-powerpc-linux-gnu libc6-dev-powerpc-cross \
      gcc-14-powerpc64-linux-gnu libc6-dev-ppc64-cross \
    && rm -rf /var/lib/apt/lists/*
