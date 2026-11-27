#!/usr/bin/env bash
# Does every gcc in an image accept the noinline_noclone flag set? (gcc 4.8 has no -fipa-icf, so it is left out there.)
printf 'int f(int x){return x+1;}\nint main(int c,char**v){return f(c);}\n' > /tmp/f.c
base="-fno-inline -fno-inline-functions -fno-ipa-sra -fno-ipa-cp -fno-ipa-cp-clone -fno-reorder-blocks-and-partition"
for cc in "$@"; do
  extra=" -fno-ipa-icf"
  case $cc in *4.8*|*485*) extra="" ;; esac
  if $cc $base$extra -O2 -Werror -c /tmp/f.c -o /tmp/f.o 2>/tmp/err; then echo "ok   $cc"; else echo "FAIL $cc: $(head -1 /tmp/err)"; fi
done
