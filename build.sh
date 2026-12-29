#!/bin/sh
set -eu
cd "$(dirname "$0")"
rev=af870e0e46e02c64818d02db221040cc06d4aafc
dir=vendor/snes9x
if ! [ -d "$dir/.git" ]; then
  git init -q "$dir"
fi
if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$dir" fetch --depth 1 https://github.com/libretro/snes9x.git "$rev"
  git -C "$dir" checkout --detach FETCH_HEAD
fi
if [ "$(git -C "$dir" rev-parse HEAD)" != "$rev" ]; then
  echo "Révision de Snes9x inattendue dans $dir." >&2
  exit 1
fi
make -C "$dir/libretro" -j"${JOBS:-4}"
if [ "$(uname)" = Darwin ]; then
  lib=snes9x_libretro.dylib
  opt="-undefined dynamic_lookup"
else
  lib=snes9x_libretro.so
  opt=""
fi
test -s "$dir/libretro/$lib"
c++ -O3 -std=c++17 -fPIC -I"$dir/libretro" -shared bridge.cpp $opt -o bridge.so.tmp
mv bridge.so.tmp bridge.so
