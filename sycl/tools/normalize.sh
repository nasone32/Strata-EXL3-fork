#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$1" && pwd); rev=$2; repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$d"
find . -name '*.yaml' -delete; rm -f dpct_report.*
find . -name '*.cpp.dp.cpp' | while read -r f; do mv "$f" "${f%.cpp.dp.cpp}.cpp"; done
n=0
while read -r f; do
  rel=${f#./}; orig=$rel; [[ $rel == *.dp.cpp ]] && orig=${rel%.dp.cpp}.cu
  if git -C "$repo" cat-file -e "$rev:$orig" 2>/dev/null && cmp -s "$f" <(git -C "$repo" show "$rev:$orig"); then
    rm "$f"; n=$((n+1))
  fi
done < <(find src include third_party -type f 2>/dev/null)
find . -type d -empty -delete
find src include -type f -exec sed -i -E 's/DPCT([0-9]{4}):[0-9]+:/DPCT\1:/' {} +
mkdir -p tools && cp "$repo/sycl/tools/fixups.py" tools/
python3 tools/fixups.py > fixups.log 2>&1 || { tail -5 fixups.log; exit 1; }
echo "$d: dropped $n unchanged files, $(find src include -type f | wc -l) remain, fixups applied: $(grep -c fixed fixups.log)"
