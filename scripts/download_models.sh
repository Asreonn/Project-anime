#!/usr/bin/env bash
# Download the pinned model set in models.tsv into models/ (resumable).
#   scripts/download_models.sh           download what is missing, then verify
#   scripts/download_models.sh --status  show progress only
set -euo pipefail
cd "$(dirname "$0")/.."
manifest=scripts/models.tsv
dest_root=models

rows() { grep -v '^#' "$manifest"; }
complete() { # dest bytes
  [[ -f $dest_root/$1 && ! -f $dest_root/$1.aria2 && $(stat -c %s "$dest_root/$1") == "$2" ]]
}

if [[ ${1:-} == --status ]]; then
  rows | while IFS=$'\t' read -r dest bytes _ _; do
    if complete "$dest" "$bytes"; then s=OK
    elif [[ -f $dest_root/$dest ]]; then s=PARTIAL
    else s=WAITING; fi
    printf '%-8s %8s  %s\n' "$s" "$(numfmt --to=si "$bytes")" "$dest"
  done
  echo "On disk: $(du -sh "$dest_root" | cut -f1) / $(rows | awk -F'\t' '{s+=$2} END {printf "%.1f GB", s/1e9}')"
  exit
fi

list=$(mktemp)
trap 'rm -f "$list"' EXIT
wanted() { # aria2 input: every file that is not complete yet
  rows | while IFS=$'\t' read -r dest bytes sha url; do
    complete "$dest" "$bytes" && continue
    printf '%s\n  out=%s\n' "$url" "$dest"
    [[ $sha == - ]] || printf '  checksum=sha-256=%s\n' "$sha"
  done
}

# Hugging Face signs its download links for about an hour. When one expires in the
# middle of a large file aria2 gives up with 403, so ask for fresh links and resume.
for attempt in {1..12}; do
  wanted > "$list"
  [[ -s $list ]] || break
  ((attempt == 1)) || { echo "Resuming with fresh links (attempt $attempt)"; sleep 5; }
  # aria2 checks each file's SHA-256 as it completes.
  aria2c --input-file="$list" --dir="$dest_root" --continue=true --auto-file-renaming=false \
    --max-concurrent-downloads=2 --split=8 --max-connection-per-server=8 --min-split-size=16M \
    --file-allocation=none --max-tries=0 --retry-wait=10 --console-log-level=warn --summary-interval=60 || true
done

missing=0
while IFS=$'\t' read -r dest bytes _ _; do
  complete "$dest" "$bytes" || { echo "INCOMPLETE $dest"; missing=1; }
done < <(rows)
((missing)) || echo "All models present."
exit "$missing"
