#!/bin/sh
set -eu

# Current evaluations go into a fresh directory, never archived leaderboard results.
with_llm=false
case "${1:-}" in
    "") ;;
    --with-llm) with_llm=true ;;
    *) echo "Usage: sh run_all.sh [--with-llm]" >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then
    echo "Usage: sh run_all.sh [--with-llm]" >&2
    exit 2
fi
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
mkdir -p reproduce_leaderboard/runs
output_dir=$(mktemp -d "$root/reproduce_leaderboard/runs/run-XXXXXXXX")
echo "Output: $output_dir"

for method in mora phoneme vowel_consonant kanasim; do
    ratio=0.5
    if [ "$method" = kanasim ]; then ratio=0.8; fi
    uv run examples/basic_usage.py --rank_func "$method" --vowel_ratio "$ratio" \
        --output_file_path "$output_dir/$method.json"
done

if [ "$with_llm" = true ]; then
    # Explicit opt-in: makes paid OpenAI requests using the current default.
    uv run examples/basic_usage.py --rerank --rerank_model_name gpt-6-luna \
        --output_file_path "$output_dir/vowel_consonant_reranked_gpt-6-luna.json"
fi
echo "Done! Results: $output_dir"
