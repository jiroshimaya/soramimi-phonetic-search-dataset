# Reproduce Leaderboard

`leaderboard.md` に掲載している代表的な評価結果を再現するためのスクリプト群です。

細かな prompt/input の派生実験や probe スクリプトは、本家から切り離して [soramimi-phonetic-search-experiments](https://github.com/jiroshimaya/soramimi-phonetic-search-experiments) で管理します。

## インストール

プロジェクトのルートで以下を実行します。

```bash
uv pip install -e .
uv pip install --group eval
```

## 実行方法

### 現在のモデルで評価

```bash
cd reproduce_leaderboard
sh run_all.sh             # ローカルの4手法のみ（API呼び出しなし）
sh run_all.sh --with-llm  # 追加で gpt-6-luna の有料リランクを実行
```

実行ごとに新しい `runs/run-XXXXXXXX/` を作成します。過去の `results/`、
`results_small/`、leaderboard は上書きしません。Luna の結果は
`vowel_consonant_reranked_gpt-6-luna.json` に保存し、過去の4oの成績とは区別します。
この評価は `examples/basic_usage.py` の母音・子音編集距離の上位100候補を
リランクするもので、過去の LLM 用候補セットでの成績との直接比較はできません。

### 過去の評価の再現

`methods/004_llm_rerank_gpt4o_mini.py` と `005_llm_rerank_gpt4o.py`、
保存済み結果とモデル名は研究上の帰属を保持するため残しています。
[OpenAI の告知](https://developers.openai.com/api/docs/deprecations)によると
`gpt-4o` と `gpt-4o-mini` の API 終了日は **2027-01-14**、推奨移行先は
`gpt-6-luna` です。終了後に通常の API で過去のモデルを再実行することはできません。
他の旧モデルを含め、可用性を確認し、保存済みの結果を履歴として参照してください。

旧スクリプトは `results/` を上書きするため、歴史的な実行が必要でモデルを利用できる場合は、
明示的に別の一時コピーで実行してください（API 呼び出しは有料）。例:

```bash
# リポジトリのルートから。旧4o実験を保存済み結果と切り離す。
historical_dir=$(mktemp -d)
git worktree add --detach "$historical_dir" fd56b19
cd "$historical_dir"
uv sync --frozen
cd reproduce_leaderboard
uv run methods/004_llm_rerank_gpt4o_mini.py
# gpt-4o を指定する場合: uv run methods/005_llm_rerank_gpt4o.py
```

### カスタム評価

細かな派生実験やアドホックな評価は、このリポジトリではなく
[soramimi-phonetic-search-experiments](https://github.com/jiroshimaya/soramimi-phonetic-search-experiments)
またはパッケージ API を使って行ってください。

## 出力

- `results/`: full dataset の結果
- `results_small/`: small dataset の結果
- `leaderboard.small.md`: 先頭10クエリだけでの軽量版 leaderboard

現在このリポジトリに残している代表的な結果ファイルは次のとおりです。

```text
results/
├── 000_mora.json
├── 001_phoneme.json
├── 002_vowel_consonant.json
├── 003_kanasim.json
├── 004_llm_rerank_gpt4o_mini.json
├── 005_llm_rerank_gpt4o.json
├── 006_llm_rerank_gemini.json
├── 007_llm_rerank_gpt45preview.json
├── 008_llm_rerank_gpt54.json
├── 010_llm_rerank_gpt54_medium_step_by_step.json
└── 010_llm_rerank_gpt54_medium_step_by_step_cost_estimate.json
```

## 注意事項

- 評価には `baseball.json` データセットが使われます
- `--dataset_size small` を使うと、同じ単語リストのまま先頭10クエリだけで評価できます
- LLM を使う場合は `OPENAI_API_KEY` / `GEMINI_API_KEY` などの環境変数を設定してください
