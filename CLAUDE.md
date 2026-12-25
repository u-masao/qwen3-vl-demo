# CLAUDE.md

このファイルは、このリポジトリで作業する [Claude Code](https://claude.com/claude-code) 向けのガイダンスです。

## プロジェクト概要

合成データだけで **パーソナライズ画像検索**（テキスト＝ペルソナ名 → 画像）を学習させる
一気通貫デモ。FLUX.2-klein で画像を生成し、潜在嗜好モデル（`preference.py`）の argmax-appeal で
各画像にペルソナ名を自動ラベルする。`(ペルソナ名, 画像)` ペアで Qwen3-VL-Embedding-2B を
ファインチューニングし、Qwen3-VL-Reranker-2B で 2 段階検索を行い、さらに知識蒸留で
リランカー／嗜好モデルの知識を高速な埋め込み（bi-encoder）へ降ろす。

詳細設計は `docs/`（日本語）: [architecture.md](docs/architecture.md) /
[specification.md](docs/specification.md) / [how-it-works.md](docs/how-it-works.md)。
英語 README は [README.md](README.md)、日本語版は [README.ja.md](README.ja.md)。

## よく使うコマンド

パッケージ管理は [`uv`](https://docs.astral.sh/uv/)。**Python は必ず `uv run python` で実行する**
（`python3` 直叩きは仮想環境の依存解決を外す）。

```bash
uv sync                 # 依存インストール（GPU は uv sync --extra gpu で flash-attn）
make smoke              # CPU のみの一気通貫配線確認（GPU 不要・数値は無意味）
make test               # pytest（純 Python のみ・GPU 不要）
make lint               # ruff check
uv run ruff format src app.py tests   # 整形
make all                # フル GPU パイプライン（下記ステージを順に実行）
uv run python app.py    # Gradio ビューア（:7860）
make mlflow_ui          # MLflow UI（:5000）
```

単体テストは 1 ファイル指定で `uv run pytest tests/test_xxx.py` のように回す。

## パイプライン（8 ステージ）

各ステージは `python -m qwen3vl_demo.<module>` の CLI として単体実行でき、Makefile（手軽）と
DVC（依存追跡つき再現）の 2 通りで束ねる。`make all` の順序:

1. `generate_data` — FLUX.2-klein で画像生成 → `data/{train,eval}`
2. `evaluate --label base` — ベース埋め込みの検索精度 → `metrics_base.json`
3. `train` — 埋め込み FT（MNRL）→ `outputs/model/`
4. `evaluate --finetuned` — FT 後精度 → `metrics_finetuned.json`
5. `train_reranker` — リランカー FT（ハードネガティブマイニング＋BCE）→ `outputs/reranker/`
6. `rerank` — 6 パターン評価（埋め込み{base,ft}×リランカー{base,ft,none}）→ `rerank_metrics.json`
7. `distill` — 知識蒸留（teacher → student 埋め込み）→ `outputs/model_distilled/`
8. `evaluate --label distilled` — 蒸留後精度 → `metrics_distilled.json`

知識蒸留（`distill.py`）の teacher は 2 種類: `reranker`（cross→bi, MarginMSELoss）と
`oracle`（嗜好モデルの soft label, CoSENTLoss・teacher モデル不要）。DVC では `distill_variants`
を `foreach` で展開し、variant ごとに独立キャッシュした `distill@<name>` / `eval_distill@<name>`
ステージ（出力 `outputs/distill_<name>`、`metrics_distill_<name>.json`）を回す。

## 設定とプロファイル

設定はすべて `params*.yaml` に集約し `config.py` が dataclass にマップする。プロファイルは
`params_<name>.yaml`（`default`＝本番GPU / `smoke`＝CPU配線確認 / `flux`＝fp8画像生成）で、
有効プロファイルは `params.yaml`。切り替えは `make use-default|use-smoke|use-flux`
（`params_<x>.yaml` を `params.yaml` にコピー）。直接実行は `--profile <name>`、個別値は
`--epochs` 等の CLI オーバーライドで上書きする。

### DVC の依存粒度（cmd 埋め込み方式・重要）

`dvc.yaml` の各ステージは `cmd` 内で `${...}` 展開して**自分が使う設定値だけ**を CLI に渡す。
DVC は展開後の cmd を `dvc.lock` に記録するため、**cmd 文字列の変化そのものが依存**になる。
そのため `dvc.yaml` に `params:` 宣言は書かない（二重管理回避）。設定を追加するときは
`config.py`（CLI 引数）→ `params_*.yaml` → `dvc.yaml` の cmd の順で一貫させる。
実験管理は MLflow が担う（Issue #8 の方針）。

## 実験管理（MLflow）

`tracking.py` 経由で `generate_data` / `evaluate` / `rerank` / `train` / `distill` を記録する。
バックエンドは SQLite（`mlflow.db`）。CLI 1 実行 = 1 run。起動引数 `args.*`・解決後設定 `cfg.*`・
メトリクス・所要時間・ピーク VRAM・学習曲線・System Metrics を残す。`mlflow.db` / `mlflow/` は
VCS 非追跡。

## VRAM 制約（WSL2 / RTX 4060 Ti 16GB）

既定は 16GB GPU 向けに調整（bf16・勾配チェックポイント・小バッチ・`max_pixels` で画像トークン抑制）。
**2 モデルを同時ロードすると共有メモリへ退避（spill）して激遅化する**ため、rerank / train_reranker /
distill は **1 モデルずつロード→解放**する設計。distill のリランカー採点はチャンク分割して
バッチ間で `torch.cuda.empty_cache()` する（Issue #25）。OOM 時の調整順は
`per_device_batch_size` → `max_pixels` → `image_size` を下げる。

## 規約

- コメント・docstring は **日本語**で書く（既存ファイルに合わせる）。「なぜ」を非自明な箇所に残す。
- 純 Python ロジック（キャプション生成・設定読込・スタブ画像・負例マイニング・蒸留の行構築など）には
  GPU 不要の単体テストを追加する（`tests/` 参照）。GPU/モデルコードは CI 対象外。
- 挙動・設定を変えたら `README*` と `docs/` の該当ファイルを更新する。
- 実験結果は `docs/experiments/` にレポートとして残す。
- PR を出す前に `make lint` / `make test` を通し、配線に触れたら `make smoke` を確認する。
