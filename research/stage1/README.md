# 第1段階の研究環境

対象は `research/theoretical-vss-202612` の基準コミット `dc210a7d40526c7349005808b55e51362ff49d80`。既存の原本、Optuna 実験、依存定義、Actions はその場所から参照する。

| 場所 | 用途 |
|---|---|
| `AGENTS.md` | 研究目的、比較、保護、記録のルール |
| `research/2026-12-09/` | 因果ブロック勾配、厳密直線探索、ゲイン制約付き射影 VSS の既存検証 |
| `research/stage1/` | 環境チェック、独立シミュレーション、実行ラッパー |
| `research/stage1/runs/` | 作業時の生成物。実行単位のディレクトリを分けて Git 管理外に保存 |
| `research/stage1/evidence/` | 今回保存した実行記録と既存実験の再実行結果 |

## 既存コードと依存関係

- 原本は NumPy、SciPy、Matplotlib、pyroomacoustics、japanize_matplotlib、pesq、mir_eval を直接使用する。室寸法は 10 × 8 × 4 m、標本化周波数は 4 kHz、スピーカー半径はコード上 2 m（直前のコメントは 3 m）、マイク円半径は 0.2 m。2つのゾーンの中心間距離は 0.8 m。非定常条件では30秒後に両ゾーンが y 方向へ 0.28 m 移動する。RIR は `ShoeBox(max_order=0)` で計算し、入力雑音は seed 42。原本はトップレベルから処理し、図を保存し `plt.show()` を呼ぶ。
- Optuna 版は NumPy、SciPy、pyroomacoustics、pesq、mir_eval、Optuna を直接使用する。既存の `requirements.txt` には pandas、openpyxl、pystoi も含まれるので、環境チェックでは全11個を確認する。NumPy 2.1.1、SciPy 1.14.1、pyroomacoustics 0.8.6、pesq 0.0.4、mir_eval 0.8.2 は原本の依存ファイルどおり。
- `pyroomacoustics==0.8.6` と `pesq==0.0.4` はこの Linux 環境でソースからビルドした。CPython 3.12 では `distutils` が標準ライブラリから削除されており、これを参照する japanize_matplotlib 用に setuptools を環境に含める。Python ソースの構文検査と依存 import は原本の全処理を実行せずに行う。

## 再実行

Linux の Git チェックアウトのルートで、利用したい Python 3.10 または 3.12 を選んで実行する。C/C++ コンパイラと Python 開発用ヘッダーが必要。2環境を共存させる場合は仮想環境名とログ名を別々に指定する。

```sh
python3.12 -m venv venv/stage1-312
PY=venv/stage1-312/bin/python
CC=gcc CXX=g++ CFLAGS=-O1 CXXFLAGS=-O1 "$PY" -m pip install -r requirements.txt 'setuptools<82'
"$PY" -m pip check
"$PY" research/stage1/run.py research/stage1/runs/imports-312 research/stage1/check_environment.py
"$PY" research/stage1/run.py research/stage1/runs/sim-312 research/stage1/simulate.py --frequency-hz 500
```

`run.py` は新規ディレクトリを要求し、各実行の標準出力・標準エラーと `run.json` を保存する。実行時間は子プロセスの起動から終了までで、仮想環境作成や依存インストールの時間は含まない。Python・全導入パッケージのバージョン、基準コミットと作業ツリー状態、対象スクリプトの SHA-256、コマンド、終了コードを記録する。子プロセスの失敗は終了コードを伝播し、タイムアウトは124を返す。ランナー自体が強制終了された場合は、完了記録の欠落を検知し、標準出力・標準エラーを回収する。

## 簡易シミュレーション

原本の移動前の配置を使い、半径2 mの円上にスピーカー10台、半径0.2 mの円上に各ゾーン8本のマイクを配置した。反射・雑音なしの RIR から 500 Hz の複素伝達行列を作る。基準法はスピーカー番号5（0始まり）の単独駆動。正則化付き圧力マッチングでは、明ゾーンでその基準音場を目標とし、暗ゾーンの目標はゼロとする。目的関数は両ゾーンの誤差二乗和に `0.001 × ||w||²` を加えたもの。固定モデルで乱数を使わない。

音響コントラストは `10 log10(明ゾーン平均二乗振幅 / 暗ゾーン平均二乗振幅)`、明ゾーン NMSE は目標に対する誤差エネルギー比。評価点は設計に用いた16点と同じ。単一周波数の数値実験のため、空間全体の性能、非定常 VSS の収束、PESQ/SDR、物理実測は評価範囲外とした。

## GitHub Actions の次の作業

1. 既存の `optimize.yml` は手動起動、Python 3.10、既定100試行、ジョブ上限350分。サマリー JSON・試行 CSV・SQLite を `always()` でアップロードする。第2段階では独立した短時間の検証ジョブを設計する。
2. Python 3.10/3.12 で `pip check`、import・構文検査、数値実験を手動起動できるようにし、専用の短いジョブ上限を設定する。C/C++ コンパイラ、依存の解決結果、ソースビルドのキャッシュキーを明示する。実験ログは成功・失敗ともアップロードし、ジョブの失敗ステータスも保つ。
3. 手動実行の所要時間・利用枠を確認してから、火曜ゼミの時刻とタイムゾーンに合わせて起動時刻を決める。GitHub のスケジュール起動は既定ブランチのワークフローが前提なので、既定ブランチの変更が許可されるまでは手動で研究ブランチを選ぶ。
4. 同じ RIR と分離した評価点で、基準法、圧力マッチング、射影 VSS を比較する。次いで 0.28 m 移動と複数周波数を追加し、音響コントラスト、明ゾーン誤差、ゲイン制約、収束時間を記録する。

## 今回の確認記録

- CPython 3.10.22 と 3.12.14 の各仮想環境で既存の全依存をインストールし、`pip check`、全11モジュールの import、既存 Python スクリプト2本の構文検査に成功した。3.10 は GCC/G++ 14.2.0 を既定で使用。3.12 は初回 `pip install -r requirements.txt 'setuptools<82'` で `clang` と `clang++` が見つからず2件のビルドに失敗し、上の GCC/G++ 指定で再実行して成功した。3.10 の導入時はホームへのシンボリックリンク作成に失敗したため、`/workspace/scratch/m1-stage1/python/` 配下の実行ファイルから仮想環境を作成した。初回 import の Fontconfig キャッシュ警告は、実行別の `XDG_CACHE_HOME` を設定した再実行で解消した。
- 比較に使った 500 Hz の音響コントラストは 3.333663 dB から 14.497833 dB に変化した。明ゾーン NMSE は 0 から 0.024950、暗ゾーン平均二乗振幅は 0.167289 から 0.011640、最大ゲインは 1 から 0.796760、正則化目的関数は 1.339315 から 0.166165。実行は 3.10 で約 0.519 秒、3.12 で約 0.569 秒で、結果 JSON の数値は一致した。
- `evidence/stage1-runs.json` に、上記のコマンド、全バージョン、時間、標準出力と標準エラーを保存した。ナイキスト周波数 2000 Hz を入力した意図的な失敗（終了コード2）と、0.05秒制限でのタイムアウト（終了コード124）の記録も含む。
- Node.js v24.22.3 で `node research/2026-12-09/causal_block_gradient.js` と `node research/2026-12-09/projected_vss.js` を再実行した。前者は移動量 0 m / 0.28 m で勾配方向の相対誤差が約 4.34e-8 / 5.04e-9。後者は移動量2条件 × 5周波数で損失増加違反0件、音響コントラスト約 12.06–19.02 dB。両方の標準出力を `evidence/` に保存した。

## 第2段階の手動実験ワークフロー

`.github/workflows/research-experiment.yml` は `workflow_dispatch` 専用。研究ブランチ `research/theoretical-vss-202612` を指定すると、Ubuntu 24.04 と Python 3.10 で依存のインストール、`pip check`、import・構文検査、圧力マッチングを順に実行する。周波数の既定値は 500 Hz。シミュレーションは乱数を使わず、seed を JSON の `null` として記録する。

仮説は、周波数500 Hzの直接音モデルで、正則化付き圧力マッチングが単一スピーカー駆動より正則化目的関数を下げること。配置、目標音場、評価点を固定し、上記の基準法と比較する。実行時には、有限の16×10伝達行列が得られ、目的関数が基準を許容誤差以上に超えないことを検査する。

- ジョブ上限10分、pip インストール上限330秒（停止シグナルから15秒で強制終了）、環境確認・数値実験はそれぞれ子プロセス上限60秒。共通の concurrency グループで同時実行を防ぎ、実行中のジョブは新しい要求で取り消さない。GitHub は同じグループの待機中の実行を新しい要求で置き換える場合がある。
- GitHub トークンは `contents: read`。チェックアウトの認証情報を Git 設定に保存しない。
- Artifact 名は `m1-research-<run_id>-<attempt>`、保持期間は7日。要求 SHA・UTC 時刻・周波数・seed は `request.json`、ステップの状態は `outcomes.json`、依存導入の出力は `install.txt` に保存する。各 Python 実行の SHA・実行時間・依存バージョン・終了コードは `run.json`、実験条件と数値は `stdout.txt` の JSON、エラーは `stderr.txt` に含まれる。
- 実験失敗や子プロセスのタイムアウトでもジョブは失敗扱いとし、`always()` でその時点までの記録をアップロードする。依存導入で停止した場合は数値結果が生成されない。ジョブ自体の強制停止やランナー喪失時は Artifact のアップロードを保証できない。チェックアウトや Python セットアップ自体の診断は GitHub のステップログも参照する。

### GitHub 上での実行条件

GitHub の [手動実行の公式手順](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) では、`workflow_dispatch` を起動するために、そのワークフローが既定ブランチに存在し、実行者にリポジトリの書き込み権限が必要とされる。このリポジトリの既定ブランチは `main`。研究用ブランチへの push だけではこの新規ワークフローを起動できない。既定ブランチにすでにある `optimize.yml` は別の実験を実行する。

プロジェクトの承認を得て両ブランチにワークフローを反映し、Actions と使用アクションの許可・ランナー利用枠を確認した後、Actions 画面の **Run workflow** で研究用ブランチを選ぶ。CLI では以下に相当する。

```sh
gh workflow run research-experiment.yml \
  --repo yutaka321/M1_Myresearch \
  --ref research/theoretical-vss-202612 -f frequency_hz=500
```

既定ブランチを保護したまま進める間は、上記の隔離環境と `run.py` で同じ Python 実験を再実行し、研究ブランチ側に記録を残す。

### 第2段階のローカル検証

`actionlint 1.7.7` と各シェルステップの `bash -n` を通過。Python 3.10.22 の隔離環境で YAML 内の依存導入・確認・実験コマンドを実行した。500 Hz は終了コード0、2000 Hz の入力エラーは2、検証時だけ上限を0.05秒に短縮した試験は124。毎回 `request.json`、ステップ状態、実験の終了コードと標準出力・標準エラーが生成された。500 Hz のコントラストは基準3.333663 dB、圧力マッチング14.497833 dBで、第1段階の数値と一致した。GitHub ホスト上の実行と Artifact アップロードは未検証。
