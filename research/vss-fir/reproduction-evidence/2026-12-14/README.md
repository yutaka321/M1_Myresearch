# 12/14 15:00 JST 再現性確認

09:00枠で使えなかった指定のCodexクラウド M1_Myresearch に接続し、研究ブランチの `271138e8f2dca68c632d506bb018bad144672e1b` を取得。火曜ゼミ前の再現確認として、既存の研究コードと設定で再実行した。

- 依存11件のimportと原本・Optuna版2ファイルの構文を検査。
- 500 Hzの静的シミュレーションを[既存の5周波数比較](../../../stage1/evidence/frequency-sweep/results.json)の同じ周波数と照合。乱数なし。
- 係数0.80の[一次反射不一致試験](../../plant-mismatch.md)を再実行。半径2 m、10スピーカー、各ゾーン8制御点・未使用8点、4 kHz、128タップ、1.92秒で0.28 m移動。シード20261251・20261261・20261271・20261281、上限2.0・0.25、真値一致・直接音・真値圧力による残差補正を維持した。各条件120ブロック。

## 実行コマンド

リポジトリルートで、各ランナーの出力先には新規ディレクトリを指定する。

```sh
PY=/workspace/scratch/m1-stage1/venv310/bin/python
OUT=/workspace/scratch/m1-reproduce-20261214-1500
mkdir -p "$OUT"
"$PY" research/stage1/run.py --timeout 60 "$OUT/environment" research/stage1/check_environment.py
"$PY" research/stage1/run.py --timeout 60 "$OUT/500hz" research/stage1/simulate.py --frequency-hz 500
"$PY" research/stage1/run.py --timeout 300 "$OUT/mismatch" research/vss-fir/plant_mismatch.py \
  research/vss-fir/reflection-evidence/trace.json.gz "$OUT/trace.json.gz" "$OUT/comparison.svg" \
  --reflection-coefficient 0.8
```

実行時は外側のシェルを `flock -n "$OUT/run.lock"` で排他した。実行時刻・環境・ライブラリ・SHA・終了ステータスは各run JSONを参照。

## 結果

Python 3.10.22。依存確認・500 Hz・反射不一致はすべて終了コード0、標準エラーは空。所要時間は順に3.527秒、0.516秒、64.849秒。

- 500 Hzの結果は保存済みケースと完全一致。基準法と圧力マッチングのACは3.333663→14.497833 dB、BZ NMSEは0→0.024950、DZ平均二乗振幅は0.167289→0.011640、最大ゲインは1.000000→0.796760。
- 係数0.80の再実行は24ケース、計2,880ブロック。圧縮トレースと比較SVGが過去のファイルとバイト単位で一致した。真値損失増加は直接音モデルで上限2.0が4/480、0.25が1/480。真値一致と残差補正はいずれも両上限で0/480。トレース・図の複製を省き、[既存の図](../../mismatch-evidence/reflection-080.svg)と[既存トレース](../../mismatch-evidence/reflection-080.json.gz)を参照する。照合結果は [verification.txt](verification.txt)。
- 同じ条件での数値再現を確認した。物理実測、音声PESQ、観測雑音・遅延付き補正は未検証。火曜ゼミの指摘を確認した後、同じ4入力で雑音と遅延を一因子ずつ入れる検証から再開する。
