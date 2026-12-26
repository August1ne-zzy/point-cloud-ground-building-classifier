# 東京の一部を対象とした 3D 都市モデルと地面判定の改善

大学の 5 人チーム **team.orange** で、格子状の標高データから東京の一部を立体化しました。私はもう 1 人のメンバーと **地面判定** を担当しました。特に、欠測点をどう補うかによって、離れた点まで地面と建物の判定が変わる問題に取り組みました。

[判定コード](pointcloud/classifier.py)　·　[欠測点を使った実験](demo/queue.py)　·　[操作できる図](docs/queue-demo.html)　·　[テスト](tests/test_demo.py)

![横 73 列、縦 55 行の合成格子で地面と建物を分類し、三角形で表した架空の街区](docs/district.png)

**公開用の合成街区**　緑は地面、橙は建物、赤茶は両方を含む境界の面です。図は [4,015 点の架空の格子](demo/scene.py)から生成しました。東京の実測データは含みません。

## 欠けた 1 点を補うと、なぜ離れた点まで変わるのか

下の 8 点で、B の高さだけが分からないとします。通常モード（`plain`）では、地面から隣へ進むときに高さが **1.3 以上** 上がると建物と判定します。地面と建物を別々のキューで処理し、最初に付けたラベルを維持します。

| 1 列目 | 2 列目 | 3 列目 | 4 列目 |
| :---: | :---: | :---: | :---: |
| **A**　20 | **B**　欠測 | **C**　22 | **D**　22 |
| **E**　20 | **F**　20 | **G**　22 | **H**　22 |

B は上端にあるため、4 近傍のうち 3 点、8 近傍のうち 5 点から平均を取れます。B を補ってから判定すると、平均値のわずかな差で C への上り幅が閾値をまたぎます。

| B の扱い | B の高さ | B から C への上り幅 | C・D・G・H の判定 | B 以外で変わった点 |
|---|---:|---:|---|---:|
| 欠測のまま | — | — | 建物 | 基準 |
| 4 近傍の平均 | 約 20.667 | 約 1.333 | 建物 | 0 / 7 |
| 8 近傍の平均 | 20.8 | 1.2 | 地面 | 4 / 7 |

B が欠測なら、地面の F から G に進むときに 2 上がって建物になります。一方、B を 20.8 にすると A → B → C の順で地面が広がります。平らな部分では同じ判定が続くため、C に続く D・G・H まで変わります。

**実装で工夫した点**　判定中に推定値を次々と使わず、補完を独立した処理にしました。まず欠測のまま分類し、必要な場合だけ [`fill`](pointcloud/completion.py) で周囲 8 点のうち有効な点の過半数、かつ標準で 3 票以上を得たクラスの高さを平均します。補った点は次の投票に使わず、判定済みの点も書き換えません。

[操作できる図を開く](docs/queue-demo.html) → GitHub の **Download raw file** で HTML を保存し、ブラウザーで開いてください。上の例でキューの順番を追い、点を選ぶと判定元と高低差が分かります。日本語・中国語に対応し、オフラインで動きます。

## 担当した処理とチームでの分担

- **地面判定**　[座標の索引と高低差・角度の計算](pointcloud/spatial.py)を[判定処理](pointcloud/classifier.py)から分け、入力ごとに処理が完結するようにしました。重複座標や不正な数値を検出し、キューの順序と欠測の扱いを[回帰テスト](tests/test_classifier.py)で確認しています。
- **モデルへの接続**　地面判定の出力を後段のデータ削減・立体化へ渡します。チームではこれらを別のメンバーが担当しました。公開例では[三角形の生成・削減](pointcloud/reduction.py)から [VRML 出力とプレビュー](pointcloud/model.py)までを試せます。
- **生成 AI の活用**　処理の整理、テストの作成、合成データと説明用の図の制作に生成 AI を活用しました。共同制作したコードの担当者に関する注記は [市街地用](Ground_detect_city.py)と[平地用](Ground_detect_plain.py)の入口に残しています。

## 手元で再現する

Python 3.12 で動作確認しました。リポジトリ直下で実行します。次の 3 つは標準ライブラリだけで動きます。

```sh
python -m demo.queue
python scripts/smoke_check.py
python -m demo --export district.txt
```

1. 最初のコマンドで、上の比較結果と変化した点の名前を表示します。
2. [7 × 7 の合成格子](examples/synthetic-grid.dat)で `city` と `plain` の両方を確認します。いずれも地面 40 点、建物 9 点です。
3. 冒頭の合成街区を分類し、市街地モードの結果を新しいファイルに保存します。地面 2,453 点、建物 1,550 点、欠測 12 点です。既存ファイルは上書きしません。

```sh
python -m pointcloud mesh district.txt district.wrl --reduce
python -m pip install -r requirements.txt
python -m pointcloud preview district.txt district.png
python -m unittest discover -v
```

立体化すると 7,700 面になり、平らで同じクラスの領域を削減すると 6,882 面になります。PNG の生成には Matplotlib が必要です。オプションの依存関係が必要なテストは、未導入の場合にスキップされることがあります。

<details>
<summary>入出力形式と判定の前提</summary>

- [コマンド一覧](pointcloud/cli.py)は `python -m pointcloud --help` でも確認できます。[小さな入力例](examples/README.md)も用意しています。
- 入力は 1 行ごとに `x y z`、出力は `x y z label`。ラベルは `0` が欠測、`1` が地面、`3` が建物です。欠測の高さは `-9999.99` です。
- 判定は XY を整数に変換して上下左右の隣接点を探します。補完とメッシュ生成には整数の単位格子が必要です。任意の点群には事前の格子化が必要です。
- `plain` は高低差、`city` は高低差と傾きで判定します。`city` では反対側の点の高さが欠測でも、その点が存在すれば角度計算に元の値が入るため、欠測境界での結果には注意が必要です。
- ここで検証したのは合成格子での動作と補完の影響です。実測地形での正解率は未評価です。[評価処理](pointcloud/evaluation.py)には、同じ座標と標高を持つ独立した正解ラベルが必要です。

</details>

**English** · Five-person university project on 3D urban modeling in Tokyo. I shared responsibility for ground classification with one teammate. The runnable examples use fictional elevation grids to show how filling a single missing height can change labels across a flat area.
