# Handwritten Character Recognition and Correction — 導入と操作

[简体中文](setup.zh-CN.md) · [English](setup.en.md) · **日本語** · [概要](../README_JA.md)

<a id="structure"></a>

## 構成と資源

```text
.
├── desktop_app.py
├── camera_detect.py
├── train.py / predict.py / ablation_benchmark.py
├── src/   # CNN、分割、補正、辞書、クラウド、検査
├── checkpoints/ablation_benchmark_results.json
├── baiduocr/   # 過去の独立例
├── requirements.txt
└── docs/       # 三言語ガイドと既存画像
```

`data/`、`checkpoints/*.pth`、`baiduocr/key.txt` は無視対象です。[重みの案内](checkpoint.ja.md)に従い過去のRelease資産を検証・取得します。マニフェストのみを追跡し、重みはGit外です。

<a id="environment"></a>

## 環境と導入

検査環境はWindows／Python3.10.20、Torch2.5.1+cu121、torchvision0.20.1+cu121、OpenCV4.11.0、NumPy1.26.4です。固定依存やCUDA性能評価ではありません。

```powershell
python -m pip install -r requirements.txt
```

Tkinter・画面・カメラが必要です。学習・予測にはEMNIST取得用の容量と通信が必要です。依存版は固定されておらず、PyTorch と torchvision の組み合わせ、CUDA の混合精度 API を確認してください。

<a id="operation"></a>

## 画面操作と任意のクラウド

ルートで`python desktop_app.py`を実行し、CNN読込成功を確認します。カメラ0–3を走査し、見つからなければ0を使います。中央の正方形ROIに置き、Spaceで認識／再開、Enter/Escで再開、Cでカメラ、Bでクラウド、Qで終了です。接続が復旧したら C で一覧の次のカメラを開きます。候補が 1 台だけの場合は同じカメラを開き直します。ボタンにフォーカスがある場合、Space はそのボタンだけを操作します。

認証情報は`BAIDU_OCR_API_KEY`／`BAIDU_OCR_SECRET_KEY`、またはGit対象外の`baiduocr/key.txt`へ設定します。[key.example.txt](../baiduocr/key.example.txt)を参照してください。有効な情報があれば初期化時にトークンを取得し、有効化した認識ではROIをJPEG/Base64で百度へ送信します。認証情報なしでもローカル処理を使えます。秘密はコミットしません。

プレビュー再開、カメラ切り替え、アプリ終了、クラウド OCR の無効化で、対象フレームの送信待ち要求を取り消します。送信済みの要求は撤回できません。エラー表示には URL、認証情報、応答本文を含めません。

`camera_detect.py`は別の過去のUI・処理経路で、画面や時間を主入口の全挙動の根拠にはできません。旧画面では中央に一辺最大350画素の正方形を設定します。再接続中も `c` でカメラを切り替え、Q で終了できます。クラウド OCR の無効化、カメラ切り替え、終了、再認識の際は、前のフレームの未送信分を取り消し、遅れて届いた結果を破棄します。認識のたびに前回の分割枠を消去します。文字を検出できない場合も古い枠は残りません。

<a id="training"></a>

## 学習と過去の実験

```powershell
python train.py
python predict.py
python ablation_benchmark.py --samples 5000 --device cuda
```

[CPU 動作テスト](../tests/test_training_smoke.py)では合成データを使い、学習処理とチェックポイントの入出力に加え、損失がオーバーフローしても元の重みが保持されることを確認します。学習時は重みをバックアップしてから更新し、グラフを生成します。バックアップに失敗した場合は学習を中止します。predict はデータを取得し、グラフを表示します。先に重み・結果を保存し、[評価条件](technical-notes.ja.md#evaluation)を確認してください。旧手法を再実行しても偏りは解消しません。

バックアップを復元するときだけ `python revert_model.py` を実行します。保存・バックアップ・復元時は、出力先と同じディレクトリの一時ファイルを 62 クラスの CNN に厳密に読み込み、値が有限であることを確認してからアトミックに置き換えます。元の重みが壊れている場合はバックアップを更新せずに学習を中止します。バックアップがない場合や検証・置換に失敗した場合、復元処理は元の重みを保持し、0 以外の終了コードを返します。

`--samples` には正の整数を指定します。合成文字列に必要な文字が不足する場合は、不足したクラスを表示し、単一文字の結果のみを保存します。評価が成功した場合のみ `checkpoints/ablation_benchmark_latest.json` を更新します。重みの欠落、破損、非互換の場合は終了コード 1 を返します。結果を読む前に終了コードを確認してください。過去の JSON は保持します。

<a id="checks"></a>

## オフライン検査と切り分け

```powershell
python src/test_segmentation.py
python src/test_new_patterns.py
python -B -m unittest discover -s tests -v
```

最初の 2 本は分割 18 件と人工的な確率分布 7 件を検査します。最後のコマンドは合成データとローカルのテスト用データで 68 件のテストを実行します。カメラ、公開済みの重み、クラウド認証情報は不要です。認識精度の評価には使いません。

| 現象 | 確認 |
| :--- | :--- |
| 初期化エラー | 対応するHandwrittenCNN重みを用意します。欠落・破損は停止し、無作為推論を行いません。 |
| 誤補正 | 分割順、全体高さ、書式判定、辞書外の名前。 |
| 二値画像の白黒が逆に見える | デスクトップ版では分割用の黒地に白文字のマスクを反転して表示します。同じフレームの固定領域で比較してください。 |
| 表示まで遅い | 同一ワーカー内のCNN・クラウド、80 ms確認、実機性能。固定時間ではありません。 |
| 新環境で学習失敗 | Torch／torchvision、scheduler、ダウンロード、Windows多重プロセス。 |

次のコマンドで[信頼性テスト](../tests/test_reliability.py)12件と[ダウンロード処理のテスト](../tests/test_checkpoint_download.py)6件を実行します。後者はメモリ上の模擬応答を使い、GitHubに接続せずにサイズとハッシュの照合や既存ファイルの保護を検証します。

```powershell
python -B -m unittest discover -s tests -v
```
