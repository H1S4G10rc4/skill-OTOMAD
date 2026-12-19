# 標準の制作環境と実行順

通常は Python 3.11、NumPy・SciPy、Mido、Pillow、FFmpeg を使う。DAWやGUIの導入は不要。指定されたソフト、既存プロジェクト、標準環境で音が破綻する場合だけ別手段を検討する。作業は案件ルートで行う。スキル本体の横で音源を管理しない。

## 最初の一回

Windows PowerShell の例。S は今回読み込んだ SKILL.md の親フォルダ。通常の配置以外はここだけ実際の場所に変更する。新しいシェルでは変数を設定し直す。既存環境で依存がそろう場合はその Python を使う。

~~~powershell
$S = Join-Path $HOME '.codex/skills/otomad'
$env:PYTHONUTF8 = '1'
$py = Join-Path $PWD 'work/oto-env/Scripts/python.exe'
if (!(Test-Path -LiteralPath $py)) { python -m venv work/oto-env }
& $py -m pip install --only-binary=:all: -r "$S/requirements.txt"
& $py -m pip check
& $py "$S/tests/smoke.py"
$ff = & $py -c "import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())"
$env:FFMPEG_BINARY = $ff
~~~

各コマンドの終了コードを確認する。初回テストは合成音と色面を一時生成し、音高、MIDI往復、テンポ変化、部分伸縮、禁止範囲、WAV・MP3・MP4を検査する。末尾の OK を確認。macOS・Linux は python3 -m venv work/oto-env と work/oto-env/bin/python を使い、各スクリプトの引数は同じ。FFmpeg が既にあればパスを直接指定できる。オフラインで依存が足りるなら再インストール不要。

## 取り込みと候補出し

下のファイル名や時刻は例。音声の基準を最初の音声ストリームにする前に、別言語やボーカル単独のトラックも確認する。MP3の先頭や動画の音声開始位置を聴き、以後の編集は同じデコード結果で統一する。

~~~powershell
& $ff -n -i "music.mp3" -map 0:a:0 -vn -ar 48000 -ac 2 -c:a pcm_f32le work/music.wav
& $ff -n -i "source.mp4" -map 0:a:0 -vn -ar 48000 -ac 2 -c:a pcm_f32le work/voice.wav
& $py "$S/scripts/otomad.py" scan work/music.wav
& $ff -n -ss 12 -t 6 -i work/music.wav -af "atempo=0.75" work/slow.wav
~~~

- 拍が出たら [MIDIの準備](midi.md) へ。拍の推定値、原曲の強拍、実際に使う譜面を照合する。固定テンポのラフ採譜には draft.py、ガイドの読み書きと試聴には score.py を使う。
- 声は台本や字幕から候補を絞り、左右の原音で確認する。台本なしで長尺なら必要に応じて専用環境に faster-whisper を追加し、ローカルの WhisperModel("small", device="cpu", compute_type="int8") で transcribe(path, language="ja", word_timestamps=True) を実行する。初回はモデル取得が必要。返った segments を反復して start、end、text を記録。ささやき、擬音、笑いや無音扱いの部分は別途聴く。音声を外部にアップロードしない。
- [編集表の書式](tools.md) で work/plan.json を作る。music は music.wav、cuts は voice.wav のように編集表の位置から参照。全編の前に難所だけの短い試作を出す。区間を切った場合は原曲秒と拍の原点を再設定する。

## 音を組む

~~~powershell
& $py "$S/scripts/otomad.py" reel work/plan.json work/reel01
& $py "$S/scripts/otomad.py" render work/plan.json work/mix01
& $py "$S/scripts/finish.py" mix work/plan.json work/mix01 work/print01 --voice 0 --drive 0
& $py "$S/scripts/finish.py" mix work/plan.json work/mix01 work/compare01 --dry
~~~

- reel.wav で候補を聴き、preview.wav と各声部でタイミングを直す。cues.json の警告、出典の重複、意図しない語尾切れを点検。編集表を変えたら必ず空の別フォルダに render し直し、その表と対になる出力を mix へ渡す。
- finish.py は元の録音と各声部を再合成する。talk・sing・answer に軽い低域整理、明瞭度の調整、圧縮を適用。raw・perc はその処理を通さない。--dry は声の処理を切って比較する。--voice は3声部共通の追加dB。特定の単語だけ沈む場合は表の db や素材を直す。--drive は合算後のリミッター前のdB。上げすぎてキックや子音が潰れたら戻す。
- master.wav は48 kHz・24 bit、master.mp3 は320 kbps。meter.txt の統合値とピークを比較する。圧縮後にピークが超過したらゲインやリミッター上限を下げて再出力する。音量をそろえた試聴で最終版を選ぶ。素材が極端に小さいときはノイズごと上げる前に別テイクを探す。

## 映像も作る場合

work/art.json に背景と各素材の絵を指定する。パスは表の位置からの相対パス。キーの優先順は cut 名、part 名、背景。例では ka の絵が sing の共通設定より優先される。

~~~json
{"background":"back.png","images":{"sing":"lead.png","ka":"mouth.png","answer":"side.png","perc":"tap.png"}}
~~~

~~~powershell
& $py "$S/scripts/picture.py" work/mix01/cues.json work/art.json work/rough.mp4 --width 640 --fps 30
& $py "$S/scripts/picture.py" work/mix01/cues.json work/art.json work/picture.mp4 --width 1920 --fps 60
& $py "$S/scripts/finish.py" mux work/picture.mp4 work/print01/master.wav work/final.mp4
& $ff -n -ss 10 -i work/final.mp4 -frames:v 1 work/frame10.png
~~~

picture.py は16対9の中央切り抜き、発音や変速点のズーム、返しの小窓を確認する仮組み用。絵の焦点と安全範囲を事前に調整する。仮組みを確認してから案件内にスクリプトを複製し、区間別の構図、色、停止、素材映像の差し込みを [映像と検品](video-qc.md) に従い追加する。処理済みの映像はH.264・yuv420pを用意。mux は映像をそのまま使い、WAVをAAC化して両ストリームを全編デコードする。音の尺で末尾を切り捨てないので、フレーム数と同期の確認も行う。完成品だけを指定先へコピーし、内部のパスを含む編集表は作業用に残す。
