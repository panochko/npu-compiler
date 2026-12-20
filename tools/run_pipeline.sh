#!/usr/bin/env bash
# Полный конвейер: данные -> обучение -> ONNX -> компиляция -> симулятор -> сверка с CPU -> отчёт.
#
#   tools/run_pipeline.sh mnist [download]   настоящий MNIST (из data/mnist или с зеркал при `download`)
#   tools/run_pipeline.sh digits             офлайн-набор 8x8 из scikit-learn (проверка без сети, НЕ MNIST)
#
# Результат: docs/results-<набор>.md
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:-mnist}"
case "$SRC" in
  mnist)  HIDDEN="128,64"; EPOCHS=10; BATCH=64 ;;
  digits) HIDDEN="48,32";  EPOCHS=25; BATCH=16 ;;
  *) echo "usage: $0 mnist [download] | digits" >&2; exit 2 ;;
esac

DATA="data/$SRC"
MODEL="models/${SRC}_mlp.onnx"
NPU=./target/release/npu
mkdir -p "$DATA" models build docs

echo "== 1/5 build"
cargo build --release

echo "== 2/5 data ($SRC)"
if [ "$SRC" = "mnist" ]; then
  EXTRA=()
  [ "${2:-}" = "download" ] && EXTRA=(--download)
  python3 tools/prepare_data.py --source mnist --mnist-dir data/mnist --out "$DATA" "${EXTRA[@]}"
else
  python3 tools/prepare_data.py --source digits --out "$DATA"
fi

echo "== 3/5 train MLP $HIDDEN"
python3 tools/train_mlp.py --train "$DATA/train.npud" --test "$DATA/test.npud" \
  --hidden "$HIDDEN" --epochs "$EPOCHS" --out "$MODEL"

echo "== 4/5 compile + simulate + compare with CPU reference"
"$NPU" compile "$MODEL" --calib "$DATA/train.npud" --batch "$BATCH" -o "build/$SRC.npub" --asm "build/$SRC.s"
{
  echo "# Результаты: набор \`$SRC\`"
  echo
  echo "## Точность и производительность (оптимизированная программа)"
  echo
  "$NPU" eval "$MODEL" --calib "$DATA/train.npud" --data "$DATA/test.npud" --batch "$BATCH" --report build/eval.md --json build/eval.json > build/eval.txt
  cat build/eval.md
  echo
  echo "## Вклад оптимизаций (fusion, tiling + double buffering)"
  echo
  echo '```'
  "$NPU" compare "$MODEL" --calib "$DATA/train.npud" --batch "$BATCH"
  echo '```'
  echo
  echo "## Масштабирование по размеру массива и батча"
  echo
  echo '```'
  for A in 8 16 32; do
    for B in 16 64; do
      echo "array=${A}x${A} batch=$B"
      "$NPU" compare "$MODEL" --calib "$DATA/train.npud" --batch "$B" --array "$A" | tail -1
    done
  done
  echo '```'
} > "docs/results-$SRC.md"

echo "== 5/5 done"
cat build/eval.txt | sed -n '1,13p'
echo "report: docs/results-$SRC.md   assembly: build/$SRC.s"
