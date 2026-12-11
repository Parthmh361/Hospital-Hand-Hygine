#!/bin/zsh
# Double-click to start the hand rub app. It loads the saved model in runs/final/ (no training needed).
cd "${0:A:h}"
if [ ! -f runs/final/model.pt ]; then
  echo "No trained model yet in runs/final/. Train one first: .venv/bin/python -m handwash.train_final"
  read -k1 "?Press any key to close."
  exit 1
fi
(sleep 6; open -a "Google Chrome" http://localhost:8000 2>/dev/null || open http://localhost:8000) &
.venv/bin/python -m app.server 2>&1 | grep -v -i -E "warn|litert|xnnpack|accelerator|tflite|engine_factory|source location|odml|landmark_projection"
