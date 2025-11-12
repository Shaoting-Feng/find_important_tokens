#!/bin/bash

for row in {3..5}; do
  for q in {1..50}; do
    QK_DIR="QK2" CUDA_VISIBLE_DEVICES=1 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers2.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output2.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK2
  done
done
