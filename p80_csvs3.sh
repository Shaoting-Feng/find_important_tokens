#!/bin/bash

for row in {6..8}; do
  for q in {1..50}; do
    QK_DIR="QK3" CUDA_VISIBLE_DEVICES=2 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers3.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output3.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK3
  done
done
