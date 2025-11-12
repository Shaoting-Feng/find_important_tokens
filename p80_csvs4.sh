#!/bin/bash

for row in {9..11}; do
  for q in {1..50}; do
    QK_DIR="QK4" CUDA_VISIBLE_DEVICES=3 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers4.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output4.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK4
  done
done
