#!/bin/bash

for row in {15..18}; do
  for q in {1..50}; do
    QK_DIR="QK6" CUDA_VISIBLE_DEVICES=5 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers6.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output6.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK6
  done
done
