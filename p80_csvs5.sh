#!/bin/bash

for row in {12..14}; do
  for q in {1..50}; do
    QK_DIR="QK5" CUDA_VISIBLE_DEVICES=4 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers5.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output5.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK5
  done
done
