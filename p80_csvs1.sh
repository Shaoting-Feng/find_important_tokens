#!/bin/bash

for row in {0..2}; do
  for q in {1..50}; do
    QK_DIR="QK1" CUDA_VISIBLE_DEVICES=0 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers1.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output1.txt 2>&1
    python3 p80_csvs.py \
      --row-index "$row" \
      --question-index "$q" \
      --base-dir QK1
  done
done
