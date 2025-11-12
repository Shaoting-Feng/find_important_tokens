#!/bin/bash

for row in {12..14}; do
  for q in {1..50}; do
    QK_DIR="QK4" CUDA_VISIBLE_DEVICES=4 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers4.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output4.txt 2>&1
    python3 attention_matrix_aggregate_head.py \
      --pdf-filename output/attention_aggregate_heads_"$row"_"$q".pdf \
      --base-dir QK4
  done
done
