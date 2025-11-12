#!/bin/bash

for row in {0..2}; do
  for q in {1..50}; do
    QK_DIR="QK" CUDA_VISIBLE_DEVICES=0 python3 run_kvpress_comprehensive.py \
      --in ../openai_generated_questions/cleaned.csv \
      --out answers.csv \
      --use kvzip0 \
      --row-index "$row" \
      --question-index "$q" \
      > output.txt 2>&1
    python3 attention_matrix_aggregate_head.py \
      --pdf-filename output/attention_aggregate_heads_"$row"_"$q".pdf \
      --base-dir QK
  done
done
