#!/bin/bash
export PYTHONPATH=/home/linguoyuan/SpecForge/:$PYTHONPATH
export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/IA/linguoyuan/model/llama3.1-instruct-8b/"
export DATASET_PATH=/home/linguoyuan/dataset/prepared_data/
export DATASET_OUTPUT_PATH=/home/linguoyuan/dataset/prepared_data/ultra_chat/
export CACHE_DIR=/home/linguoyuan/dataset/cache/ultra_chat/
export MAX_LENGTH=2048
export CHAT_TEMPLATE=llama3

CUDA_VISIBLE_DEVICES=1,2,3,4 torchrun --nproc_per_node=4 \
    ../scripts/build_eagle3_dataset.py \
    --model-path $MODEL_PATH \
    --output-path $DATASET_OUTPUT_PATH \
    --data-path $DATASET_OUTPUT_PATH/regenerate_llama3_1_8b_train.jsonl \
    --cache-dir $CACHE_DIR \
    --chat-template $CHAT_TEMPLATE \
    --max-length $MAX_LENGTH \
    --build-dataset-num-proc 4