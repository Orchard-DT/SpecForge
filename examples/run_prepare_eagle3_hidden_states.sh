#!/bin/bash
export PYTHONPATH=/home/linguoyuan/SpecForge/:$PYTHONPATH
export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/IA/linguoyuan/model/llama3.1-instruct-8b/"
export DATASET_PATH=/home/linguoyuan/dataset/prepared_data/
export DATASET_OUTPUT_PATH=/home/linguoyuan/dataset/prepared_data/ultra_chat/
export CACHE_DIR=/home/linguoyuan/dataset/cache/ultra_chat/
export HIDDEN_STATES_DIR=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-friday-llm/linguoyuan/eagle3/hidden_states/llama3_1_8B
export MAX_LENGTH=2048
export CHAT_TEMPLATE=llama3

# CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8 torchrun --nproc_per_node=8 \
#     ../scripts/prepare_hidden_states.py \
#     --data-path $DATASET_OUTPUT_PATH/regenerate_llama3_1_8b_test.jsonl \
#     --model-path $MODEL_PATH \
#     --cache-dir $CACHE_DIR \
#     --output-dir $HIDDEN_STATES_DIR/sharegpt_test \
#     --chat-template $CHAT_TEMPLATE \
#     --max-length $MAX_LENGTH \
#     --enable-aux-hidden-states \
#     --tp-size 8 \
#     --batch-size 4 \
#     --mem-frac=0.75

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8 torchrun --nproc_per_node=8 \
    ../scripts/prepare_hidden_states.py \
    --data-path $DATASET_OUTPUT_PATH/regenerate_llama3_1_8b_train.jsonl \
    --model-path $MODEL_PATH \
    --cache-dir $CACHE_DIR \
    --output-dir $HIDDEN_STATES_DIR/sharegpt_train \
    --chat-template $CHAT_TEMPLATE \
    --max-length $MAX_LENGTH \
    --enable-aux-hidden-states \
    --tp-size 8 \
    --batch-size 4 \
    --mem-frac=0.75
