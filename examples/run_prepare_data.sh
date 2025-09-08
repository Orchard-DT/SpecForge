#!/bin/bash
export DATASET_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-friday-llm/wangjikai/regenerated_data_eagle_llama3.1_ultra_chat_sglang/regenerated_0_to_510194.json
export DATASET_OUTPUT_PATH=/home/linguoyuan/dataset/prepared_data/ultra_chat/

python3 ../scripts/prepare_data.py \
    --data-path $DATASET_PATH/regenerated_0_to_510194.json \
    --dataset sharegpt \
    --output-path $DATASET_OUTPUT_PATH/