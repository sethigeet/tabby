#!/bin/bash

./llama.cpp/llama-server \
  -m ./qwen_fim_finetuned/qwen_fim_finetuned-3.1B-Q8_0.gguf \
  --port 8080 \
  --ctx-size 4096 \
  --n-gpu-layers 99 \
  --parallel 1 \
  --batch-size 1024 \
  --host 0.0.0.0