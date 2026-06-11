#!/bin/bash

# 配置文件路径
CFG_PATH="cfg/clotho/base.yaml"

# 使用 accelerate 单 GPU 启动训练
accelerate launch train.py $CFG_PATH
