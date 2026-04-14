#!/bin/bash
# 无限循环执行 ./a.py
while true
do
    python ./closedsource_get_ans.py
    # 每次执行完暂停1秒（可删除或修改时间）
    sleep 1
done