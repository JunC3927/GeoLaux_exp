import json

# 文件路径（根据你的项目结构调整）
left_file = "./data/minidata_En.json"
right_file = "./data/minidata_Disturbance.json"

# 加载两个 JSON 文件
with open(left_file, 'r', encoding='utf-8') as f:
    left_data = json.load(f)
count = 0
for key in left_data:
    if left_data[key]["auxiliary_type"] > 0:
        if left_data[key]["type"] != "calculation":
            count += 1
print(count)
# with open(left_file, 'w', encoding='utf-8') as file:
#     json.dump(left_data, file, ensure_ascii=False, indent=4)