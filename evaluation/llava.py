import base64
import os
import json
import time
import threading
import argparse
import multiprocessing as mp
from PIL import Image
from tqdm import tqdm
import torch
from transformers import AutoProcessor, AutoModelForCausalLM

# ================= 全局配置项 =================
MODEL_PATH      = "/root/.cache/modelscope/hub/models/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"
INPUT_JSON_PATH = './Llava.json'
OUTPUT_PATH     = "./Llava.json"
IMAGE_ROOT_DIR  = "../data"

MAX_NEW_TOKENS = 8192
SAVE_INTERVAL  = 5
TEMPERATURE    = 0.1

# ================= Prompt 路径 =================
Calculation_prompt_path     = './prompts/cal_w_aux_line.txt'
Proof_prompt_path           = './prompts/pro_w_aux_line.txt'
Calculation_aux_prompt_path = './prompts/cal_aux_line.txt'
Proof_aux_prompt_path       = './prompts/pro_aux_line.txt'

# ================= 工具函数 =================
def load_image(image_name: str, is_aux: bool = False):
    folder = "mini_auxiliary_images" if is_aux else "mini_original_images"
    path = os.path.join(IMAGE_ROOT_DIR, folder, f"{image_name}.png")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    return Image.open(path).convert("RGB")

def read_prompt(prompt_path: str) -> str:
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()

def is_valid_json(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False

def load_existing_results(output_path):
    if not os.path.exists(output_path):
        return {}, set()
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        done_set = set()
        for key, val in data.items():
            for field in val:
                if field.endswith("_answer") or field.endswith("_aux_answer") or field.endswith("_no_aux_answer"):
                    done_set.add((key, field))  # 不管成没成功都加进来，让build_all_tasks判断
        print(f"[INFO] 检测到已有结果，已有记录 {len(done_set)} 个task。")
        return data, done_set
    except Exception as e:
        print(f"[WARN] 读取已有结果失败({e})，从头开始。")
        return {}, set()

def safe_save(data, output_path, lock):
    with lock:
        tmp_path = output_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        os.replace(tmp_path, output_path)

# ================= 展开所有task ================
def build_all_tasks(data, done_set, model_name):
    all_tasks = []
    skip_count = 0

    for key, item in data.items():
        problem_text   = item["problem_text_En"]
        prob_type      = item["type"]
        choices        = item["choices"]
        original_image = item["original_image_name"]
        auxiliary_type = item["auxiliary_type"]
        has_aux        = auxiliary_type > 0

        # 检查原图是否存在
        orig_path = os.path.join(IMAGE_ROOT_DIR, "mini_original_images", f"{original_image}.png")
        if not os.path.exists(orig_path):
            tqdm.write(f"[WARN] Image not found: {orig_path}")
            continue

        # 检查辅助线图是否存在
        aux_image = None
        auxline_text = None
        if has_aux:
            aux_image    = item["auxiliary_image_name"]
            auxline_text = item["auxiliary_text_eng"]
            aux_path = os.path.join(IMAGE_ROOT_DIR, "mini_auxiliary_images", f"{aux_image}.png")
            if not os.path.exists(aux_path):
                tqdm.write(f"[WARN] Aux image not found: {aux_path}")
                continue

        # 构建task列表
        tasks = []
        if has_aux:
            tasks.append({
                "save_key":    f"{model_name}_no_aux_answer",
                "prompt_path": Calculation_prompt_path if prob_type == "calculation" else Proof_prompt_path,
                "use_aux":     False,
            })
            tasks.append({
                "save_key":    f"{model_name}_aux_answer",
                "prompt_path": Calculation_aux_prompt_path if prob_type == "calculation" else Proof_aux_prompt_path,
                "use_aux":     True,
            })
        else:
            tasks.append({
                "save_key":    f"{model_name}_answer",
                "prompt_path": Calculation_prompt_path if prob_type == "calculation" else Proof_prompt_path,
                "use_aux":     False,
            })

        for task in tasks:
            # 断点续跑
            if (key, task["save_key"]) in done_set:
                existing = data[key].get(task["save_key"], {})
                # 正常完成的跳过
                if isinstance(existing, dict) and "raw" not in existing and "error" not in existing:
                    tqdm.write(f"[SKIP] {key} | {task['save_key']} already exists")
                    skip_count += 1
                    continue
                # json_error或error的重跑
                else:
                    tqdm.write(f"[RETRY] {key} | {task['save_key']} previous error, retrying...")

            # 构建prompt文字
            text = read_prompt(task["prompt_path"])
            text += problem_text
            if choices:
                text += " Which of the following options is correct?\n"
                text += "\n".join(choices)
            if task["use_aux"] and auxline_text:
                text += f"\nSuggested auxiliary line: {auxline_text}"

            all_tasks.append({
                "key":            key,
                "save_key":       task["save_key"],
                "text":           text,
                "original_image": original_image,
                "aux_image":      aux_image if task["use_aux"] else None,
                "use_aux":        task["use_aux"],
            })

    tqdm.write(f"[INFO] 跳过已完成: {skip_count} | 待推理: {len(all_tasks)}")
    return all_tasks

# ================= 单卡推理进程 =================
def worker_process(gpu_id, data_chunk, full_data, result_queue, log_queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0"

    log_queue.put(f"[GPU {gpu_id}] 开始加载模型...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    )
    model.eval()
    log_queue.put(f"[GPU {gpu_id}] 模型加载完成，开始推理 {len(data_chunk)} 个task...")

    for task_item in data_chunk:
        key            = task_item["key"]
        save_key       = task_item["save_key"]
        text           = task_item["text"]
        original_image = task_item["original_image"]
        aux_image      = task_item["aux_image"]
        use_aux        = task_item["use_aux"]

        try:
            # 加载图片
            images = [load_image(original_image, is_aux=False)]
            if use_aux and aux_image:
                images.append(load_image(aux_image, is_aux=True))

            # 构建消息
            content = []
            for img in images:
                content.append({"type": "image", "image": img})
            content.append({"type": "text", "text": text})

            messages = [{"role": "user", "content": content}]

            # tokenize
            input_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[input_text],
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(device)

            input_token_len = inputs["input_ids"].shape[1]

            # 推理
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                )

            generated_ids_trimmed = generated_ids[:, input_token_len:]
            output_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            output_token_len = generated_ids_trimmed.shape[1]

            # 解析JSON
            cleaned_text = output_text.replace("\n", "")
            cleaned_text = cleaned_text.replace("\\", "")
            cleaned_text = cleaned_text.replace("```", "")
            cleaned_text = cleaned_text.replace("json", "")

            if '{' in cleaned_text:
                cleaned_text = cleaned_text[cleaned_text.find('{'):]

            if is_valid_json(cleaned_text):
                result = json.loads(cleaned_text)
                status = "ok"
            else:
                result = {"raw": cleaned_text}
                status = "json_error"

            result["input_tokens"]  = input_token_len
            result["output_tokens"] = output_token_len

            result_queue.put((status, key, save_key, result, gpu_id))

        except Exception as e:
            result_queue.put(("error", key, save_key, {"error": str(e)}, gpu_id))

    log_queue.put(f"[GPU {gpu_id}] 推理完成！")

# ================= 主控制流程 =================
def run_inference():
    num_gpus = torch.cuda.device_count()
    print("=" * 60)
    print(f"检测到 {num_gpus} 张 GPU")
    print(f"模型路径: {MODEL_PATH}")
    print("=" * 60)

    gpu_ids = list(range(num_gpus)) if num_gpus > 0 else [0]

    # 加载数据
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # data = {k: data[k] for k in list(data.keys())[:5]}  # 调试用

    # 断点续跑
    existing_data, done_set = load_existing_results(OUTPUT_PATH)
    # 合并已有结果到data
    for key, val in existing_data.items():
        if key in data:
            data[key].update(val)

    # 展开所有task
    model_tag = os.path.basename(MODEL_PATH.rstrip("/"))
    all_tasks = build_all_tasks(data, done_set, model_tag)

    if not all_tasks:
        print("所有task已完成，无需重新运行。")
        return

    # 均匀分配给每张卡
    n = len(gpu_ids)
    chunks = [all_tasks[i::n] for i in range(n)]
    for gpu_id, chunk in zip(gpu_ids, chunks):
        print(f"  GPU {gpu_id} 分配 {len(chunk)} 个task")

    # 启动多进程
    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()
    log_queue    = mp.Queue()
    save_lock    = threading.Lock()

    processes = []
    for gpu_id, chunk in zip(gpu_ids, chunks):
        p = mp.Process(
            target=worker_process,
            args=(gpu_id, chunk, data, result_queue, log_queue),
            daemon=True,
        )
        p.start()
        processes.append(p)

    # 收集结果
    stats = {"ok": 0, "json_error": 0, "error": 0}
    done_count = 0
    total = len(all_tasks)

    pbar = tqdm(total=total, desc="总推理进度")

    while done_count < total:
        # 打印日志
        while not log_queue.empty():
            tqdm.write(log_queue.get_nowait())

        if not result_queue.empty():
            status, key, save_key, result, gpu_id = result_queue.get()
            data[key][save_key] = result
            stats[status] = stats.get(status, 0) + 1
            done_count += 1

            in_tok  = result.get("input_tokens", 0)
            out_tok = result.get("output_tokens", 0)
            if status == "ok":
                tqdm.write(f"[OK]    {key} | {save_key} | in:{in_tok} out:{out_tok}")
            elif status == "json_error":
                tqdm.write(f"[WARN]  {key} | {save_key} | JSON parse failed | in:{in_tok} out:{out_tok}")
            else:
                tqdm.write(f"[ERROR] {key} | {save_key} | {result.get('error', '')}")

            if done_count % SAVE_INTERVAL == 0:
                safe_save(data, OUTPUT_PATH, save_lock)

            pbar.update(1)
        else:
            time.sleep(0.1)

    pbar.close()
    for p in processes:
        p.join()

    safe_save(data, OUTPUT_PATH, save_lock)

    print("\n" + "=" * 60)
    print(f"OK: {stats['ok']} | JSON错误: {stats['json_error']} | 其他错误: {stats.get('error', 0)}")
    print(f"结果已保存至: {os.path.abspath(OUTPUT_PATH)}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      type=str, default=INPUT_JSON_PATH)
    parser.add_argument("--output",     type=str, default=OUTPUT_PATH)
    parser.add_argument("--image_root", type=str, default=IMAGE_ROOT_DIR)
    parser.add_argument("--model",      type=str, default=MODEL_PATH)
    args = parser.parse_args()

    INPUT_JSON_PATH = args.input
    OUTPUT_PATH     = args.output
    IMAGE_ROOT_DIR  = args.image_root
    MODEL_PATH      = args.model

    run_inference()