import base64
import os
import json
from openai import OpenAI
from tqdm import tqdm
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


client = OpenAI(
    base_url="https://bitexingai.com/v1",
    api_key="sk-z7x8b15KHJ9UpQKLEQyudOFepdLI4jPazLuZ86L69Uoq7sp2",
    timeout=None
)
model_name = "gemini-2.5-flash"
max_attempts = 3

def get_path_from_image_name(name: str, has_aux=None):
    path = "../data/mini_auxiliary_images/" if has_aux else "../data/mini_original_images/"
    path += f"{name}.png"
    return path if os.path.exists(path) else "not_exist"

def get_image_encode(image_name: str, has_aux=None):
    image_path = get_path_from_image_name(image_name, has_aux)
    if image_path != "not_exist":
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    return "not_exist"

def is_valid_json(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False

def response_correct(text):
    try:
        text.choices[0].message.content
        return True
    except Exception:
        return False

def build_messages(text, original_image_info, aux_image_info=None):
    content = []
    content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{original_image_info}"}
    })
    if aux_image_info is not None:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{aux_image_info}"}
        })
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]

def run_single_task(key, task, text, original_image_info, aux_image_info, model):
    messages = build_messages(
        text,
        original_image_info,
        aux_image_info if task["use_aux"] else None
    )

    response = None
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=8192,
                temperature=0.1,
                messages=messages,
            )
            if response.choices[0].message.content != "":
                break
            if attempt < max_attempts - 1:
                tqdm.write(f"[WARN] Empty response for {key}, retrying ({attempt+1}/{max_attempts})...")
        except Exception as e:
            tqdm.write(f"[ERROR] API error for {key} attempt {attempt+1}: {str(e)}")
            response = f"{str(e)}"
            if attempt < max_attempts - 1:
                time.sleep(1)

    if response_correct(response):
        result = response.choices[0].message.content
        cleaned_text = result.replace("\n", "")
        cleaned_text = cleaned_text.replace("\\", "")
        cleaned_text = cleaned_text.replace("```", "")
        cleaned_text = cleaned_text.replace("json", "")
        cleaned_text = cleaned_text.replace("> Reasoned for a couple of seconds", "")

        if '{' in cleaned_text:
            cleaned_text = cleaned_text[cleaned_text.find('{'):]

        if is_valid_json(cleaned_text):
            result_json = json.loads(cleaned_text)
            result_json["input_tokens"] = response.usage.prompt_tokens
            result_json["output_tokens"] = response.usage.completion_tokens
            tqdm.write(f"[OK] {key} | {task['save_key']} | in:{response.usage.prompt_tokens} out:{response.usage.completion_tokens}")
            return task["save_key"], result_json, "ok"
        else:
            tqdm.write(f"[WARN] JSON parse failed: {key} | {task['save_key']}")
            return task["save_key"], {
                "raw": cleaned_text,
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens
            }, "json_error"
    else:
        tqdm.write(f"[ERROR] Response error: {key} | {task['save_key']}")
        return task["save_key"], f"response_error with {response}", "response_error"


def create_completion(model: str, savefile_path: str, max_workers: int = 1):
    # 优先读取上次的输出文件，没有则读原始文件
    load_path = savefile_path if os.path.exists(savefile_path) else json_file_path
    tqdm.write(f"[INFO] Loading from: {load_path}")
    with open(load_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    index = 0
    imgproblem_list = []
    jsonproblem_list = []
    responseproblem_list = []
    save_lock = threading.Lock()

    all_tasks = []
    for key in data:
        if data[key]["type"] == "calculation" and data[key]["auxiliary_type"] > 0:
            problem_text = data[key]["problem_text_En"]
            prob_type = data[key]["type"]
            choices = data[key]["choices"]
            original_image_path = data[key]["original_image_name"]
            auxiliary_type = data[key]["auxiliary_type"]
            has_aux = auxiliary_type > 0

            original_image_info = get_image_encode(original_image_path)
            if original_image_info == "not_exist":
                tqdm.write(f"[WARN] Image not found: {original_image_path}")
                imgproblem_list.append(key)
                continue

            aux_image_info = None
            auxline_text = None
            if has_aux:
                auxline_image_path = data[key]["auxiliary_image_name"]
                auxline_text = data[key]["auxiliary_text_eng"]
                aux_image_info = get_image_encode(auxline_image_path, has_aux)
                if aux_image_info == "not_exist":
                    tqdm.write(f"[WARN] Aux image not found: {auxline_image_path}")
                    imgproblem_list.append(key)
                    continue

            tasks = []
            if has_aux:
                tasks.append({
                    "save_key": f"{model}_no_aux_answer",
                    "prompt_path": Calculation_prompt_path if prob_type == "calculation" else Proof_prompt_path,
                    "use_aux": False
                })
                tasks.append({
                    "save_key": f"{model}_aux_answer",
                    "prompt_path": Calculation_aux_prompt_path if prob_type == "calculation" else Proof_aux_prompt_path,
                    "use_aux": True
                })
            else:
                tasks.append({
                    "save_key": f"{model}_answer",
                    "prompt_path": Calculation_prompt_path if prob_type == "calculation" else Proof_prompt_path,
                    "use_aux": False
                })

            for task in tasks:
                if task["save_key"] in data[key]:
                    existing = data[key][task["save_key"]]
                    if isinstance(existing, dict) and "raw" not in existing and "response_error" not in str(existing):
                        tqdm.write(f"[SKIP] {key} | {task['save_key']} already exists")
                        continue
                    else:
                        tqdm.write(f"[RETRY] {key} | {task['save_key']} previous error, retrying...")

                with open(task["prompt_path"], 'r', encoding='utf-8') as f:
                    text = f.read()
                text += problem_text
                if choices:
                    text += " Which of the following options is correct?\n"
                    text += "\n".join(choices)
                if task["use_aux"] and auxline_text:
                    text += f"\nSuggested auxiliary line: {auxline_text}"

                all_tasks.append({
                    "key": key,
                    "task": task,
                    "text": text,
                    "original_image_info": original_image_info,
                    "aux_image_info": aux_image_info,
                })

    tqdm.write(f"[INFO] Total tasks to run: {len(all_tasks)}")

    with tqdm(total=len(all_tasks), desc="Processing") as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_single_task,
                    t["key"], t["task"], t["text"],
                    t["original_image_info"], t["aux_image_info"], model
                ): t
                for t in all_tasks
            }

            for future in as_completed(futures):
                t = futures[future]
                key = t["key"]
                save_key, result, status = future.result()
                data[key][save_key] = result

                if status == "json_error":
                    jsonproblem_list.append(f"{key}_{save_key}")
                elif status == "response_error":
                    responseproblem_list.append(f"{key}_{save_key}")
                else:
                    index += 1

                with save_lock:
                    with open(savefile_path, 'w', encoding='utf-8') as file:
                        json.dump(data, file, ensure_ascii=False, indent=4)

                pbar.update(1)

    print(f"\n{'='*40}")
    print(f"Total processed : {index}")
    print(f"Image errors    : {imgproblem_list}")
    print(f"JSON errors     : {jsonproblem_list}")
    print(f"Response errors : {responseproblem_list}")
    print(f"{'='*40}")


if __name__ == "__main__":
    json_file_path = './annotated_results.json'

    Calculation_prompt_path = './prompts/cal_w_aux_line.txt'
    Proof_prompt_path = './prompts/pro_w_aux_line.txt'

    Calculation_aux_prompt_path = './prompts/cal_aux_line.txt'
    Proof_aux_prompt_path = './prompts/pro_aux_line.txt'
    create_completion(model_name, "./gemini_2.5_pro.json", max_workers=10)