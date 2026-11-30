import json
import os

# Split data/val.jsonl into the per-scenario files read by steps 1, 3 and 5:
#   human_modify/val/video_<data_index>.json
# Each file keeps the full record (question, Level, vlm_questions, type, domain, ...).

VAL_FILE = '../data/val.jsonl'
OUT_DIR = 'human_modify/val'

os.makedirs(OUT_DIR, exist_ok=True)
num = 0
with open(VAL_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        with open(os.path.join(OUT_DIR, f"video_{item['data_index']}.json"), 'w', encoding='utf-8') as out:
            json.dump(item, out, indent=4, ensure_ascii=False)
        num += 1
print(f'wrote {num} scenarios to {OUT_DIR}/')
