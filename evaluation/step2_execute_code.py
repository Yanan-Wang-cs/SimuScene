import ast
import json
import re
import tempfile
import subprocess
import os
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
import gc
import psutil
import time
import shutil
from code_utils import sanitize_code, extract_code, extract_triple_single_quote_code, is_valid_python
import sys
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--process_batch",
    type=str,
    default="Qwen3-235B-A22B",
    help="model / process batch name"
)
args = parser.parse_args()

response_num = 8

process_batch = args.process_batch

num = 0

# output layout shared with step3_vlmjudge.py / step4_remove_empty.py / step5_getresult.py
VIDEO_ROOT = 'video'
SAVE_VIDEO_DIR = f'{VIDEO_ROOT}/save_video'
CODE_DIR = f'{VIDEO_ROOT}/code'
LOG_DIR = f'{VIDEO_ROOT}/log'

# only lines that actually invoke pip are disabled, e.g. "pip install x", "python -m pip ...",
# subprocess.check_call([sys.executable, '-m', 'pip', ...]), "pip.main([...])", "import pip";
# identifiers such as "pipe" / "pipeline" are kept
PIP_LINE_PATTERN = re.compile(
    r"^(\s*)(?=\S).*(\bpip3?\s+install\b|-m\s+pip3?\b|['\"]pip3?['\"]|\bpip3?\.main\b|\bimport\s+pip3?\b|\bfrom\s+pip3?\s+import\b).*$",
    flags=re.M,
)

def clean_response(text):
    # Remove <think> tags and their content
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)

def extract_triple_single_quote_json(text):
    # Regex pattern to match content inside ''' '''
    pattern = r"```json\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    return matches

def no_install(*args, **kwargs):
    raise RuntimeError("No install")

def run_limited_subprocess(cmd, mem_limit_mb=2048, timeout=300, cwd=None, env=None):
    if env is None:
        env = os.environ.copy()  
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    p = psutil.Process(proc.pid)
    start_time = time.time()

    try:
        while proc.poll() is None:
            try:
                mem_mb = p.memory_info().rss / (1024 * 1024)
                if mem_mb > mem_limit_mb:
                    proc.kill()
                    print(f"[MEM KILL] PID {proc.pid} memory {mem_mb:.2f}MB > {mem_limit_mb}MB")
                    out, err = proc.communicate(timeout=2)
                    if out: print("[STDOUT]\n", out)
                    if err: print("[STDERR]\n", err)
                    return False
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

            if time.time() - start_time > timeout:
                proc.kill()
                print(f"[TIMEOUT] PID {proc.pid} exceeded {timeout}s")
                out, err = proc.communicate(timeout=2)
                if out: print("[STDOUT]\n", out)
                if err: print("[STDERR]\n", err)
                return False
            time.sleep(0.25)

        out, err = proc.communicate(timeout=2)
        if proc.returncode != 0:
            if err: 
                raise Exception(err)
            return False
        return True
    finally:
        try:
            proc.kill()
        except Exception:
            pass


def fix_double_extension(video_path):
    """Some generated scripts append ".mp4" to the output path they receive and write
    video_<id>_<k>.mp4.mp4; rename it to the expected video_<id>_<k>.mp4."""
    doubled = video_path + '.mp4'
    if os.path.exists(doubled) and not os.path.exists(video_path):
        os.replace(doubled, video_path)


def process_video(args):
    """Process a single video generation task"""
    id, video_id, response = args
    tmp_path = None
    save_path = f"{SAVE_VIDEO_DIR}/{process_batch}/video_{id}"
    video_name = f"video_{id}_{video_id}.mp4"
    response = clean_response(response)
    question = extract_code(response)

    if not question:
        # print(f"Warning: No Python code found for video_{id}_{video_id}")
        return False
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(f'{CODE_DIR}/{process_batch}', exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    out_path = os.path.join(save_path, video_name)
    try:
        with tempfile.NamedTemporaryFile(suffix=".py", mode='w', delete=False, dir=f'{CODE_DIR}/{process_batch}') as tmp:
            code = question[0]
            for i in range(len(question)):
                if len(question[i]) > len(code):
                    code = question[i]
            code = code.replace('\"', '"')
            code = sanitize_code(code)
            code = PIP_LINE_PATTERN.sub(r"\1pass", code)
            tmp.write(code)
            tmp_path = tmp.name
        s = f'python3 {tmp_path} {os.path.join(save_path, video_name)}'
        with open(f'{LOG_DIR}/code_running_{process_batch}.txt', "a", encoding="utf-8") as f:
            if not s.endswith("\n"):
                s += "\n"
            f.write(s)
        # Run the video generation
        try:
            result = run_limited_subprocess(
                [sys.executable, tmp_path, out_path],
                mem_limit_mb=3584,
                timeout=300,
                env=os.environ.copy(),
                )
        finally:
            # also after errors / timeouts: the script may already have written a video
            fix_double_extension(out_path)
        # diagnostics only: scripts that ran to completion with exit code 0 (no error, timeout or memory kill);
        # E.R. in step5_getresult.py counts every launched script (code_running log)
        if result:
            with open(f'{LOG_DIR}/code_executed_{process_batch}.txt', "a", encoding="utf-8") as f:
                f.write(os.path.join(save_path, video_name) + "\n")

            # Clean up temporary file
        # if tmp_path and os.path.exists(tmp_path):
        #     os.unlink(tmp_path)
        del result
        gc.collect()
        
        return True
            
            # if result.returncode == 0:
            #     print(f"Successfully generated: {video_name}")
            # else:
            #     print(f"Error generating {video_name}: {result.stderr}")
            
    except Exception as e:
        try:
            s = f'video_{id}_{video_id}: {e.text}: {str(e)}'
        except:
            s = f'video_{id}_{video_id}: {str(e)}'
        with open(f'{LOG_DIR}/code_error_{process_batch}.txt', "a", encoding="utf-8") as f:
            s = s.replace('\n', ' ')
            if not s.endswith("\n"):          
                s += "\n"
            f.write(s)
        pass
        # print(f"Exception processing video_{id}_{video_id}: {str(e)}")

def backup_previous_outputs():
    """Move outputs of an earlier run of this model aside, so the append-mode logs and
    leftover videos do not mix into the metrics of this run."""
    previous = [
        f'{SAVE_VIDEO_DIR}/{process_batch}',
        f'{CODE_DIR}/{process_batch}',
        f'{LOG_DIR}/code_running_{process_batch}.txt',
        f'{LOG_DIR}/code_executed_{process_batch}.txt',
        f'{LOG_DIR}/code_error_{process_batch}.txt',
    ]
    previous = [p for p in previous if os.path.exists(p)]
    if not previous:
        return
    backup_dir = f'{VIDEO_ROOT}/backup/{process_batch}_{time.strftime("%Y%m%d_%H%M%S")}'
    os.makedirs(backup_dir, exist_ok=True)
    for p in previous:
        dest = os.path.join(backup_dir, os.path.relpath(p, VIDEO_ROOT))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(p, dest)
    print(f'Moved previous outputs of {process_batch} to {backup_dir}')

def main():
    backup_previous_outputs()
    # Read all data first
    all_tasks = []

    os.makedirs(LOG_DIR, exist_ok=True)
    with open(f'data/simuphy_genvideo_trained_responses8_{process_batch}.jsonl', 'r') as f:
        for id, i in enumerate(f):
            item = json.loads(i)
            print(f"Processing item {id} with {len(item['responses'])} responses")
            
            for video_id, response in enumerate(item['responses']):
                if response:
                    all_tasks.append((item['video_index'], video_id, response))
    
    print(f"Total tasks to process: {len(all_tasks)}")
    # with open('all_tasks.json', 'w') as f:
    #     json.dump(all_tasks, f)
    # Determine number of processes (use 75% of available CPUs to avoid overwhelming the system)
    num_processes = max(1, int(cpu_count() * 0.75))
    print(f"Using {num_processes} processes")
    
    # Process videos in parallel
    with Pool(processes=num_processes, maxtasksperchild=1) as pool:
        for _ in tqdm(pool.imap(process_video, all_tasks, chunksize=1), total=len(all_tasks)):
            pass

    # with Pool(processes=num_processes) as pool:
    #     # Use imap for better memory management with large datasets
    #     for i, _ in enumerate(pool.imap(process_video, all_tasks, chunksize=10)):
    #         if (i + 1) % 100 == 0:
    #             print(f"Processed {i + 1}/{len(all_tasks)} tasks")

if __name__ == "__main__":
    subprocess.check_call = no_install
    if response_num == 8:
        main()
    
     
    
           
            
