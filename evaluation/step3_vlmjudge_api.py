"""
VLM judge through an OpenAI-compatible chat/completions API (GPT-5, GPT-5-mini, Kimi, ...).

Chat/completions endpoints do not take video input, so every video is sampled into frames
(default: 5 fps, at most 50 frames, long side 768 px; the first and the last frame are always
included) that are sent as images, in time order,
followed by the VLM-as-judge prompt (judge_prompt.prompt7, paper Listing 8) filled with the
scenario's verification questions from data/val.jsonl.

Input layout (same as step2_execute_code.py output):
    <video_dir>/video_<id>/video_<id>_<k>.mp4

Output: one JSON line per video, appended as soon as the answer arrives, e.g.
    {"id": 10, "document": "human_modify/val/video_10.json", "video": "video_10/video_10_0.mp4",
     "model": "gpt-5-mini", "responses": ["[ {...}, ... ]"], "usage": {...}, ...}
The format matches data/simuphy_vlm_<MODEL>_responses.jsonl, so it can be parsed with
    python step3_vlmjudge.py --process process_jsonl --model <MODEL>
Re-running the same command resumes: videos that already have an answer are skipped and
failed ones are retried.

Dependencies: pip install opencv-python requests

Usage:
    export OPENAI_API_KEY=sk-xxx
    # quick test on two videos
    python step3_vlmjudge_api.py --video_dir /path/to/deepseek0528 --model gpt-5-mini \
        --only video_10_0,video_10_2
    # full run
    python step3_vlmjudge_api.py --video_dir /path/to/deepseek0528 --model gpt-5-mini --workers 8
"""
import argparse
import base64
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import requests

from judge_prompt import prompt7

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video_dir', required=True, help='folder containing video_<id>/video_<id>_<k>.mp4')
    p.add_argument('--model', required=True, help='judge model name on the API, e.g. gpt-5, gpt-5-mini')
    p.add_argument('--output', default=None,
                   help='output jsonl (default: simuphy_vlm_<model>_responses.jsonl next to --video_dir)')
    p.add_argument('--val', default=os.path.join(HERE, '..', 'data', 'val.jsonl'),
                   help='test set with the verification questions')
    p.add_argument('--api_url', default=os.environ.get('OPENAI_API_URL', 'https://api.openai.com/v1/chat/completions'))
    p.add_argument('--fps', type=float, default=5.0, help='frame sampling rate')
    p.add_argument('--max_frames', type=int, default=50,
                   help='cap on frames per video (uniformly subsampled); 0 = no cap')
    p.add_argument('--max_side', type=int, default=768, help='resize frames so the long side is at most this')
    p.add_argument('--detail', default='low', choices=['low', 'high', 'auto'],
                   help='OpenAI image detail level (low: 85 tokens/image on GPT models)')
    p.add_argument('--reasoning_effort', default=None,
                   help='optional, e.g. minimal/low/medium/high for GPT-5 models')
    p.add_argument('--temperature', type=float, default=0,
                   help='optional; GPT-5 models only accept the default')
    p.add_argument('--stream', action='store_true',
                   help='stream the answer (needed when a request takes >100 s behind Cloudflare, e.g. kimi-k3)')
    p.add_argument('--workers', type=int, default=4, help='concurrent requests')
    p.add_argument('--retries', type=int, default=5)
    p.add_argument('--timeout', type=int, default=600, help='per-request timeout in seconds')
    p.add_argument('--only', default=None,
                   help='comma-separated video names or scenario folders, e.g. video_10_0,video_10_2 or video_10')
    p.add_argument('--only_file', default=None,
                   help='text file with one video name (e.g. video_10_0.mp4) or scenario folder per line')
    p.add_argument('--limit', type=int, default=None, help='only process the first N videos')
    return p.parse_args()


def load_questions(val_path):
    """data_index -> numbered verification questions ("1. ...\\n2. ...\\n")."""
    questions = {}
    with open(val_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            vq = item['vlm_questions']
            if vq.get('enableAnnotator') == 'No' or not vq.get('vlm_questions'):
                continue
            questions[int(item['data_index'])] = ''.join(
                f"{k + 1}. {q['question']}\n" for k, q in enumerate(vq['vlm_questions']))
    return questions


# canonical relative path (video_<id>/video_<id>_<k>.mp4) -> file actually on disk, for videos
# saved as video_<id>_<k>.mp4.mp4 by scripts that append ".mp4" to their output path
ACTUAL_PATH = {}


def list_videos(video_dir, questions, only=None):
    """[(scenario_id, relative path)] for every video of a test scenario, sorted.
    The relative path is always the canonical video_<id>/video_<id>_<k>.mp4."""
    pattern = re.compile(r'^(video_(\d+)_(\d+)\.mp4)(\.mp4)?$')
    wanted = set(only.split(',')) if only else None
    videos = []
    for folder in sorted(os.listdir(video_dir)):
        folder_path = os.path.join(video_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for name in sorted(os.listdir(folder_path)):
            m = pattern.match(name)
            if not m or int(m.group(2)) not in questions:
                continue
            canonical = m.group(1)
            if wanted and canonical[:-4] not in wanted and folder not in wanted:
                continue
            rel = f'{folder}/{canonical}'
            if m.group(4) and os.path.exists(os.path.join(folder_path, canonical)):
                continue                      # a correctly named copy exists as well
            ACTUAL_PATH[rel] = f'{folder}/{name}'
            videos.append((int(m.group(2)), rel))
    videos.sort(key=lambda v: (v[0], v[1]))
    return videos


def select_frame_indices(total, video_fps, fps, max_frames):
    """Frame indices to send: the first and the last frame are always included; frames in
    between are sampled every round(video_fps / fps) frames and, if there are more than
    `max_frames` in total, uniformly subsampled (0 = no cap)."""
    last = total - 1
    if last <= 0:
        return [0]
    step = max(1, round(video_fps / fps))
    inner = [i for i in range(step, last, step)]
    if max_frames:
        budget = max(0, max_frames - 2)
        if len(inner) > budget:
            inner = [inner[round(i * (len(inner) - 1) / (budget - 1))] for i in range(budget)] if budget > 1 \
                else inner[len(inner) // 2:len(inner) // 2 + budget]
    return [0] + inner + [last]


def read_frame(cap, idx, search_back=0):
    """Read frame `idx`; if it cannot be decoded, step back up to `search_back` frames
    (the container's frame count is sometimes larger than the decodable frames)."""
    for i in range(idx, max(-1, idx - search_back - 1), -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok and frame is not None:
            return i, frame
    return None, None


def extract_frames(path, fps=5.0, max_frames=50, max_side=768):
    """Sample frames (see select_frame_indices) -> [(time_s, jpeg_b64)], first and last frame included."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'cannot open video: {path}')
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if total <= 0:
            raise RuntimeError(f'no frames: {path}')
        indices = select_frame_indices(total, video_fps, fps, max_frames)
        frames, used = [], set()
        for n, idx in enumerate(indices):
            is_last = n == len(indices) - 1 and n > 0
            real_idx, frame = read_frame(cap, idx, search_back=30 if is_last else 0)
            if frame is None or real_idx in used:
                continue
            used.add(real_idx)
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                frames.append((real_idx / video_fps, base64.b64encode(buf).decode()))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f'no decodable frames: {path}')
    return frames


def build_content(frames, questions, fps, detail):
    content = [{'type': 'text',
                'text': f'The following {len(frames)} images are frames sampled at about {fps:g} fps, '
                        f'in time order, from one video; the first and the last frame of the video are '
                        f'always included. Each frame is preceded by its timestamp.'}]
    for t, b64 in frames:
        content.append({'type': 'text', 'text': f'[t={t:.1f}s]'})
        content.append({'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': detail}})
    content.append({'type': 'text', 'text': prompt7(questions)})
    return content


def post(args, body, api_key):
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json',
               # Cloudflare in front of some proxies rejects the default python User-Agent
               'User-Agent': 'curl/8.5.0'}
    if not args.stream:
        r = requests.post(args.api_url, headers=headers, json=body, timeout=args.timeout)
        if r.status_code != 200:
            raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
        d = r.json()
        msg = d['choices'][0]['message']
        return msg.get('content'), msg.get('reasoning_content'), d.get('usage')

    body = dict(body, stream=True, stream_options={'include_usage': True})
    with requests.post(args.api_url, headers=headers, json=body, timeout=args.timeout, stream=True) as r:
        if r.status_code != 200:
            raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
        out, reasoning, usage = [], [], None
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            d = json.loads(data)
            usage = d.get('usage') or usage
            for c in d.get('choices') or []:
                delta = c.get('delta') or {}
                out.append(delta.get('content') or '')
                reasoning.append(delta.get('reasoning_content') or '')
    return ''.join(out), ''.join(reasoning) or None, usage


def judge(args, api_key, questions, scenario_id, rel_path):
    record = {'id': scenario_id, 'document': f'human_modify/val/video_{scenario_id}.json',
              'video': rel_path, 'model': args.model, 'responses': [None]}
    start = time.time()
    try:
        frames = extract_frames(os.path.join(args.video_dir, ACTUAL_PATH.get(rel_path, rel_path)),
                                args.fps, args.max_frames, args.max_side)
    except Exception as e:
        record.update(error=f'frame extraction: {e}', unplayable=True, latency=0.0)
        return record
    record['num_frames'] = len(frames)
    body = {'model': args.model,
            'messages': [{'role': 'user', 'content': build_content(frames, questions[scenario_id], args.fps, args.detail)}]}
    if args.reasoning_effort:
        body['reasoning_effort'] = args.reasoning_effort
    if args.temperature is not None:
        body['temperature'] = args.temperature

    last_error = None
    for attempt in range(args.retries):
        try:
            content, reasoning, usage = post(args, body, api_key)
            if not content or not content.strip():
                raise RuntimeError('empty answer')
            record.update(responses=[content], reasoning=reasoning, usage=usage, attempts=attempt + 1,
                          latency=round(time.time() - start, 1))
            return record
        except Exception as e:
            last_error = str(e)
            time.sleep(min(60, 2 ** attempt * 5) + random.random() * 3)
    record.update(error=last_error, attempts=args.retries, latency=round(time.time() - start, 1))
    return record


def load_done(output):
    """Videos that already have a non-empty answer in the output file."""
    done = set()
    if os.path.exists(output):
        with open(output, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get('responses') and item['responses'][0]:
                    done.add(item['video'])
    return done


def main():
    args = parse_args()
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        sys.exit('please set OPENAI_API_KEY')
    args.video_dir = os.path.abspath(args.video_dir)
    video_dir_name = os.path.basename(args.video_dir)
    output = args.output or os.path.join(os.path.dirname(args.video_dir),
                                         f"simuphy_vlm_{args.model.replace('/', '_')}_responses_{video_dir_name}.jsonl")

    questions = load_questions(args.val)
    only = [x for x in (args.only or '').split(',') if x.strip()]
    if args.only_file:
        with open(args.only_file, 'r', encoding='utf-8') as f:
            only += [line.strip() for line in f if line.strip()]
    only = [x[:-4] if x.endswith('.mp4') else x for x in only]
    videos = list_videos(args.video_dir, questions, ','.join(only) if only else None)
    done = load_done(output)
    todo = [v for v in videos if v[1] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{len(videos)} videos found, {len(done)} already judged, {len(todo)} to judge -> {output}')

    lock = threading.Lock()
    n_ok = n_fail = 0
    tokens_in = tokens_out = 0
    with open(output, 'a', encoding='utf-8') as fout, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(judge, args, api_key, questions, sid, rel) for sid, rel in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
            usage = rec.get('usage') or {}
            tokens_in += usage.get('prompt_tokens') or 0
            tokens_out += usage.get('completion_tokens') or 0
            if rec['responses'][0]:
                n_ok += 1
            else:
                n_fail += 1
                print(f"[fail] {rec['video']}: {rec.get('error')}")
            if i % 10 == 0 or i == len(todo):
                print(f'{i}/{len(todo)} done (ok {n_ok}, failed {n_fail}); '
                      f'tokens so far: prompt {tokens_in}, completion {tokens_out}', flush=True)
    print(f'finished: ok {n_ok}, failed {n_fail}. Re-run the same command to retry failures.')


if __name__ == '__main__':
    main()
