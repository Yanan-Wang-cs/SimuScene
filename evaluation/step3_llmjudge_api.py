"""
Text-only LLM-as-judge baseline through an OpenAI-compatible chat/completions API.

For every response of the model under test, the program that step2_execute_code.py would run
(code_utils.main_code_block: thinking removed, longest code block) is sent to the judge together
with the scenario description and the verification questions extended by two text-only checks
("Does the code execute without errors?", "Does the code generate and save a video?"); see
judge_prompt.llm_judge_prompt. The judge never runs the code or sees a video. A response passes
only if every question is judged true; a response without code fails without calling the judge.

Input: llm_response/simuphy_genvideo_trained_responses8_<MODEL>.jsonl
    {"messages": [...], "video_index": <id>, "responses": [<str> x 8]}

Output: one JSON line per response (same layout as step3_vlmjudge_api.py), appended as soon as
the answer arrives, e.g.
    {"id": 10, "document": "human_modify/val/video_10.json", "video": "video_10/video_10_0.mp4",
     "model": "gpt-5-mini", "judge": "llm", "responses": ["[ {...}, ... ]"], "usage": {...}, ...}
Re-running the same command resumes: responses that already have an answer are skipped and
failed ones are retried.

Dependencies: pip install opencv-python requests

Usage:
    export OPENAI_API_KEY=sk-xxx
    # print one filled prompt without calling the API
    python step3_llmjudge_api.py --responses /path/to/simuphy_genvideo_trained_responses8_deepseek0528.jsonl \
        --model gpt-5-mini --dry_run
    # quick test on two responses
    python step3_llmjudge_api.py --responses ... --model gpt-5-mini --only video_10_0,video_10_2
    # full run
    python step3_llmjudge_api.py --responses ... --model gpt-5-mini --workers 8
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from code_utils import main_code_block
from judge_prompt import llm_judge_prompt, llm_judge_questions
from step3_vlmjudge_api import post

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--responses', required=True, help='simuphy_genvideo_trained_responses8_<MODEL>.jsonl')
    p.add_argument('--model', required=True, help='judge model name on the API, e.g. gpt-5-mini')
    p.add_argument('--output', default=None,
                   help='output jsonl (default: simuphy_llmjudge_<judge>_<responses name>.jsonl next to --responses)')
    p.add_argument('--val', default=os.path.join(HERE, '..', 'data', 'val.jsonl'),
                   help='test set with the scenario descriptions and verification questions')
    p.add_argument('--api_url', default=os.environ.get('OPENAI_API_URL', 'https://api.openai.com/v1/chat/completions'))
    p.add_argument('--reasoning_effort', default=None,
                   help='optional, e.g. minimal/low/medium/high for GPT-5 models')
    p.add_argument('--temperature', type=float, default=0,
                   help='optional; GPT-5 models only accept the default')
    p.add_argument('--stream', action='store_true',
                   help='stream the answer (needed when a request takes >100 s behind Cloudflare)')
    p.add_argument('--workers', type=int, default=4, help='concurrent requests')
    p.add_argument('--retries', type=int, default=5)
    p.add_argument('--timeout', type=int, default=600, help='per-request timeout in seconds')
    p.add_argument('--only', default=None, help='comma-separated response names, e.g. video_10_0,video_10_2, or video_10')
    p.add_argument('--limit', type=int, default=None, help='only process the first N responses')
    p.add_argument('--dry_run', action='store_true', help='print the first filled prompt and exit')
    return p.parse_args()


def load_scenarios(val_path):
    """data_index -> (description, [verification questions])."""
    scenarios = {}
    with open(val_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            vq = item['vlm_questions']
            if vq.get('enableAnnotator') == 'No' or not vq.get('vlm_questions'):
                continue
            scenarios[int(item['data_index'])] = (item['question'], [q['question'] for q in vq['vlm_questions']])
    return scenarios


def list_tasks(responses_path, scenarios, only=None):
    """[(scenario_id, response_id, name, response)] for every response of a test scenario."""
    wanted = set(only.split(',')) if only else None
    tasks = []
    with open(responses_path, 'r', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f'{responses_path}: line {n} is not valid JSON ({e}); the file looks truncated or '
                         f'corrupted (e.g. an incomplete copy) - compare its size / md5 with the original')
            sid = int(item['video_index'])
            if sid not in scenarios:
                continue
            for k, response in enumerate(item.get('responses') or []):
                name = f'video_{sid}_{k}'
                if wanted and name not in wanted and f'video_{sid}' not in wanted:
                    continue
                tasks.append((sid, k, name, response))
    tasks.sort(key=lambda t: (t[0], t[1]))
    return tasks


def build_prompt(scenarios, sid, code):
    description, questions = scenarios[sid]
    return llm_judge_prompt(description, code, llm_judge_questions(questions))


def judge(args, api_key, scenarios, sid, k, name, response):
    record = {'id': sid, 'document': f'human_modify/val/video_{sid}.json', 'video': f'video_{sid}/{name}.mp4',
              'model': args.model, 'judge': 'llm', 'responses': [None]}
    start = time.time()
    code = main_code_block(response) if isinstance(response, str) else None
    if code is None:
        # no extractable program: fails like a non-executable response, no API call
        record.update(error='no code in response', no_code=True, latency=0.0)
        return record
    body = {'model': args.model,
            'messages': [{'role': 'user', 'content': build_prompt(scenarios, sid, code)}]}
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
    """Responses that are finished: answered by the judge, or without code (nothing to retry)."""
    done = set()
    if os.path.exists(output):
        with open(output, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (item.get('responses') and item['responses'][0]) or item.get('no_code'):
                    done.add(item['video'])
    return done


def main():
    args = parse_args()
    scenarios = load_scenarios(args.val)
    tasks = list_tasks(args.responses, scenarios, args.only)
    if args.dry_run:
        for sid, k, name, response in tasks:
            code = main_code_block(response) if isinstance(response, str) else None
            if code is not None:
                print(f'# {name}\n' + build_prompt(scenarios, sid, code))
                return
        sys.exit('no response with code found')

    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        sys.exit('please set OPENAI_API_KEY')
    base = os.path.basename(args.responses).replace('simuphy_genvideo_trained_responses8_', '').replace('.jsonl', '')
    output = args.output or os.path.join(os.path.dirname(os.path.abspath(args.responses)),
                                         f"simuphy_llmjudge_{args.model.replace('/', '_')}_{base}.jsonl")
    done = load_done(output)
    todo = [t for t in tasks if f'video_{t[0]}/{t[2]}.mp4' not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{len(tasks)} responses found, {len(done)} already finished, {len(todo)} to judge -> {output}')

    lock = threading.Lock()
    n_ok = n_fail = n_nocode = 0
    tokens_in = tokens_out = 0
    with open(output, 'a', encoding='utf-8') as fout, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(judge, args, api_key, scenarios, *t) for t in todo]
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
            elif rec.get('no_code'):
                n_nocode += 1
            else:
                n_fail += 1
                print(f"[fail] {rec['video']}: {rec.get('error')}")
            if i % 20 == 0 or i == len(todo):
                print(f'{i}/{len(todo)} done (ok {n_ok}, no code {n_nocode}, failed {n_fail}); '
                      f'tokens so far: prompt {tokens_in}, completion {tokens_out}', flush=True)
    print(f'finished: ok {n_ok}, no code {n_nocode}, failed {n_fail}. Re-run the same command to retry failures.')


if __name__ == '__main__':
    main()
