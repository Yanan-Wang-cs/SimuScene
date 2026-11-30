import json
import os
import shutil
from collections import Counter
import glob
import re
from code_utils import is_rendered, is_playable

def load_launched(txt_file):
    """Return {(scenario_id, response_id): video_path} for every script that was launched, i.e. whose
    Python code was extracted, parsed (sanitize_code) and executed by step2_execute_code.py.

    Each line of the log is "python3 <script.py> <.../video_<id>/video_<id>_<k>.mp4>"; re-runs may
    log the same response more than once, so entries are de-duplicated by (scenario_id, response_id).
    """
    pattern = re.compile(r"video_(\d+)_(\d+)\.mp4")
    launched = {}
    if not os.path.exists(txt_file):
        return launched
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = pattern.search(line)
            if m:
                launched[(int(m.group(1)), int(m.group(2)))] = line.split()[-1]
    return launched

# runs for which human labels exist (our DeepSeek-R1-0528 test responses); judge-vs-human agreement
# is reported only for these, and only if result/humanlabel.txt is present
HUMAN_LABEL_MODELS = {'DeepSeek-R1-0528', 'deepseek0528'}

def test_filter(test_model):
    # optional: result/humanlabel.txt lists the videos that human annotators judged correct
    # (one video name per line); without it, only the judge-based metrics are reported
    human_label_arr = set()
    has_human_labels = os.path.exists('result/humanlabel.txt')
    if has_human_labels:
        with open('result/humanlabel.txt', 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    human_label_arr.add(line.split('/')[-1].replace('.mp4.mp4', '.mp4'))
    video_ids = set()
    video_playable = set()
    concept_video_counts = Counter()
    concept_question_counts = Counter()
    domain_big_video_counts = Counter()
    domain_big_question_counts = Counter()
    domain_diff_level_counts = Counter()
    domain_diff_level_question_counts = Counter()
    diff_level_val_question_counts = Counter()
    diff_level_val_video_counts = Counter()
    test_total_domain_counts = Counter()

    check_folder = f'result/valresult/{test_model}'

    threshold_pass = 0

    file_error = 0
    video_error = 0

    subquestion_true_num = 0
    subquestion_false_num = 0


    subquestion_tt = 0
    subquestion_ff = 0
    subquestion_tf = 0
    subquestion_ft = 0

    # nested funnel over the 334*8 responses: executed ⊇ rendered ⊇ playable ⊇ correct
    # E.R.: code extracted, parsed and launched (the script may still fail or time out afterwards)
    executed = load_launched(f'video/log/code_running_{test_model}.txt')
    rendered = {key: path for key, path in executed.items() if is_rendered(path)}
    playable = {key: path for key, path in rendered.items() if is_playable(path)}
    missing_judgments = []

    for i in range(0, 25040):
        folder_id = 0
        test_json = f'human_modify/val/video_{i}.json'
        if not os.path.exists(test_json):
            continue
        with open(test_json, 'r', encoding='utf-8') as df:
            domain_json = json.load(df)

        concept = domain_json['type']
        diff_level = domain_json['Level']
        domain_big = domain_json['domain']
        num_questions = len(domain_json['vlm_questions']['vlm_questions'])

        # per-domain / per-level denominators cover every test scenario,
        # including those for which no playable video was produced
        diff_level_val_question_counts[diff_level] += 1
        test_total_domain_counts[domain_big] += 1

        question_save = False
        for j in range(8):
            if (i, j) not in playable:
                continue
            video_playable.add(i)
            json_path = f'{check_folder}/batch_{folder_id}/video_{i}/video_{i}_{j}_0.json'
            if not os.path.exists(json_path):
                # playable but no VLM judgment (e.g. judge request failed): counted as not passing
                missing_judgments.append(playable[(i, j)])
                continue
            diff_level_val_video_counts[diff_level] += 1
            gt_video = False
            judge_video = False
            
            if f'video_{i}_{j}.mp4' not in human_label_arr:
                gt_video = False
            else:
                gt_video = True

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data['vlm_result'], (dict, list)):
                video_error += 1
                continue

            vlm_result = data['vlm_result']
            if isinstance(vlm_result, dict):
                vlm_result = [vlm_result]
            score = 0
            # an empty or incomplete judgment (fewer answers than verification questions) is a failure
            if len(vlm_result) < num_questions:
                score += 1
            for k in range(len(vlm_result)):
                if not isinstance(vlm_result[k], dict):
                    file_error += 1
                    score += 1
                    continue

                if str(vlm_result[k].get('result', '')).strip().lower() != 'true':
                    score += 1
            if score <= threshold_pass:
                concept_video_counts[concept] += 1
                domain_big_video_counts[domain_big] += 1
                domain_diff_level_counts[diff_level] += 1
                if not question_save:
                    domain_big_question_counts[domain_big] += 1
                    concept_question_counts[concept] += 1
                    domain_diff_level_question_counts[diff_level] += 1
                    question_save = True
                    
                judge_video = True
                video_ids.add(i) 
            else:
                judge_video = False

            video_path = f'video/save_video/{test_model}/video_{i}/video_{i}_{j}.mp4'
            # if judge_video:
            #     os.makedirs(f'human_rl/{test_model}/true', exist_ok=True)
            #     shutil.copy(video_path, f'human_rl/{test_model}/true/{os.path.basename(video_path)}')
            # else:
            #     os.makedirs(f'human_rl/{test_model}/false', exist_ok=True)
            #     shutil.copy(video_path, f'human_rl/{test_model}/false/{os.path.basename(video_path)}')
                
            if judge_video and gt_video:
                subquestion_tt += 1
            elif not judge_video and not gt_video:
                subquestion_ff += 1
            elif judge_video and not gt_video:
                subquestion_tf += 1
            elif not judge_video and gt_video:
                subquestion_ft += 1
            else:
                raise Exception('?????')

            if judge_video:
                subquestion_true_num += 1
            else:
                subquestion_false_num += 1
    output_file = f'result/output/{test_model}.txt'

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    if missing_judgments:
        print(f'WARNING {test_model}: {len(missing_judgments)} playable videos have no VLM judgment '
              f'(counted as failures); rerun step3_vlmjudge.py for them, e.g. {missing_judgments[0]}')
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"{test_model}: file_error: {file_error}, video_error: {video_error}, "
                f"missing_judgments: {len(missing_judgments)}\n\n\n")
        if has_human_labels and test_model in HUMAN_LABEL_MODELS:
            f.write('VLM & human eval:')
            f.write(f"{test_model}: subquestion_tt: {subquestion_tt}, subquestion_ff: {subquestion_ff}, subquestion_tf: {subquestion_tf}, subquestion_ft: {subquestion_ft}\n")
            f.write(f'Agreement: {(subquestion_tt+subquestion_ff)*100/(subquestion_true_num+subquestion_false_num)}')
        else:
            f.write('VLM evaluate:')
            f.write(f"{test_model}: true: {subquestion_true_num}, false: {subquestion_false_num}\n")

# Avg@8
        f.write(f'''
videos:
Executable Rate (E.R.): {len(executed)*100/(334*8)},
Render Rate (R.R.):{len(rendered)*100/(334*8)},
Playable Rate (P.R.):{len(playable)*100/(334*8)},
Acc:{subquestion_true_num*100/(334*8)}
''')
# Pass@8
        f.write(f'''
questions:
Executable Rate (E.R.): {len({i for i, _ in executed})*100/334},
Render Rate (R.R.):{len({i for i, _ in rendered})*100/334},
Playable Rate (P.R.): {len(video_playable)*100/334},
Acc:{len(video_ids)*100/334}\n\n\n
''')

        
        rows = []
        for domain, count in domain_big_video_counts.items():
            rows.append((domain, count))
        rows_sorted = sorted(rows, key=lambda x: (x[0], -x[1]))  # (big asc, count desc)
        f.write("Correct answers in each domain Avg8:\n")
        f.write("Domain,\t\tCount\n")
        for concept, count in rows_sorted:
            f.write(f"{concept}\t\t{count*100/(8*test_total_domain_counts[concept])}\n")

        f.write("\n\n\n\n")

        rows = []
        for domain, count in domain_big_question_counts.items():
            rows.append((domain, count))
        rows_sorted = sorted(rows, key=lambda x: (x[0], -x[1]))  # (big asc, count desc)
        f.write("Correct answers in each domain pass8:\n")
        f.write("Domain,\t\tCount\n")
        for domain, count in rows_sorted:
            f.write(f"{domain}\t\t{count*100/test_total_domain_counts[domain]}\n")

        f.write("\n\n\n\n")
        rows = []
        for concept, count in concept_question_counts.items():
            rows.append((concept, count))
        rows_sorted = sorted(rows, key=lambda x: (x[0], -x[1]))  # (big asc, count desc)
        f.write("Correct answers in each topic:\n")
        f.write("Topic,\t\tCount\n")
        for topic, count in rows_sorted:
            f.write(f"{topic},\t\t{count}\n")

        # f.write('\n\n\n\n')
        # f.write(f"{test_model}: domain_big_video_counts: {domain_big_video_counts}\n")
        # f.write(f"{test_model}: domain_big_question_counts: {domain_big_question_counts}\n")
        # f.write(f"{test_model}: test_total_domain_counts: {test_total_domain_counts}\n")

        # for level, count in domain_diff_level_counts.items():
        #     f.write(f"{test_model}: video_level_counts:\n")
        #     f.write(f"{level}: {count/diff_level_val_video_counts[level]}\n") 
        # f.write('\n\n\n\n')

        # for level, count in domain_diff_level_question_counts.items():
        #     f.write(f"{test_model}: question_level_counts:\n")
        #     f.write(f"{level}: {count/diff_level_val_question_counts[level]}\n") 
        # f.write('\n\n\n\n')
        # f.write("\n") 

    
    
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Compute E.R. / R.R. / P.R. / Acc. (Avg@8 and Pass@8) for evaluated models.')
    parser.add_argument('models', nargs='+',
                        help='model names, as passed to step2_execute_code.py --process_batch')
    for name in parser.parse_args().models:
        test_filter(name)
        print(open(f'result/output/{name}.txt', encoding='utf-8').read().split('Correct answers in each topic')[0])
