"""
Simple LLM Client Usage Examples

This shows how to use the LLMClient from utils.py in your own projects.
The LLMClient already handles server discovery, load balancing, rate limiting, and error handling.
"""

import asyncio
from utils import LLMClient
import os
import pandas as pd
import json
import re
from tqdm import tqdm
import sys

Model_name = "deepseek-ai/DeepSeek-R1-0528"
savejsonl = True
json_arr = []

def clean_response(text):
    # Remove <think> tags and their content
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
def extract_triple_single_quote_json(text):
    # Regex pattern to match content inside ''' '''
    pattern = r"```json(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    return matches

def create_prompt(question, all_vlm_questions):
    return f"""You are an annotator.

You are given a motion description:

{question}

You are also given a set of related visual verification questions:

{all_vlm_questions}

Assume that the answers to all of these questions are "Yes".

Determine whether the questions in {all_vlm_questions} are sufficient to fully judge the entire motion described in {question}. Your response should be either "Yes" or "No".

If your answer is "Yes", summarize the key noun phrases in the motion description and describe their relationships. For example, "a red ball is moving toward a blue ball".

The output should be in JSON format with the following structure:

{{
  "enableAnnotator": "Yes or No",
  "summarize": "A red ball is moving toward a blue ball.",
  "vlm_questions": [
    {{
    "index": "index number",
    "question": "question1",
    "weight": "0-1 scale, where 0 is not important and 1 is very important"
    }}
  ]
}}

"""

# the 52 concepts (same order as step1/step2) and their domains
TOPIC_DOMAIN = {}
for _domain, _topics in {
    'Mechanics': ['gravity', 'elastic force', 'Linear Motion', 'Curvilinear Motion', 'Circular Motion', 'Relative Motion',
                  'Friction', 'Kinetic Energy', 'Potential Energy', 'Conservation of Mechanical Energy', 'Linear Momentum',
                  'Impulse', 'Conservation of Momentum', 'Simple Pendulum', 'Spring Oscillator', 'Damped Oscillation',
                  'Driven Oscillation', 'Resonance', 'Moment of Inertia', 'Angular Momentum', 'Torque', 'Rotational Motion',
                  'Elastic Collision', 'Inelastic Collision'],
    'Fluid_Mechanics': ['Fluid Dynamics', 'Fluid Statics'],
    'Thermodynamics': ['Pressure', 'Temperature', 'Heat', 'Ideal Gas Law'],
    'Electromagnetism': ['Coulomb\'s Law', 'Electric Field', 'Electric Potential', 'Gauss\'s Law', 'Electric Current',
                         'Resistance', 'Ohm\'s Law', 'Capacitance', 'Inductance', 'Magnetic Field', 'Ampère\'s Law',
                         'Magnetic Flux', 'Faraday\'s Law of Electromagnetic Induction', 'Lenz\'s Law', 'Self-Inductance',
                         'Mutual Inductance'],
    'Optics': ['Reflection of Light', 'Refraction of Light', 'Lens', 'Interference of Light', 'Diffraction of Light',
               'Polarization'],
}.items():
    for _topic in _topics:
        TOPIC_DOMAIN[_topic] = _domain

def parse_vision_questions(all_questions):
    """Parse the VisionQuestions column written by step2 (a JSON list, possibly inside ```json fences)."""
    if type(all_questions) != str:
        return all_questions
    text = all_questions.strip()
    fenced = extract_triple_single_quote_json(text)
    if fenced:
        text = fenced[0].strip()
    try:
        return json.loads(text)
    except:
        fixed = text.replace('\\(', '\\\\(').replace('\\)', '\\\\)')
        return json.loads(fixed)

async def get_response(client, question, id, level, all_questions, topic=None):
    if type(all_questions) == str and all_questions.strip() == 'no':
        return
    folder_id = int(id) // 2500
    vlm_questions = parse_vision_questions(all_questions)

    all_questions = ''
    for j in range(len(vlm_questions)):
        all_questions += f'{j+1}. {vlm_questions[j]["question"]}'
    messages = [
        {
            "role": "user",
            "model": "deepseek-ai/DeepSeek-R1-0528",
            "content": 
                [{
                    "type": "text", 
                    "text": create_prompt(question, all_questions)
                }]
        }]
    if savejsonl:
        json_arr.append({
            "messages": messages,
            "id": id,
            "question": question,
            "level": level,
            "type": topic.replace(" ", "_") if topic else None,
            "domain": TOPIC_DOMAIN.get(topic),
        })
        return
    responses = await client.process_all_inputs([messages], model=Model_name)
    try:
        result = clean_response(responses[0][0])
        try:
            json.loads(result)
        except:
            result = extract_triple_single_quote_json(result)
        json_folder = f'verify/batch_{folder_id}/video_{id}'
        os.makedirs(json_folder, exist_ok=True)
        save_json = {
            "question": question,
            "Level": level,
            "vlm_questions": result,
            "id": id,
        }
        with open(f'{json_folder}/video_{id}.json', 'w', encoding='utf-8') as f:
            json.dump(save_json, f, indent = 4, ensure_ascii=False)
    except:
        print('error:', responses)

async def main():
    # the client is only used when savejsonl is False (direct online calls)
    client = None if savejsonl else LLMClient(model=Model_name, timeout_seconds=10000, temperature=0.5)
    # input: plausible scenarios + verification questions written by step2_plausibility_and_vlm_question.py
    id = 0
    for topic in TOPIC_DOMAIN:
        csv_path = f'generated/filtered_questions_{topic.replace(" ", "_")}.csv'
        if not os.path.exists(csv_path):
            print(f'missing: {csv_path}')
            continue
        df = pd.read_csv(csv_path)
        for _, row in tqdm(df.iterrows(), total=len(df), desc=topic):
            try:
                await get_response(client, row['Questions'], id, row['Level'], row['VisionQuestions'], topic)
            except Exception as e:
                print('error:', csv_path, id, e)
            id += 1
    if savejsonl:
        with open("run.jsonl", "w", encoding="utf-8") as f:
            for item in json_arr:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
     
def process_jsonl():
    with open("run_responses.jsonl", "r", encoding="utf-8") as f:
        for i, row in tqdm(enumerate(f)):
            item = json.loads(row)
            folder_id = int(item['id']) // 2500
            id = item['id']
            level = item['level']
            
            for response in item['responses']:
                result = clean_response(response)
                try:
                    json.loads(result)
                except:
                    result = extract_triple_single_quote_json(result)
                if type(result) == list:
                    if len(result) == 0:
                        result = '{"enableAnnotator": "No"}'
                    else:
                        result = result[0]
                result = json.loads(result)
                json_folder = f'result/verify/batch_{folder_id}/video_{id}'
                os.makedirs(json_folder, exist_ok=True)
                save_json = {
                    "question": item['question'],
                    "Level": level,
                    "vlm_questions": result,
                    "type": item.get('type'),
                    "domain": item.get('domain'),
                }
                with open(f'{json_folder}/video_{id}.json', 'w', encoding='utf-8') as f:
                    json.dump(save_json, f, indent = 4, ensure_ascii=False)




if __name__ == "__main__":
    if sys.argv[1] == 'main':
        print('get run.jsonl')
        asyncio.run(main())
    elif sys.argv[1] == 'process_jsonl':
        print('process_jsonl')
        process_jsonl()
