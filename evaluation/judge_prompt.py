# VLM-as-judge prompt (paper supplementary, Listing 8), shared by
# step3_vlmjudge.py (self-hosted Qwen2.5-VL) and step3_vlmjudge_api.py (OpenAI-compatible API),
# and the text-only LLM-as-judge baseline prompt (supplementary, "VLM-as-Judge versus LLM-as-Judge").

# the two text-only checks added to the visual verification questions for LLM-as-judge
LLM_JUDGE_EXTRA_QUESTIONS = [
    "Does the code execute without errors?",
    "Does the code generate and save a video?",
]


def llm_judge_questions(vlm_questions):
    """Numbered question list for LLM-as-judge: the scenario's visual verification questions
    followed by the two text-only checks (Q' = Q + {q_exec, q_video})."""
    questions = list(vlm_questions) + LLM_JUDGE_EXTRA_QUESTIONS
    return ''.join(f'{k + 1}. {q}\n' for k, q in enumerate(questions))


def llm_judge_prompt(description, code, questions):
    """Text-only LLM-as-judge: the judge sees the scenario description, the generated code and the
    questions from llm_judge_questions(), but never runs the code or sees a video."""
    return f"""You are given a description of a physical scenario, a Python program that is supposed to render an animation (video) of this scenario, and several verification questions. You cannot run the program or watch the video. Your task is to judge each question as true or false based only on reading the code: decide whether the video produced by running this code would satisfy the statement. If the code does not provide enough evidence to confirm the statement, or if the statement contradicts what the code would produce, answer "false".

Code reasoning guidelines:

1. Execution: Judge whether the code would run to completion without errors (e.g., syntax errors, undefined names, wrong library calls, shape mismatches, missing imports).

2. Video output: Judge whether the code actually writes and saves a video file to the output path given on the command line.

3. Rendered content: For visual statements, reason about what the drawing and simulation code would show over time (object positions, trajectories, interactions, boundaries), not about what the comments or variable names claim.

4. Shape and motion: Focus on shape and motion, and ignore material, weight, texture, or color. If the motion computed by the code does not match the statement, answer false.

Input:

- Scenario description: {description}

- Code:
```python
{code}
```

- Questions: {questions}

Output format:

Return a JSON list of objects, one per question, in the given order. Do not include conversational filler or Markdown formatting tags. Each object should contain the following fields:

- "index": The question index.
- "question": The full question text.
- "analysis": A concise step-by-step breakdown of what the code would do versus what the question claims.
- "result": "true" or "false".

Example format:

[
  {{
    "index": "1",
    "question": "The ball rolls along the circular path.",
    "analysis": "The update loop moves the ball by a fixed angular step around a fixed center, so the drawn ball follows a circular path.",
    "result": "true"
  }}
]
"""


def prompt7(questions):
    return f"""You are given a video and several visual verification questions. Your task is to judge each question as true or false based only on what can be seen or reasonably inferred from the video. If the visual evidence is insufficient to confirm the statement, or if the statement directly contradicts the video, answer "false".

Visual reasoning guidelines:

1. Perspective changes: Objects can look different from different angles. For example, a circular path may look curved, straight, or wavy depending on the viewpoint, and a cylinder may look like a circle from the top view or a rectangle from the side view.

2. Simplified or symbolic drawings: The video may use simple shapes or colors to represent real objects. If the motion or layout still matches the description, treat it as true.

3. Container boundaries: If no container is drawn, assume that the video frame is the boundary. If a container is shown, treat it as see-through only if the interior is visible. If something is not visible, do not assume that it is inside the container.

4. Shape and motion: Focus on shape and motion, and ignore assumptions about material, weight, texture, or color. If the described motion does not match the video, such as "slides down" versus actually moving up, answer false.

5. Occlusion: If something is partly hidden, use nearby visual cues to infer how it is moving or positioned.

Input:

- Questions: {questions}

Output format:

Return a JSON list of objects. Do not include conversational filler or Markdown formatting tags. Each object should contain the following fields:

- "index": The question index.
- "question": The full question text.
- "analysis": A concise step-by-step breakdown of what was observed versus what the question claims.
- "result": "true" if visually confirmed, and "false" if contradicted or if the evidence is insufficient.

Example format:

[
  {{
    "index": "1",
    "question": "The ball rolls along the circular path.",
    "analysis": "The red sphere moves in a consistent arc that completes a loop.",
    "result": "true"
  }}
]
"""
