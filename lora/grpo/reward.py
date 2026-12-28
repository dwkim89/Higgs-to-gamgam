"""GRPO reward = the existing verifiable grader. For each sampled completion, common.grade() returns
correct/incorrect (numeric tolerance, label match, or executing generated code against hidden tests).
This IS the reward signal gen_data.py:494 already uses to vet reference answers. 1.0 correct / 0.0 wrong.
"""
import sys, pathlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # lora/ on path
from common import grade

def _text(c):
    """trl passes conversational completions as [{'role','content'}]; plain ones as str."""
    return c[-1]["content"] if isinstance(c, list) else c

def grade_reward(completions, grader, **kwargs):
    """trl reward_func: completions + the dataset's `grader` column -> list of 0.0/1.0."""
    texts = [_text(c) for c in completions]
    with ThreadPoolExecutor(8) as ex:
        return [1.0 if ok else 0.0 for ok in ex.map(lambda tg: grade(*tg), zip(texts, grader))]

if __name__ == "__main__":  # self-check
    g_num = {"kind": "nums", "vals": [4.0], "rtol": 0.02}
    g_choice = {"kind": "choice", "options": ["signal", "background"], "correct": "signal"}
    r = grade_reward(
        ["Final answer: 4.0", "Final answer: 7", [{"role": "assistant", "content": "Final answer: signal"}]],
        [g_num, g_num, g_choice])
    assert r == [1.0, 0.0, 1.0], r
    print("reward self-check ok:", r)
