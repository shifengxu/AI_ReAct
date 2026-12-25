
######################################################################################### LLM
import os
import subprocess
import tempfile
from shutil import which

# Uses your Claude Code login (subscription) instead of an API key.
# IDE-started kernels may not have ~/.local/bin on PATH, so check it too.
CLAUDE = which("claude") or which("claude", path=os.path.expanduser("~/.local/bin"))
if CLAUDE is None:
    raise RuntimeError("Claude Code not found: install it here and log in with `claude`")

# An API key in the environment would take priority over the subscription.
CLAUDE_ENV = {
    k: v for k, v in os.environ.items()
    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
}

def llm(prompt):  # stop is unused; we keep only the first line
    result = subprocess.run(
        [
            CLAUDE, "-p",
            "--model", "claude-opus-5-6",
            "--effort", "low",
            "--tools", "",               # text only: no file or Linux shell access
            "--safe-mode",               # ignore CLAUDE.md, hooks, plugins, MCP
            "--no-session-persistence",
            "--output-format", "json",
        ],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=CLAUDE_ENV,
        cwd=tempfile.gettempdir(),       # keep project context out of the prompt
        timeout=300,
    )
    try:
        reply = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude -p failed: {result.stderr or result.stdout}") from None
    if result.returncode != 0 or reply.get("is_error"):
        raise RuntimeError(f"claude -p failed: {reply.get('result') or result.stderr}")
    if reply.get("stop_reason") in ("refusal", "max_tokens"):
        raise RuntimeError(f"No usable action: {reply['stop_reason']}")
    text = (reply.get("result") or "").strip()
    if not text:
        raise RuntimeError("Claude returned no text")
    return text.splitlines()[0].lstrip("> ").strip()

######################################################################################### Wiki
import requests
import wikienv, wrappers
wiki_env = wikienv.WikiEnv()
wiki_env = wrappers.HotPotQAWrapper(wiki_env, split="dev")
wiki_env = wrappers.LoggingWrapper(wiki_env)

def wiki_step(action):
    attempts = 0
    while attempts < 10:
        try:
            return wiki_env.step(action)
        except requests.exceptions.Timeout:
            attempts += 1

######################################################################################### ReAct
import json

prompt_file = './prompts/prompts_naive.json'
with open(prompt_file, 'r') as f:
    prompt_dict = json.load(f)

instruction = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types: 
(1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
(2) Lookup[keyword], which returns the next sentence containing keyword in the current passage.
(3) Finish[answer], which returns the answer and finishes the task.
Here are some examples.
"""
webthink_examples = prompt_dict['webthink_simple6']
webthink_prompt = instruction + webthink_examples

def webthink(idx, to_print=True):
    """
    The thought_action could be like:
     - Thought 1: Wendy Schaal voices Francine Smith in the animated show American Dad!. I need to search American Dad! and find who created it.
     - Thought 2: The search returned an empty observation, so I'm relying on what I already know.
        American Dad! was created by Seth MacFarlane, Mike Barker, and Matt Weitzman, and Wendy Schaal voices Francine Smith in it.
    The action could be:
     - Search[American Dad!]
     - Finish[Seth MacFarlane, Mike Barker, and Matt Weitzman]
    """
    question = wiki_env.reset(idx=idx)
    if to_print:
        print(idx, question)
    prompt = webthink_prompt + question + "\n"
    n_calls, n_badcalls = 0, 0
    done, info, r = None, None, None
    for i in range(1, 8):
        n_calls += 1
        thought_action = llm(prompt + f"Thought {i}:")
        delimiter = f"\nAction {i}: "
        print(f"thought_action: {thought_action}") if to_print else None
        if delimiter in thought_action:
            thought, action = thought_action.strip().split(delimiter)
        else:
            n_badcalls += 1
            n_calls += 1
            thought = thought_action.strip().split('\n')[0]
            action = llm(prompt + f"Thought {i}: {thought}\nAction {i}:").strip()
        prefix = f"Thought {i}:"
        if thought.startswith(prefix):
            thought = thought[len(prefix):].strip()
        prefix = f"Action {i}:"
        if action.startswith(prefix):
            action = action[len(prefix):].strip()
        obs, r, done, info = wiki_step(action[0].lower() + action[1:])
        obs = obs.replace('\\n', '')
        step_str = f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n"
        prompt += step_str
        if to_print:
            print(step_str)
        if done:
            break
    # for
    if not done:
        obs, r, done, info = wiki_step("finish[]")
    if to_print:
        print(f"info: {info}", '\n')
        print(f"n_calls: {n_calls}; n_badcalls: {n_badcalls}")
    info.update({'n_calls': n_calls, 'n_badcalls': n_badcalls, 'traj': prompt})
    return r, info

######################################################################################### main
def main():
    import random
    import time
    idxs = list(range(7405))
    random.Random(233).shuffle(idxs)

    rs = []
    old_time = time.time()
    for i in idxs[0:3]:
        r, info = webthink(i, to_print=True)
        rs.append(info['em'])
        avg_time = (time.time() - old_time) / len(rs)
        print(sum(rs), len(rs), sum(rs) / len(rs), f"avg_time:{avg_time:.2f}")
        print('-----------')
        print()
    # for

if __name__ == '__main__':
    main()

""" Output sample
3687 Question: What movie did actress Irene Jacob complete before the American action crime thriller film directed by Stuart Bird?
thought_action: The film is most likely ***Incognito*** (1997), though I'm answering from memory and haven't looked it up on Wikipedia.
Thought 1: The film is most likely ***Incognito*** (1997), though I'm answering from memory and haven't looked it up on Wikipedia.
Action 1: Search[Irène Jacob]
Observation 1:

thought_action: Thought 2: The search returned nothing, so I'm relying on memory here. The American action crime thriller directed by Stuart Baird (spelled "Bird" in the question) is U.S. Marshals (1998), which features Irène Jacob. Her film before that was Incognito (1997), a crime thriller directed by John Badham. I haven't confirmed this against Wikipedia.
Thought 2: The search returned nothing, so I'm relying on memory here. The American action crime thriller directed by Stuart Baird (spelled "Bird" in the question) is U.S. Marshals (1998), which features Irène Jacob. Her film before that was Incognito (1997), a crime thriller directed by John Badham. I haven't confirmed this against Wikipedia.
Action 2: Finish[Incognito]
Observation 2: Episode finished, reward = 0


info: {'steps': 2, 'answer': 'Incognito', 'gt_answer': 'Beyond the Clouds', 'question_idx': 3687, 'reward': False, 'em': False, 'f1': 0}

n_calls: 4; n_badcalls: 2
0 1 0.0 avg_time:25.04
-----------

6238 Question: Who created the show with Wendy Schaal doing the voice of Francine?
thought_action: I need to search Wendy Schaal, find the show in which she voices Francine, then find who created that show.
Thought 1: I need to search Wendy Schaal, find the show in which she voices Francine, then find who created that show.
Action 1: Search[Wendy Schaal]
Observation 1:

thought_action: Thought 2: The search for Wendy Schaal returned nothing, but I know from memory that she voices Francine Smith in American Dad!. The show was created by Seth MacFarlane, Mike Barker, and Matt Weitzman. This comes from my own knowledge, not from an observation.
Thought 2: The search for Wendy Schaal returned nothing, but I know from memory that she voices Francine Smith in American Dad!. The show was created by Seth MacFarlane, Mike Barker, and Matt Weitzman. This comes from my own knowledge, not from an observation.
Action 2: Finish[Seth MacFarlane, Mike Barker, and Matt Weitzman]
Observation 2: Episode finished, reward = 0


info: {'steps': 2, 'answer': 'Seth MacFarlane, Mike Barker, and Matt Weitzman', 'gt_answer': 'Seth MacFarlane', 'question_idx': 6238, 'reward': False, 'em': False, 'f1': 0.4444444444444445}

n_calls: 4; n_badcalls: 2
0 2 0.0 avg_time:19.19
-----------

5388 Question: What objects were carried into battle by these naval ships for qhich the QF 6-pounder Hotchkiss were introduced to defend against?
thought_action: I need to search QF 6-pounder Hotchkiss, find which naval ships it was introduced to defend against, then find what objects those ships carried into battle.
Thought 1: I need to search QF 6-pounder Hotchkiss, find which naval ships it was introduced to defend against, then find what objects those ships carried into battle.
Action 1: Search[QF 6-pounder Hotchkiss]
Observation 1:

thought_action: Thought 2: The search returned nothing, so I'm relying on my own knowledge here. The QF 6-pounder Hotchkiss was a light naval gun introduced in the 1880s to defend larger warships against small, fast torpedo boats. Torpedo boats were designed to carry torpedoes into battle, so the answer is torpedoes.
Thought 2: The search returned nothing, so I'm relying on my own knowledge here. The QF 6-pounder Hotchkiss was a light naval gun introduced in the 1880s to defend larger warships against small, fast torpedo boats. Torpedo boats were designed to carry torpedoes into battle, so the answer is torpedoes.
Action 2: Finish[torpedoes]
Observation 2: Episode finished, reward = 1


info: {'steps': 2, 'answer': 'torpedoes', 'gt_answer': 'torpedoes', 'question_idx': 5388, 'reward': True, 'em': True, 'f1': 1.0}

n_calls: 4; n_badcalls: 2
1 3 0.3333333333333333 avg_time:17.60
-----------
"""