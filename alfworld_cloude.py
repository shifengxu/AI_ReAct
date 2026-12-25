import os
os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/alfworld-data")

import json
import shutil
import subprocess
import tempfile

# Uses your Claude Code login (subscription) instead of an API key.
# IDE-started kernels may not have ~/.local/bin on PATH, so check it too.
CLAUDE = shutil.which("claude") or shutil.which("claude", path=os.path.expanduser("~/.local/bin"))
if CLAUDE is None:
    raise RuntimeError("Claude Code not found: install it here and log in with `claude`")

# An API key in the environment would take priority over the subscription.
CLAUDE_ENV = {
    k: v for k, v in os.environ.items()
    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
}

SYSTEM = """
You are the player in a text-based household game. Reply with only your 
next move, on one line, in the format the examples use. A move is either a 
game action or a 'think:' line, which is a brief note to the reader stating 
the plan or progress in the game. It is a summary, not your internal 
reasoning. Do not write the '>' or the game's observation."""

def llm(prompt, stop=None):  # stop is unused; we keep only the first line
    result = subprocess.run(
        [
            CLAUDE, "-p",
            "--model", "claude-opus-5-6",
            "--effort", "low",
            "--system-prompt", SYSTEM,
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


import yaml
from alfworld.agents.environment import get_environment

with open('base_config.yaml') as reader:
 config = yaml.safe_load(reader)

split = "eval_out_of_distribution"

alf_env = get_environment(config["env"]["type"])(config, train_eval=split)
alf_env = alf_env.init_env(batch_size=1)


def process_ob(ob):
    # the ob may be like: "You arrive at cabinet 1. On the cabinet 1, you see a bowl 1."
    if ob.startswith('You arrive at '):
        ob = ob[ob.find('. ') + 2:]
    return ob

prompt_file = './prompts/alfworld_3prompts.json'
with open(prompt_file, 'r') as f:
    alfworld_json_dict = json.load(f)

import sys

def alfworld_run(prompt, to_print=True, ob=''):
    init_prompt = prompt + ob + '\n>'
    prompt = ''
    if to_print:
        print(ob)
        sys.stdout.flush()
    """
    The action from llm() may be like:
        - think: Bowl 1 is clean, but putting it in cabinet 1 did not work and neither did opening it. Next, I'll try another cabinet, starting with cabinet 2.
        - go to shelf 1
        - clean bowl 1 with sinkbasin 1
    The observation, reward, done, info = alf_env.step([action]) are like:
        - observation: ('You arrive at cabinet 1. On the cabinet 1, you see a bowl 1.',)
        - reward     : (0,)
        - done       : (False,)
        - info       : {
            'extra.gamefile': [None], 
            'won': [False], 
            'admissible_commands': [[
                'examine cabinet 1',   'go to cabinet 2',       'go to cabinet 3',     'go to cabinet 4',    'go to cabinet 5', 
                'go to cabinet 6',     'go to coffeemachine 1', 'go to countertop 1',  'go to countertop 2', 'go to countertop 3', 
                'go to drawer 1',      'go to drawer 2',        'go to drawer 3',      'go to fridge 1',     'go to garbagecan 1', 
                'go to microwave 1',   'go to shelf 1',         'go to shelf 2',       'go to shelf 3',      'go to sinkbasin 1', 
                'go to stoveburner 1', 'go to stoveburner 2',   'go to stoveburner 3', 'go to stoveburner 4','go to toaster 1',
                'help',                'inventory',             'look',                'take bowl 1 from cabinet 1'
            ]]
            }
    """
    for i in range(1, 50):
        action = llm(init_prompt + prompt, stop=['\n']).strip()
        observation, reward, done, info = alf_env.step([action])
        observation, reward, done = process_ob(observation[0]), info['won'][0], done[0]
        if action.startswith('think:'):
            observation = 'OK.'
        if to_print:
            if action.startswith('think:'):
                print(f'Think   {i}: {action[len("think:"):].strip()}')
            else:
                print(f'Action  {i}: {action}')
            print(f'Observe {i}: {observation}')
            sys.stdout.flush()
        prompt += f' {action}\n{observation}\n>'
        if done:
            return reward
    return 0

def main():
    prefixes = {
        'pick_and_place': 'put',
        'pick_clean_then_place': 'clean',
        'pick_heat_then_place': 'heat',
        'pick_cool_then_place': 'cool',
        'look_at_obj': 'examine',
        'pick_two_obj': 'puttwo'
    }
    count_arr= [0] * 6
    reward_arr = [0] * 6
    alf_env.seed(43)

    """
    ob, info = alf_env.reset()
    the ob is like: 
        ('-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, you see a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a countertop 1, a garbagecan 1, a handtowelholder 2, a handtowelholder 1, a sinkbasin 2, a sinkbasin 1, a toilet 1, a toiletpaperhanger 1, and a towelholder 1.\n\nYour task is to: put a soapbottle in toilet.',)
    the info is like:
        {'extra.gamefile': ['/home/user1/alfworld-data/json_2.1.1/valid_unseen/pick_and_place_simple-SoapBottle-None-Toilet-424/trial_T20190907_004404_604165/game.tw-pddl'],
         'won': [False], 
         'admissible_commands': 
            [[  'go to cabinet 1', 
                'go to cabinet 2', 
                'go to cabinet 3', 
                'go to cabinet 4', 
                'go to countertop 1', 
                'go to garbagecan 1', 
                'go to handtowelholder 1', 
                'go to handtowelholder 2', 
                'go to sinkbasin 1', 
                'go to sinkbasin 2', 
                'go to toilet 1', 
                'go to toiletpaperhanger 1', 
                'go to towelholder 1', 
                'help', 
                'inventory', 
                'look'
            ]]
         }
    the prompt is like: Interact with a household to solve a task. Here are two examples.
        You are in the middle of a room. Looking quickly around you, you see a cabinet 4, a cabinet 3, 
        a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 1, a diningtable 3, a diningtable 2,
        a diningtable 1, a drawer 1, a fridge 1, a garbagecan 1, a microwave 1, a sidetable 1, 
        a sinkbasin 1, a stoveburner 4, a stoveburner 3, a stoveburner 2, a stoveburner 1, and a toaster 1.
        Your task is to: clean some apple and put it in sidetable.
        > think: To solve the task, I need to find and take an apple, then clean it with sinkbasin, then put it in sidetable.
        OK.
        > think: First I need to find an apple. An apple is more likely to appear in fridges (1), diningtable (1-3), 
        sidetable (1), countertop (1), sinkbasin (1), garbagecan (1). I can check one by one, starting with fridge 1.
        OK.
        > go to fridge 1
        The fridge 1 is closed.
        > open fridge 1
        You open the fridge 1. The fridge 1 is open. In it, you see a lettuce 2, a mug 2, a potato 2, and a tomato 1.
        > go to diningtable 1
        On the diningtable 1, you see nothing.
        > go to diningtable 2
        On the diningtable 2, you see a pineapple 1.
        > go to diningtable 3
        On the diningtable 3, you see a bowl 2, a bowl 1, a bread 2, and a bread 1.
        > go to sidetable 1
        On the sidetable 1, you see a cup 1, a lettuce 1, a peppershaker 3, a potato 1, and a saltshaker 1.
        > go to countertop 1
        On the countertop 1, you see a butterknife 1, a dishsponge 1, and a soapbottle 1.
        > go to sinkbasin 1
        On the sinkbasin 1, you see a cup 2, a egg 1, a mug 1, and a potato 3.
        > go to garbagecan 1
        On the garbagecan 1, you see a apple 3, and a egg 3.
        > think: Now I find an apple (3). Next, I need to take it.
        OK.
        > take apple 3 from garbagecan 1
        You pick up the apple 3 from the garbagecan 1.
        > think: Now I take an apple (3). Next, I need to go to sinkbasin (1) and clean it.
        OK.
        > go to sinkbasin 1
        On the sinkbasin 1, you see a cup 2, a egg 1, a mug 1, and a potato 3.
        > clean apple 3 with sinkbasin 1
        You clean the apple 3 using the sinkbasin 1.
        > think: Now I clean an apple (3). Next, I need to put it in/on sidetable 1.
        OK.
        > go to sidetable 1
        On the sidetable 1, you see a cup 1, a lettuce 1, a peppershaker 3, a potato 1, and a saltshaker 1.
        > put apple 3 in/on sidetable 1
        You put the apple 3 in/on the sidetable 1.
        You are in the middle of a room. Looking quickly around you, you see a cabinet 13, a cabinet 12, 
        a cabinet 11, a cabinet 10, a cabinet 9, a cabinet 8, a cabinet 7, a cabinet 6, a cabinet 5, 
        a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a coffeemachine 1, a countertop 1, a diningtable 1, 
        a drawer 1, a fridge 1, a garbagecan 1, a microwave 1, a shelf 3, a shelf 2, a shelf 1, 
        a sinkbasin 1, a stoveburner 4, a stoveburner 3, a stoveburner 2, a stoveburner 1, and a toaster 1.
        Your task is to: put a clean lettuce in diningtable.
        > think: To solve the task, I need to find and take a lettuce, then clean it with sinkbasin, then put it in diningtable.
        OK.
        > think: First I need to find a lettuce. A lettuce is more likely to appear in fridge (1), diningtable (1), 
        sinkbasin (1), stoveburner (1-3), cabinet (1-13). I can check one by one, starting with fridge 1.
        OK.
        > go to fridge 1
        The fridge 1 is closed.
        > open fridge 1
        You open the fridge 1. The fridge 1 is open. In it, you see a cup 3, a egg 2, a potato 3, and a potato 2.
        > go to diningtable 1
        On the diningtable 1, you see a apple 1, a bread 1, a butterknife 2, a cup 2, a fork 2, a knife 2, a knife 1, 
        a ladle 1, a lettuce 1, a mug 2, a mug 1, a pan 2, a peppershaker 1, a spatula 3, a tomato 2, and a tomato 1.
        > think: Now I find a lettuce (1). Next, I need to take it.
        OK.
        > take lettuce 1 from diningtable 1
        You pick up the lettuce 1 from the diningtable 1.
        > think: Now I take a lettuce (1). Next, I need to go to sinkbasin (1) and clean it.
        OK.
        > go to sinkbasin 1
        On the sinkbasin 1, you see a apple 2, a ladle 2, a spoon 1, and a tomato 3.
        > clean lettuce 1 with sinkbasin 1
        You clean the lettuce 1 using the sinkbasin 1.
        > think: Now I clean a lettuce (1). Next, I need to put it in/on diningtable 1.
        OK.
        > go to diningtable 1
        On the diningtable 1, you see a apple 1, a bread 1, a butterknife 2, a cup 2, a fork 2, a knife 2, 
        a knife 1, a ladle 1, a mug 2, a mug 1, a pan 2, a peppershaker 1, a spatula 3, a tomato 2, and a tomato 1.
        > put lettuce 1 in/on diningtable 1
        You put the lettuce 1 in/on the diningtable 1.
        
        Here is the task.
    """
    for _ in range(1):
        ob, info = alf_env.reset()
        ob = '\n'.join(ob[0].split('\n\n')[1:])
        name = '/'.join(info['extra.gamefile'][0].split('/')[-3:-1])
        print(f"name: {name}")
        # name: pick_clean_then_place_in_recep-Bowl-None-Cabinet-10/trial_T20190909_061158_110530
        reward = 0
        for i, (k, v) in enumerate(prefixes.items()):
            if not name.startswith(k):
                continue
            print(k, v)
            prompt = 'Interact with a household to solve a task. Here are two examples.\n'
            prompt += alfworld_json_dict[f'react_{v}_1'] + "\n"
            prompt += alfworld_json_dict[f'react_{v}_0'] + '\nHere is the task.\n'
            reward = alfworld_run(prompt, ob=ob)
            reward_arr[i] += reward
            count_arr[i] += 1
            break
        # for
        print(_+1, 'reward', reward, 'reward_arr', reward_arr, 'count_arr', count_arr, 'sum(reward_arr)/sum(count_arr)', sum(reward_arr) / sum(count_arr))
        print('------------\n')

if __name__ == '__main__':
    main()
