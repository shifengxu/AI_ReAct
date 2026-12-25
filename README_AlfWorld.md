# ReAct Prompting - ALFWorld


## Setup
The code [alfworld_cloude.py](alfworld_cloude.py) uses cloude as LLM service provider. 
The package requirement and virtual environment install are as below.

Create conda virtual environment `ai_react`:
```bash
conda create -n ai_react -c conda-forge --override-channels -y "python=3.10.*=*_cpython" "python_abi=3.10=*_cp310" 

conda activate ai_react

# Compilers and build tools, installed only in this env
conda install -c conda-forge compilers make cmake libffi git -y 
conda deactivate && conda activate ai_react # reload so the compilers are picked up

python -m pip install -U pip
python -m pip install alfworld anthropic pyyaml ipykernel 
 
# Set the data path for this env only, then download the game data 
conda env config vars set ALFWORLD_DATA=$HOME/alfworld-data 
conda deactivate && conda activate ai_react 
alfworld-download 
```

## Some notes
### The prompt contains example
The LLM prompt includes several few-shot examples taken from [prompts/alfworld_3prompts.json](prompts/alfworld_3prompts.json).
Below is the content of one example, `react_put_0`. It interleaves reasoning steps (marked with `think:`) with
actions (such as `go to cabinet 1`), guiding the LLM to generate output in the same format.
```text
You are in the middle of a room. Looking quickly around you, you see a cabinet 4, a cabinet 3, a cabinet 2, a cabinet 1, a countertop 1, a garbagecan 1, a handtowelholder 2, a handtowelholder 1, a sinkbasin 2, a sinkbasin 1, a toilet 1, a toiletpaperhanger 1, and a towelholder 1.
Your task is to: put some spraybottle on toilet.
> think: To solve the task, I need to find and take a sparybottle, then put it on toilet.
OK.
> think: First I need to find a spraybottle. A spraybottle is more likely to appear in cabinet (1-4), countertop (1), toilet (1), sinkbasin (1-2), garbagecan (1). I can check one by one, starting with cabinet 1.
OK.
> go to cabinet 1
On the cabinet 1, you see a cloth 1, a soapbar 1, a soapbottle 1.
> go to cabinet 2
The cabinet 2 is closed.
> open cabinet 2
You open the cabinet 2. The cabinet 2 is open. In it, you see a candle 1, and a spraybottle 2.
> think: Now I find a spraybottle (2). Next, I need to take it.
> take spraybottle 2 from cabinet 2
You pick up the spraybottle 2 from the cabinet 2.
> think: Now I take a spraybottle (2). Next, I need to put it in/on toilet 1.
OK.
> go to toilet 1
On the toilet 1, you see a soapbottle 2.
> put spraybottle 2 in/on toilet 1
You put the spraybottle 2 in/on the toilet 1.
```

### The prompt is cumulative
In each round of function `alfworld_run()` in [prompts/alfworld_3prompts.json](prompts/alfworld_3prompts.json), 
the LLM generates either a reasoning step or an action, which is passed to the ALFWorld environment.
The environment returns an observation. Both the LLM output and the observation are then appended to the prompt,
which becomes the input for the next round.
