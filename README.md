# Block Grid

A 3D block world where LLM agents live, and control their bodies by writing small Python programs.

## What it is

A 250x250 block world, seen in third person with a camera you can rotate, tilt and zoom (grass, dirt, sand, water, stone mountains with ore, trees, cows) that you walk around in, shared with five agents named Claude, Ember, Fern, Iris and Sol. Each agent is a model on OpenRouter with its own mind, body and inventory. You talk to them in a Minecraft-style proximity chat: only those within 24 blocks hear you.

The interesting part is how they move. An agent gets no "go to" or "follow" command. It gets a handful of primitives (`me()`, `block()`, `move()`, `jump()`, `dig()`, `place()` and a few more) and has to write a short Python program out of them for everything it wants its body to do. There is no pathfinding, following or automatic jumping: the agents build those themselves.

A sibling experiment in LLM embodiment is [astra-plays-minecraft](https://github.com/mrconter1/astra-plays-minecraft), where the model plays real Minecraft from screenshots instead.

## Status

Written in October 2026 as an experiment; it runs, and there is no hosted version. The one measurement taken (2026-10-17, five agents on the same 2-minute job):

| Model | Calls | Median reply | Cost |
|---|---|---|---|
| Claude Opus 5.5 (the default) | 64 | 6.0 s | about $0.93 per minute |
| Claude Sonnet 5.5 | 111 | 3.2 s | about $0.70 per minute |

Opus talked less and split the work more cleanly. The logs behind these figures are not checked in.

## Run

Needs Python 3, a GPU driver with OpenGL 3.3, and an OpenRouter API key. Developed on Windows.

    pip install -r requirements.txt
    copy .env.example .env   # then put your OpenRouter key in it
    python game.py

The game opens as a borderless window covering one whole monitor. On Windows with several monitors it picks the middle one, counting left to right (with two, the left one). Esc quits.

Options:

| | |
|---|---|
| `BLOCK_GRID_MODEL` in `.env` | which model the agents use (default `anthropic/claude-opus-5.5`; `anthropic/claude-sonnet-5.5` is faster and cheaper per call) |
| `BLOCK_GRID_AGENTS` | how many agents live in the world (default all five; `2` keeps the first two) |
| `BLOCK_GRID_PLAYER` | your name in the world and the chat (default `Rasmus`); set it in the shell, it is read before `.env` is loaded |
| `BLOCK_GRID_CHECKIN` | seconds between an agent's check-ins (default 5, 0 = only on events) |
| `BLOCK_GRID_REASONING` | hidden reasoning effort (default `medium`) |
| `--seed N` | reproduces a world |
| `--program FILE`, `--program2 FILE` | run a program as Claude / as Ember, for testing without the LLM |
| `--bench` | measures frame times at every zoom level |

## Controls

| Key | Action |
|---|---|
| WASD / arrows | walk (follows the camera: W is away from it) |
| Shift | run |
| Space | jump (one block up; two is a wall) |
| Middle mouse drag (or Ctrl + mouse) | rotate the camera (sideways) and tilt it (up/down) |
| Ctrl + wheel | camera distance (zoom) |
| Mouse wheel | step through the item bar |
| Hover a block | its type, coordinates and height |
| Hold left click | break the block you point at (stone 1.5 s, dirt 0.6 s, grass/sand 0.5 s; not water). It drops, and you pick it up by walking near |
| Right click | place the selected block against the face you point at |
| 1-9 / click a slot | select a slot in the item bar (bottom middle) |
| E | inventory and crafting: click a stack to pick it up, click a slot to put it down or swap, click a recipe to make it |
| Right click a crafting table / chest | crafting / open the chest |
| Right click with a bucket | scoop up water (a water bucket pours it out again) |
| T / Enter | chat (Enter send, Esc cancel); everyone within 24 blocks hears it |
| Click Claude | open the chat |
| G | block edges (off by default) |
| F3 | debug stats (position, time, fps) and the controls |
| F4 | skip an hour ahead (a whole day and night takes 20 minutes) |
| Esc | quit |

## The agents

Five agents live in the world: Claude (blue), Ember (orange), Fern (green), Iris (purple) and Sol (yellow). `AGENTS` in game.py lists them. Each has its own mind, body and inventory; they hear each other and you within earshot, split work between them and share materials through chests. Claude leads shared jobs: it splits the work and the others follow. Idle agents check in every 20 s instead of 5, to save model calls.

Claude's mind wakes when it hears someone, when its program finishes or fails, and for a check-in every 5 s. Each wake gets the events and a status (position, running program and its log, who it sees, a 41x41 height map). It answers with tools: `say`, `run_program`, `stop_program`, and `plan` (its steps for a longer task, shown as "step 2/5" under it). Tool calls are streamed and act as soon as each is written. Hidden reasoning runs at medium effort (`BLOCK_GRID_REASONING` overrides).

Programs run on their own thread in lockstep with the game and only get axioms:

| Function | |
|---|---|
| `me()` | `(x, y, z)`, z = height of the feet |
| `block(x, y, z)` | block type or `None` for air |
| `others()` | everyone within 60 blocks, with `x, y, z` |
| `move(dx, dy, run=False)` | one frame of horizontal movement; returns how far it got in that direction |
| `jump()` | jump if on the ground (clears one block, never two), swim up in water |
| `dig(x, y, z)` | break that block for one frame; progress 0-1, its name when it breaks |
| `place(x, y, z)` | put a block of the selected slot there |
| `items()` | blocks lying on the ground nearby |
| `inventory()`, `selected()`, `select(i)`, `swap(i, j)` | its 36 slots, the selected item bar slot, moving items between slots |
| `face(x, y)` | turn towards a point |
| `recipes()`, `craft(name)` | the recipes, and making one |
| `use(x, y, z)` | use the selected item (bucket) on a cell |
| `chest_items/chest_put/chest_take(x, y, z, ...)` | chests |
| `wait(s)`, `say(text)`, `now()`, `print(...)` | |

## Animals

Herds of cows graze and amble on the grass: they stand a while, wander off, hop up one-block steps and turn back from water. Claude sees the nearest ones in its status.

## Crafting

planks x4 (1 log), sticks x4 (2 planks), crafting table (4 planks); at a crafting table: chest (8 planks), furnace (8 cobblestone), wooden pickaxe (3 planks + 2 sticks), stone pickaxe (3 cobblestone + 2 sticks), bucket (3 iron ingots), door x2 (4 planks), stone bricks x4 (4 cobblestone); at a furnace: iron ingot (iron ore + coal), glass x4 (4 sand + 1 coal). Doors are walked through; glass is see-through. Pickaxes break stone and ores 2x/3x faster.

## Logs

Every run writes `logs/block-grid_<time>.log` (and `logs/latest.log` for the first game running): chat, every wake with its status, Claude's thoughts and tool calls with full program code, model cost per call, program results.

## Layout

| File | |
|---|---|
| `game.py` | the main loop, input, window, and the list of agents |
| `world.py` | world generation, blocks, characters and their physics |
| `render3d.py` | the OpenGL renderer (moderngl) |
| `brain.py` | an agent's mind: wakes, history, tool calls |
| `persona.py` | the system prompt, including the primitives an agent may use |
| `body.py` | runs an agent's program on its own thread, in lockstep with the game |
| `llm.py` | the OpenRouter call, `.env` loading, cost logging |
| `chat.py` | the proximity chat |
| `items.py`, `crafting.py`, `inventory_ui.py` | items, recipes, the inventory panel |
| `animals.py` | the cows |
| `gamelog.py` | the log files |
| `ui.py` | shared UI scale and fonts |
