# Block Grid

An isometric block world (250x250 columns: grass, dirt, sand, water, stone mountains) with a player you walk around, and Claude living in it. Claude is an LLM on OpenRouter that controls its body by writing small Python programs from a handful of primitives, and talks to you in a Minecraft-style proximity chat.

Opens borderless fullscreen on the middle monitor (monitors ordered left to right). Esc quits.

## Run

    pip install -r requirements.txt
    copy .env.example .env   # then put your OpenRouter key in it
    python game.py

`.env` options: `BLOCK_GRID_MODEL` (default `anthropic/claude-sonnet-5.5`), `BLOCK_GRID_CHECKIN` (seconds between Claude's check-ins, default 5, 0 = only on events). `--seed N` reproduces a world.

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

## The Claudes

Five Claudes live in the world: Claude (blue), Ember (orange), Fern (green), Iris (purple) and Sol (yellow). `BLOCK_GRID_AGENTS=2` keeps only the first two. Claude leads shared jobs: it splits the work and the others follow. Idle agents check in every 20 s instead of 5, to save model calls.

The agents run on Claude Opus 5.5 by default (`BLOCK_GRID_MODEL=anthropic/claude-sonnet-5.5` for Sonnet). Measured with five agents on the same 2-minute job: Opus 64 calls, median reply 6.0 s, about $0.93 per minute; Sonnet 111 calls, median 3.2 s, about $0.70 per minute. Opus talked less and split the work more cleanly. Each has its own mind, body and inventory; they hear each other and you within earshot, split work between them and share materials through chests. `AGENTS` in game.py lists them. For testing without the LLM, `--program FILE` runs a program as Claude and `--program2 FILE` as Ember.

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

## Animals

Herds of cows graze and amble on the grass: they stand a while, wander off, hop up one-block steps and turn back from water. Claude sees the nearest ones in its status.

## Crafting

planks x4 (1 log), sticks x4 (2 planks), crafting table (4 planks); at a crafting table: chest (8 planks), furnace (8 cobblestone), wooden pickaxe (3 planks + 2 sticks), stone pickaxe (3 cobblestone + 2 sticks), bucket (3 iron ingots), door x2 (4 planks), stone bricks x4 (4 cobblestone); at a furnace: iron ingot (iron ore + coal), glass x4 (4 sand + 1 coal). Doors are walked through; glass is see-through. Pickaxes break stone and ores 2x/3x faster.
| `wait(s)`, `say(text)`, `now()`, `print(...)` | |

There is no pathfinding, following or automatic jumping: Claude builds those itself.

## Logs

Every run writes `logs/block-grid_<time>.log` (and `logs/latest.log` for the first game running): chat, every wake with its status, Claude's thoughts and tool calls with full program code, model cost per call, program results.

`python game.py --bench` measures frame times at every zoom level.
