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
| E | inventory: click a stack to pick it up, click a slot to put it down or swap |
| T / Enter | chat (Enter send, Esc cancel); everyone within 24 blocks hears it |
| Click Claude | open the chat |
| G | block edges (off by default) |
| F3 | debug stats (position, time, fps) and the controls |
| F4 | skip an hour ahead (a whole day and night takes 20 minutes) |
| Esc | quit |

## Claude

Claude's mind wakes when it hears someone, when its program finishes or fails, and for a check-in every 5 s. Each wake gets the events and a status (position, running program and its log, who it sees, a 41x41 height map). It answers with tools: `say`, `run_program`, `stop_program`.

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
| `inventory()`, `selected()`, `select(i)` | its 36 slots and the selected item bar slot |
| `wait(s)`, `say(text)`, `now()`, `print(...)` | |

There is no pathfinding, following or automatic jumping: Claude builds those itself.

## Logs

Every run writes `logs/block-grid_<time>.log` (and `logs/latest.log` for the first game running): chat, every wake with its status, Claude's thoughts and tool calls with full program code, model cost per call, program results.

`python game.py --bench` measures frame times at every zoom level.
