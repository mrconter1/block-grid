# Block Grid

A simple top-down game: a 250x250 world of blocks (grass, dirt, sand, water, stone) and a player you walk around. Water and stone are solid.

Claude (the blue square) runs around the world on its own. Click it to open a chat; it is backed by a model on OpenRouter and knows where it is, what terrain is around it and where you are.

Opens maximized on the middle monitor (monitors ordered left to right).

## Run

    pip install -r requirements.txt
    copy .env.example .env   # then put your OpenRouter key in it
    python game.py

The model defaults to `anthropic/claude-sonnet-5.5`; set `BLOCK_GRID_MODEL` in `.env` to change it (e.g. `anthropic/claude-opus-5.5`).

## Controls

| Key | Action |
|---|---|
| WASD / arrows | walk |
| Shift | run |
| Mouse wheel | zoom |
| Click Claude | open the chat (Enter send, Shift+Enter new line, Ctrl+V paste, Esc close) |
| G | toggle grid lines |
| Esc | quit |

## Performance

Drawn on the GPU (SDL2 renderer, Direct3D 11, vsync). The world is one 250x250 texture scaled by the GPU, so a frame costs about 1 ms of CPU at any zoom.
`python game.py --bench` sweeps every zoom level while running diagonally and reports frame times and missed refreshes.
