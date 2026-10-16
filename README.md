# Block Grid

A simple top-down game: a 250x250 world of blocks (grass, dirt, sand, water, stone) and a player you walk around. Water and stone are solid.

Opens maximized on the middle monitor (monitors ordered left to right).

## Run

    pip install -r requirements.txt
    python game.py

## Controls

| Key | Action |
|---|---|
| WASD / arrows | walk |
| Shift | run |
| Mouse wheel | zoom |
| G | toggle grid lines |
| Esc | quit |

## Performance

Drawn on the GPU (SDL2 renderer, Direct3D 11, vsync). The world is one 250x250 texture scaled by the GPU, so a frame costs about 1 ms of CPU at any zoom.
`python game.py --bench` sweeps every zoom level while running diagonally and reports frame times and missed refreshes.
