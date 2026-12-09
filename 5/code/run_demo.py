"""
SYDE 572 - Assignment 5
Runs one of the simple_rl demo scripts exactly as written, with three small
adjustments so it works on Python 3.13 and on a machine without a display:

  * time.clock (removed in Python 3.8) is mapped to time.perf_counter
  * pygame draws to an off-screen surface; every time the demo shows a frame,
    the frame is saved as a PNG (the last one wins) and an Esc key press is
    sent so the demo moves on instead of waiting for the keyboard
  * matplotlib uses the non-interactive Agg backend

Usage:
  python3 run_demo.py <demo.py> <screenshot.png or -> [demo arguments ...]

Example (gridworld for problem 1a):
  python3 run_demo.py value_iteration_update_viz_example.py grid.png \
      -w 4 -H 4 -il '(1,1)' -gl '[(4,4)]' -ll '[(4,3)]' -W '[(1,2)]' --skip
"""
import os
import random
import runpy
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
time.clock = time.perf_counter

import numpy as np
import pygame
from pygame.locals import KEYDOWN, K_ESCAPE

SEED = int(os.environ.get("A5_SEED", "572"))
random.seed(SEED)
np.random.seed(SEED)

demo, shot, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
_flip = pygame.display.flip


def _save_and_flip(*a, **k):
    surf = pygame.display.get_surface()
    if shot != "-" and surf is not None:
        pygame.image.save(surf, shot)
    return _flip(*a, **k)


pygame.display.flip = _save_and_flip
pygame.event.get = lambda *a, **k: [pygame.event.Event(KEYDOWN, key=K_ESCAPE)]

sys.argv = [demo] + argv
runpy.run_path(demo, run_name="__main__")
