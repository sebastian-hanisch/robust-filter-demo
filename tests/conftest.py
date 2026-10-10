"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini_state():
    """Zustand (Position 0, Geschwindigkeit 10), Kovarianz diag(4, 1), GPS-Varianz 1.

    Handrechnung mit Messung z = 3: S = 4 + 1 = 5, Innovation 3, NIS = 9/5 = 1,8, Verstärkung (0,8; 0),
    neuer Zustand (2,4; 10), P_pos = 4 - 0,8 * 4 = 0,8, P_vel = 1.
    """
    return np.array([0.0, 10.0]), np.diag([4.0, 1.0]), 1.0
