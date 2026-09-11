from math import pi, sqrt

GAMMABAR = 4.25774 # ms-1 G-1
GAMMA = GAMMABAR * (2 * pi) * 10 # rad ms-1 mT-1
GAMMABAR_HZ_TESLA = GAMMABAR * 1e7 # Hz / T
GAMMA_HZ_TESLA = GAMMA * 1e6 # rad Hz / T

GOLDEN_ANGLE_RADIANS = pi * (3 - sqrt(5)) # [rad]