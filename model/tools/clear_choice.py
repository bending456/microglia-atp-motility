"""Freeze the 2019 correction before generating groups 233–240."""
from dataclasses import replace
from physical_motor import PANEL

base = PANEL['advance']
TUNED = replace(base, center=7.9, motor=replace(base.motor, half=50.), follower=.19)
