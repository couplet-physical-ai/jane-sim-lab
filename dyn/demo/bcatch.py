"""Rung 2: bounce-catch. The same cup catch (catch.py), but the launcher aims the foam ball at a table point
0.72-0.85 m in front of the arm: one bounce, then the catch. The controller predicts the bounce with a nominal table
model (e 0.55, 75 % of the tangential speed kept) until the tracker shows the bounce, then refits the post-bounce
flight only. Judge: as catch.py, plus exactly one table bounce before the ball first enters the cup.
"""
import catch
catch.BOUNCE = True
from catch import *  # noqa: F401,F403,E402
from catch import run, DT, LOG_HZ, BETA, CUSH_D, SensorSpec  # noqa: E402

SCENE = "catch"
