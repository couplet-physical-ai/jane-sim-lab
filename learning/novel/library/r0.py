"""Round 0: the empty library. With l2 on this is exactly Scripted + Jev; with l2 off, exactly the mainline."""
from learning.novel.crystal import Library


def make(sup):
    return Library(sup)
