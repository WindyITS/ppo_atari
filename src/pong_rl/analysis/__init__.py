"""Tools for analysing how a frozen agent plays, shared by the analysis scripts in scripts/:

    scene     where the ball and the paddles are on a frame, and the frame edits of the interventions
    snapshot  save and restore the complete state of a game
    player    an instrumented agent that replays the frozen evaluation's games, exposes its internal state and
              accepts interventions (edited frames, wiped memory, blocked attention, forced actions)
    rollouts  reading the game recordings and cutting them into incoming passes of the ball
    batch     running one analysis over many models or recordings in parallel, resumably
"""
