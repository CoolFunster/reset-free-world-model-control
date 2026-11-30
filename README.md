# Goal-directed control from a learned world model

The same learning recipe produced goal-reaching controllers for a U-maze and a simulated robot arm. Each controller learned from experience collected in its own simulator.

## Question

Can one training recipe learn both navigation and door closing from the observations and actions available to each controller?

## Experiment design

Each task trained from scratch with one seed, then evaluated its frozen checkpoint. Point used 20 reserved starts. Sawyer used ten reserved starts and two planner repeats per start. Point carried its plan forward while it matched the observed motion and replanned more often near the goal. Sawyer replanned on every move. [Training loop](RECIPE.md) · [Evaluation settings](data/evaluation-settings.json)

## Results

| Task | Training moves | Reached the goal zone | Inside at the last move |
| --- | ---: | ---: | ---: |
| Point U-Maze | 60,000 | 19/20 | 18/20 |
| Sawyer Door | 446,000 | 20/20 | 17/20 |

![Goal-reaching and finishing counts for Point U-Maze and Sawyer Door](figures/goal-success.png)

**Reached** counts entering the goal zone at any point. **Inside at the last move** measures where the controller ended. Point had 100 moves to enter a circle of radius 0.2 maze units. Sawyer had 300 moves to bring the handle within 20 mm of the closed-door target. It stayed within that zone for all ten final moves in 17 trials. [Point trial scores](data/point-trials.csv) · [Sawyer trial scores](data/sawyer-trials.csv)

## Rollouts

**Point U-Maze.** The path shows the simulator’s observed motion on start 4. The gold circle marks the goal zone.

![Point navigates around the U and finishes at the goal](media/point-u-maze.gif)

**Sawyer Door.** The full-arm render shows start 3, planner repeat 1. The handle remained in the closing zone for the final ten moves. Three other trials entered the zone and reopened before the end. [Example reopening](media/sawyer-door-reopen.gif)

![Simulated Sawyer arm closes the door and holds it through the end](media/sawyer-door-hold.gif)

## Conclusion

Both controllers usually reached their goals on the reserved starts. Staying there was the harder part of the door task. The reported counts describe one trained controller per simulator.
