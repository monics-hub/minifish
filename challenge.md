## Kaggle challenge

Chess, often referred to as the "royal game," is a two-player strategy board game renowned for its intricate complexities and demanding mental challenges. Mastering chess necessitates a profound comprehension of both strategic planning and tactical execution. It's a battlefield where foresight, calculation, and adaptability reign supreme.

Chess has long been a grand challenge for artificial intelligence, a proving ground for pushing the boundaries of algorithms and computational power. While advancements like AlphaZero and Stockfish engines have achieved superhuman performance, they often rely on vast resources inaccessible to most developers.

This particular competition, however, introduces a fascinating twist by emphasizing efficiency and elegance in addition to raw strategic prowess. This competition aims to shift the focus from brute-force computation to elegant and efficient design. Forget massive pre-computed tables and endless search trees – we're leveling the playing field and focusing on efficiency and strategic thinking.

You're challenged to devise innovative and efficient solutions to play chess against other agents, thereby further expanding the frontiers of AI research. Your exploration of novel, optimized techniques can address a growing complexity and scale of problems, like advancements in modeling and inference techniques and improvements upon traditional heuristic-based algorithms, beyond the realm of chess.

### Evaluation

Each day your team is able to submit up to 5 agents (bots) to the competition. Each submission will play episodes (games) against other bots on the leaderboard that have a similar skill rating. Over time, skill ratings will go up with wins, down with losses, or evened out with ties.

Every bot submitted will continue to play episodes until the end of the competition, with newer bots selected to play more frequently. Once you have reached two active submissions, older ones will be deactivated. On the leaderboard, only your best scoring bot will be shown, but you can track the progress of all of your submissions on your Submissions page.

Each submission has an estimated skill rating which is modeled by a Gaussian N(μ,σ2) where μ is the estimated skill and σ represents the uncertainty of that estimate which will decrease over time.

When you upload a submission, we first play a validation episode where that submission plays against copies of itself to make sure it works properly. If the episode fails, the submission is marked as error and you can download the agent logs to help figure out why. Otherwise, we initialize the submission with μ0=600 and it joins the pool of for ongoing evaluation. At this time we also deactivate older agents if the total number of active agents is greater than three.

### Ranking System

After an episode finishes, we'll update the rating estimate for all bots in the episode. If one bot pair won, we'll increase their μ and decrease the opponent's μ -- if the result was a tie, then we'll move the μ values closer towards their mean. The updates will have magnitude relative to the deviation from the expected result based on the previous μ values, and also relative to each bot’s uncertainty σ. We also reduce the σ terms relative to the amount of information gained by the result. The score by which your bot wins or loses an episode does not affect the skill rating updates.

### Chess Rules

### Matches Overview

- 10s with 0.1s [Simple Delay](https://en.wikipedia.org/wiki/Time_control#Chess) (unused time is not banked)*
- Openings are selected from a random assortment (these may change during the competition and/or for the final evaluation)
- Matches are scheduled in pairs, swapping colors
- Threefold repetition rule is automatic draw
- 50 move rule (no captures or pawn moves) is automatic draw

### Constraints

- 5 MiB of RAM**
- Dedicated CPU: a single 2.20GHz core
- 64KiB compressed submission size limit

* This may be later changed from Simple delay to increment (which does bank unused time) ** RAM constraint is not exact. Expect an update which more strongly enforces this limit.
