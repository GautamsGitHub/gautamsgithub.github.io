---
layout: post
title:  "Bughouse Engines"
date:   2026-12-29 12:00:00 +0000
---

# Bughouse Engines

While on holiday, I have been trying out bughouse engines and making my own. My engine's source code is [https://github.com/GautamsGitHub/bughouse-engine](https://github.com/GautamsGitHub/bughouse-engine) and can be played against at [https://gautamsgithub.github.io/bughouse-engine/](https://gautamsgithub.github.io/bughouse-engine/). Benjamin Woo's [Hivemind](https://github.com/aminwoo/hivemind) seems to be by far the best bughouse engine.

## Time Control

In sudden death time controls, like 3 minutes for all moves per player, an engine like Stockfish with a partner that can make a few very quick moves without trading pieces is very powerful. Stockfish can win easily, using less than a second to think while its partner sits having gained the time advantage, on one board against an engine that is designed to play bughouse.

To avoid long sitting strategies we either enforce an order in which players have to move or add a delay or increment which means a player who sits after a few moves loses its time advantage as its diagonally opposite opponent moves.

In informal bughouse games, sometimes people say "stalling" and start counting to 10 and then steal a pawn from their opponent when they reach 10. At the London Chess Classic 2025 Bughouse Tournament we played 1 minute with a 10 second delay. I think no main time with 10 seconds per move is nice and simple for the engine to understand. 

## Interruptions Between Moves

We allow capturing a piece on one board, handing it to the partner and placing it uninterrupted. In real life, one could pick up the pieces for the pair of moves and then press the clocks at the same time and the other team cannot practically reply in the gap. There are however chess websites where a premove in response to the capture will generally happen before the piece can be dropped.

## Clock Manoeuvres in Delay

My engine does not deal with situations where it is beneficial to manipulate the amount of thinking time for the opponent. Generally, a delay time control like 10 seconds per move leads to teams making their moves atomically (without a gap for interruption). After a move on one of the boards, the one that did not move will have less time than the diagonally opposite opponent; therefore the opponent can sit until the team makes its second move if it prefers and if we leave a gap between moves by the team we unnecessarily give the opponent the option of making an extra move on the board where the move was made.

# Bughouse Variants

Building trees of joint actions, like Hivemind does, seems to be very powerful in regular bughouse. Engines that do this score well against engines that try to analyse the boards separately like Fairy-Stockfish. We might want to investigate variants where communication between agents searching actions independently is more efficient than searching joint actions. Reducing the connection between the boards makes analysing joint actions less powerful. One way to reduce connection between boards is using a sudden death time control as described above. Another is to add more boards.

## Multiboard Bughouse

Adding more boards to the game generally means there is less connection between some of the boards. The easiest way to add more boards is to put all the boards in a line and let middle players choose which direction to hand pieces while the edge boards hand their pieces to their only neighbour. Here the move of a teammate at the other end of the row is not as relevant so methodologies that require analysing the product of all the possibilities on each board become weaker.

In a row of boards, often one board can be given a lot of resources quickly from two neighbours resulting in fast, game ending attacks. A solution to this is to join the edges together and force teams to hand pieces in one direction.

### Circle Bughouse

Circle Bughouse works very well and it was popular (despite needing 8 players) at my chess club a while ago. To play, arrange four tables in a circle making an inner team and an outer team. To avoid game-ending imbalances arising too quickly, if the inner players pass to their left, outer players should pass to their right so trades send pieces to the same board and at least the defender has more pieces to defend with.