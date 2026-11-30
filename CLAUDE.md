# laundry-bot - project rules

Read this before changing the robot design or the plans.

## Fundamental principles (decided by the project owner)

1. **Single-arm robots only.** Each robot is one arm on a wheeled base; more
   capability comes from more single-arm robots cooperating, never from a
   two-armed robot. Do not add, simulate or propose bimanual / two-arm robots.
2. **Cheap hardware, hard problems solved in software.** Assume we can write
   very complicated software, including AI/learned models, to get hard tasks
   done on inexpensive arms, grippers and cameras. Prefer a software solution
   over a more expensive part.
3. **Taking time is fine.** It's for home use, so how long a load takes
   barely matters. Trade speed for reliability and cheap hardware: move
   slowly, look again, test a grasp before committing, undo and retry.
   Don't optimise cycle time at the cost of success rate.

## Working notes

- Product goal: home laundry - unfold, fold, and sort clothes **by person**
  (whose clothes they are), not by type.
- The director (`laundrybot/director.py`, `laundrybot/unpile.py`) only talks
  to `laundrybot/interfaces.py`; keep it that way (sim and real hardware swap
  underneath).
- GPU runs: `scripts/cloud/runpod_launch.py` (Runpod API v2, results to the
  Hugging Face dataset `Shachar-roth/laundry-bot-runs`). See README.
