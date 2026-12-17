# AGENTS.md

Read `docs/experiments.md` before you change the model or run a test.

## Rules

- Write the plan and the decision rule in `docs/experiments.md` before each test. Add the result there after it.
- Use a test field one time. These fields are used and retired: `test_cen`, `test_pole`, `test_dense`, and `test_sparse`. The 240 asteroid plates in `spike/inputs/asteroids_round_three.json` are also used. In `spike/inputs/round0_partitions.json`, `sealed_confirm_a_bamberg` (plus Confirmation B near-ecliptic plates and Confirmation C Hamburg 110/111 plates) is sealed for single-use Phase 3 confirmation.
- Choose settings and limits on `development` (and `dev_expanded` in `spike/inputs/round0_partitions.json`) only.
- Add a dated line to the decision log for each decision.
- Keep plate data in `spike/data/`, which Git ignores. Put large data on the data disk of the server.
- Do not write that the model found the Cen X-4 eruption. It did not, and no astronomer has confirmed the find.
- Check prose with `npx -y slopless <file>.md` before a commit.
