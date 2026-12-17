# AGENTS.md

Read `docs/experiments.md` before you change the model or run a test.

## Rules

- Write the plan and the decision rule in `docs/experiments.md` before each test. Add the result there after it.
- Use a test field one time. These fields are used: `test_cen`, `test_pole`, `test_dense`, and `test_sparse`. The 240 asteroid plates in `spike/inputs/asteroids_round_three.json` are also used.
- Choose settings and limits on the practice fields only. These are `development` and the four used test fields.
- Add a dated line to the decision log for each decision.
- Keep plate data in `spike/data/`, which Git ignores. Put large data on the data disk of the server.
- Do not write that the model found the Cen X-4 eruption. It did not, and no astronomer has confirmed the find.
- Check prose with `npx -y slopless <file>.md` before a commit.
